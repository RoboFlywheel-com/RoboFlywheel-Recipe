"""ModelScope source contract with two independent LeRobot repositories."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.errors import DataInvariantError
from recipe.common.media.accessor import MediaAccessor
from recipe.common.media.store import LocalMediaFileStore
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    DatasetRoute,
    DatasetSource,
    MappingCredentialResolver,
    OssArtifactStore,
    OutputKind,
    OutputRouter,
    RetryableStorageError,
    StorageConfigurationError,
    StorageFactory,
    StorageNotFoundError,
    StorageProfile,
    StorageProviderRegistry,
    StorageRole,
    StoreProfile,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
    download_frozen_artifact,
    restore_frozen_source_profiles,
)
from recipe.common.storage.providers import modelscope
from recipe.deployment import DeploymentProfile
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.readers.lerobot_remote import (
    RemoteLeRobotMetadataPreparer,
    RemoteLeRobotMetadataSnapshot,
)

COMMIT = "b520187105b9ed1b5818870277afac226f6ca002"


class _Response(io.BytesIO):
    def __init__(self, payload: bytes, *, status: int = 200) -> None:
        super().__init__(payload)
        self.status = status


class _Hub:
    def __init__(self) -> None:
        info = {
            "chunks_size": 1000,
            "codebase_version": "v2.1",
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "features": {},
            "fps": 30,
            "splits": {},
            "total_chunks": 1,
            "total_episodes": 1,
            "total_frames": 1,
            "total_tasks": 1,
            "total_videos": 0,
            "video_path": None,
        }
        metadata = {
            "meta/info.json": json.dumps(info).encode(),
            "meta/episodes.jsonl": b'{"episode_index":0,"length":1,"tasks":["push"]}\n',
            "meta/tasks.jsonl": b'{"task_index":0,"task":"push"}\n',
        }
        self.repos = {name: dict(metadata) for name in ("One", "Two")}
        self.downloads: list[tuple[str, str]] = []
        self.tree_pages: list[tuple[str, str, int]] = []
        self.range_reads: list[str] = []

    def open(self, request, timeout: int):
        del timeout
        parsed = urlsplit(request.full_url)
        repo = parsed.path.split("/")[5]
        assert repo in self.repos
        query = parse_qs(parsed.query)
        assert query["Revision"] == [COMMIT]
        if parsed.path.endswith("/repo/tree"):
            assert query["Recursive"] == ["False"]
            root = query["Root"][0] if "Root" in query else ""
            files = [
                {
                    "Path": key,
                    "Size": str(len(payload)),
                    "Sha256": hashlib.sha256(payload).hexdigest(),
                    "Type": "blob",
                }
                for key, payload in self.repos[repo].items()
                if key.rpartition("/")[0] == root
            ]
            if root == "":
                files.extend(
                    {"Path": child, "Type": "tree"}
                    for child in sorted(
                        {key.split("/", 1)[0] for key in self.repos[repo] if "/" in key}
                    )
                )
            page = int(query["PageNumber"][0])
            page_size = int(query["PageSize"][0])
            self.tree_pages.append((repo, root, page))
            files = files[(page - 1) * page_size : page * page_size]
            return _Response(json.dumps({"Data": {"Files": files}}).encode())
        key = query["FilePath"][0]
        self.downloads.append((repo, key))
        payload = self.repos[repo][key]
        requested_range = request.get_header("Range")
        if requested_range:
            self.range_reads.append(requested_range)
            start, end = requested_range.removeprefix("bytes=").split("-", 1)
            return _Response(payload[int(start) : int(end) + 1], status=206)
        return _Response(payload)


def _profile(tmp_path: Path, *, mode: str = "unified") -> StorageProfile:
    return StorageProfile.from_dict(
        {
            "stores": {
                "results": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "results").as_uri(),
                    "scope": "cluster_shared",
                    "options": {"create": True},
                }
            },
            "sources": {
                name.lower(): {
                    "provider": "modelscope",
                    "root_uri": f"modelscope://datasets/Team/{name}",
                    "options": {"endpoint": "https://modelscope.cn", "commit": COMMIT},
                }
                for name in ("One", "Two")
            },
            "datasets": [
                {
                    "source_root_uri": f"modelscope://datasets/Team/{name}",
                    "mirror_root_uri": (tmp_path / f"mirror-{name}").as_uri(),
                }
                for name in ("One", "Two")
            ],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            "publication": {"mode": mode, "store": "results"}
            if mode == "unified"
            else {"mode": mode},
        }
    )


def test_two_modelscope_sources_prepare_and_download_exact_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    hub = _Hub()
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.table({"action": [[1.0]]}), buffer)
    parquet = buffer.getvalue().to_pybytes()
    for files in hub.repos.values():
        info = json.loads(files["meta/info.json"])
        info["features"] = {
            "action": {"dtype": "float32", "shape": [1]},
            "observation.images.camera": {"dtype": "video"},
        }
        info["video_path"] = (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        info["total_videos"] = 1
        files["meta/info.json"] = json.dumps(info).encode()
        files["data/chunk-000/episode_000000.parquet"] = parquet
        files["videos/chunk-000/observation.images.camera/episode_000000.mp4"] = b"compressed-video"
    monkeypatch.setattr(modelscope._OPENER, "open", hub.open)
    stores = StorageFactory(create_default_storage_registry()).build(_profile(tmp_path))
    try:
        roots = tuple(
            sorted(
                source.root_uri
                for source in stores.source_set.values()
                if source.root_uri.startswith("modelscope:")
            )
        )
        snapshot = RemoteLeRobotMetadataPreparer(
            stores, OutputRouter(stores), max_workers=2
        ).prepare(
            roots, snapshot_path=tmp_path / "snapshot.json", report_path=tmp_path / "report.json"
        )
        assert tuple(dataset.dataset_uri for dataset in snapshot.datasets) == roots
        assert tuple(dataset.cache_root for dataset in snapshot.datasets) == (
            tmp_path / "mirror-One/modelscope%3A%2F%2Fdatasets%2FTeam%2FOne",
            tmp_path / "mirror-Two/modelscope%3A%2F%2Fdatasets%2FTeam%2FTwo",
        )
        assert snapshot.schema_version == "5"
        assert snapshot.source_bindings[roots[0]]["options"] == {
            "endpoint": "https://modelscope.cn",
            "commit": COMMIT,
        }
        assert RemoteLeRobotMetadataSnapshot.load(tmp_path / "snapshot.json") == snapshot
        router = OutputRouter(stores)
        for root in roots:
            for kind in (OutputKind.GOVERNANCE, OutputKind.ANNOTATION, OutputKind.DATASET):
                target = router.resolve_dataset(kind, root, run_id="test-run")
                assert target.store_name == "results"
                assert target.root_uri.startswith((tmp_path / "results").as_uri())
        assert set(hub.downloads) == {
            (repo, key)
            for repo in ("One", "Two")
            for key in hub.repos[repo]
            if key.startswith("meta/")
        }
        uri = roots[0] + "/meta/info.json"
        _, source = stores.source_set.select_for_uri(uri)
        location = source.parse_location(uri, role=StorageRole.ARTIFACT)
        observed = source.stat(location)
        ref = ArtifactRef(
            location,
            kind="dataset_metadata",
            size_bytes=observed.size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version=observed.version,
            sha256=observed.sha256,
        )
        download_frozen_artifact(ref, source_store=source, target_path=tmp_path / "exact.json")
        assert (tmp_path / "exact.json").read_bytes() == hub.repos["One"]["meta/info.json"]
        assert source.list_child_prefixes() == ("data", "meta", "videos")
        assert stores.profile is not None
        assert stores.profile.sources["one"].options["commit"] == COMMIT
        reader = LeRobotReader(roots)
        reader.configure_runtime_storage(
            stores=stores,
            router=OutputRouter(stores),
            deployment=DeploymentProfile(storage=stores.profile).freeze(),
        )
        reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "snapshot.json",
            report_path=tmp_path / "second-report.json",
        )
        task_source = reader.freeze_task_plan()
        assert len(task_source.manifests) == 2
        accessor = MediaAccessor(
            sources=stores,
            files=LocalMediaFileStore(
                tmp_path / "media", store_id="test-media", node_id="test-node"
            ),
        )
        for manifest in task_source.manifests:
            task = next(task_source.iter_dataset_tasks(manifest))
            episode = reader.read_episode_task(task).episodes[0]
            repo = manifest.dataset_uri.rsplit("/", 1)[-1]
            parquet_key = "data/chunk-000/episode_000000.parquet"
            assert (repo, parquet_key) not in hub.downloads
            assert not episode.fields.is_materialized
            assert episode.fields["action"] == [[1.0]]
            assert hub.downloads.count((repo, parquet_key)) == 1
            video_key = "videos/chunk-000/observation.images.camera/episode_000000.mp4"
            assert (repo, video_key) not in hub.downloads
            with accessor.acquire(episode, "observation.images.camera") as lease:
                assert lease.path.read_bytes() == b"compressed-video"
            assert hub.downloads.count((repo, video_key)) == 1
        changed_source = replace(
            stores.profile.sources["one"],
            options={"endpoint": "https://www.modelscope.ai", "commit": COMMIT},
        )
        changed_profile = replace(
            stores.profile,
            sources={**stores.profile.sources, "one": changed_source},
        )
        changed_stores = StorageFactory(create_default_storage_registry()).build(changed_profile)
        try:
            with pytest.raises(DataInvariantError, match="source binding changed"):
                RemoteLeRobotMetadataPreparer(
                    changed_stores, OutputRouter(changed_stores), max_workers=2
                ).prepare(
                    roots,
                    snapshot_path=tmp_path / "snapshot.json",
                    report_path=tmp_path / "changed-report.json",
                )
        finally:
            changed_stores.close()
    finally:
        stores.close()


def test_read_only_source_rejects_sidecar_before_network(tmp_path: Path) -> None:
    with pytest.raises(StorageConfigurationError, match="read-only Dataset source"):
        StorageFactory(create_default_storage_registry()).build(_profile(tmp_path, mode="sidecar"))


def test_single_file_stat_uses_bounded_directory_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _Hub()
    hub.repos["One"].update({f"meta/aux-{index:03d}.json": b"x" for index in range(101)})
    hub.repos["One"]["meta/z-last.json"] = b"last"
    denied = False

    def intermittent(request: Request, timeout: int):
        nonlocal denied
        query = parse_qs(urlsplit(request.full_url).query)
        if query.get("Root") == ["meta"] and query.get("PageNumber") == ["2"] and not denied:
            denied = True
            raise HTTPError(request.full_url, 403, "intermittent denial", Message(), None)
        return hub.open(request, timeout)

    monkeypatch.setattr(modelscope._OPENER, "open", intermittent)
    monkeypatch.setattr(modelscope.time, "sleep", lambda _seconds: None)
    stores = StorageFactory(create_default_storage_registry()).build(_profile(tmp_path))
    try:
        uri = "modelscope://datasets/Team/One/meta/z-last.json"
        _, source = stores.source_set.select_for_uri(uri)
        observed = source.stat(source.parse_location(uri, role=StorageRole.ARTIFACT))
        assert observed.size_bytes == 4
        assert observed.sha256 == hashlib.sha256(b"last").hexdigest()
        assert hub.tree_pages == [("One", "meta", 1), ("One", "meta", 2)]
        assert denied
    finally:
        stores.close()


def test_modelscope_sources_route_all_results_to_oss(tmp_path: Path) -> None:
    source_stores = StorageFactory(create_default_storage_registry()).build(_profile(tmp_path))
    try:
        assert source_stores.profile is not None
        profile = replace(
            source_stores.profile,
            stores={
                "results": StoreProfile(
                    provider="aliyun_oss",
                    root_uri="oss://result-bucket/governance",
                    credential_profile="oss_write",
                )
            },
        )
        output = OssArtifactStore(
            "oss://result-bucket/governance",
            transport=FakeOssTransport(),
        )
        stores = StoreSet(
            {"results": output},
            profile=profile,
            sources=source_stores.source_set,
            registry=source_stores.registry,
        )
        router = OutputRouter(stores)
        for repo in ("One", "Two"):
            uri = f"modelscope://datasets/Team/{repo}"
            for kind in (OutputKind.GOVERNANCE, OutputKind.ANNOTATION, OutputKind.DATASET):
                target = router.resolve_dataset(kind, uri, run_id="test-run")
                assert target.store_name == "results"
                assert target.root_uri.startswith("oss://result-bucket/governance/")
    finally:
        source_stores.close()


def test_modelscope_large_file_uses_parallel_exact_ranges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _Hub()
    hub.repos["One"]["meta/ranged.bin"] = b"0123456789"
    monkeypatch.setattr(modelscope._OPENER, "open", hub.open)
    profile = replace(
        _profile(tmp_path),
        transfer=TransferStorageProfile(
            max_concurrent_requests=3,
            max_concurrent_upload_requests=1,
            max_transfer_workers=3,
            max_pending_transfers=3,
            multipart_download_threshold_bytes=4,
            download_part_size_bytes=3,
            max_download_parts_per_object=3,
            multipart_upload_threads=1,
        ),
    )
    stores = StorageFactory(create_default_storage_registry()).build(profile)
    try:
        uri = "modelscope://datasets/Team/One/meta/ranged.bin"
        _, source = stores.source_set.select_for_uri(uri)
        observed = source.stat(source.parse_location(uri, role=StorageRole.ARTIFACT))
        ref = ArtifactRef(
            observed.location,
            kind="dataset_file",
            size_bytes=observed.size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            sha256=observed.sha256,
            version=observed.version,
        )
        target = tmp_path / "ranged.bin"
        download_frozen_artifact(ref, source_store=source, target_path=target)
        assert target.read_bytes() == b"0123456789"
        assert len(hub.range_reads) == 3
    finally:
        stores.close()


def test_private_source_credentials_do_not_follow_cross_origin_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile(tmp_path)
    profile = replace(
        profile,
        sources={
            **profile.sources,
            "one": replace(profile.sources["one"], credential_profile="ms_read"),
        },
    )
    seen: list[Request] = []

    def redirected(request: Request, timeout: int):
        del timeout
        seen.append(request)
        if len(seen) == 1:
            headers = Message()
            headers["Location"] = "https://cdn.example/object"
            raise HTTPError(request.full_url, 302, "redirect", headers, None)
        return _Response(b"x")

    monkeypatch.setattr(modelscope._OPENER, "open", redirected)
    stores = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver({"ms_read": {"token": "private-token"}}),
    ).build(profile)
    try:
        uri = "modelscope://datasets/Team/One/meta/info.json"
        _, source = stores.source_set.select_for_uri(uri)
        with source.open_reader(source.parse_location(uri, role=StorageRole.ARTIFACT)) as reader:
            assert reader.read() == b"x"
        assert seen[0].get_header("Authorization") == "Bearer private-token"
        assert seen[0].get_header("Cookie") == "m_session_id=private-token"
        assert seen[1].get_header("Authorization") is None
        assert seen[1].get_header("Cookie") is None
    finally:
        stores.close()


def test_storage_modules_can_be_composed_independently(tmp_path: Path) -> None:
    assert create_default_storage_registry(include_oss=False).provider_names == (
        "modelscope",
        "posix",
    )
    assert create_default_storage_registry(include_modelscope=False).provider_names == (
        "aliyun_oss",
        "posix",
    )
    with pytest.raises(StorageConfigurationError, match="unknown storage provider 'modelscope'"):
        StorageFactory(create_default_storage_registry(include_modelscope=False)).build(
            _profile(tmp_path)
        )


def test_source_array_uses_stable_root_identity_and_rejects_duplicates(tmp_path: Path) -> None:
    raw = _profile(tmp_path).to_dict()
    authored = raw["sources"]
    assert isinstance(authored, dict)
    items = list(authored.values())
    raw["sources"] = items
    profile = StorageProfile.from_dict(raw)
    raw["sources"] = list(reversed(items))
    reordered = StorageProfile.from_dict(raw)
    assert dict(profile.sources) == dict(reordered.sources)
    assert dict(StorageProfile.from_dict(profile.to_dict()).sources) == dict(profile.sources)
    stores = StorageFactory(create_default_storage_registry()).build(profile)
    try:
        root = "modelscope://datasets/Team/One"
        assert stores.source_bindings((root,))[root]["root_uri"] == root
    finally:
        stores.close()
    raw["sources"] = [items[0], items[0]]
    with pytest.raises(StorageConfigurationError, match="source roots must be unique"):
        StorageProfile.from_dict(raw)


def test_private_source_reuses_credentials_for_freeze_and_build(tmp_path: Path) -> None:
    class RotatingResolver:
        calls = 0

        def resolve(
            self, profile_name: str, *, provider: str, auth_strategy: str | None = None
        ) -> dict[str, str]:
            assert (profile_name, provider, auth_strategy) == ("ms_read", "modelscope", "token")
            self.calls += 1
            return {"token": f"token-{self.calls}"}

    base = _profile(tmp_path)
    profile = replace(
        base,
        sources={
            "one": replace(base.sources["one"], credential_profile="ms_read"),
        },
        datasets=(base.datasets[0],),
    )
    default = create_default_storage_registry()
    registration = default.require("modelscope")
    assert registration.freeze_source is not None
    assert registration.build_source is not None
    observed: list[tuple[str, str]] = []

    def freeze(source: StoreProfile, credentials: Mapping[str, str]) -> StoreProfile:
        observed.append(("freeze", credentials["token"]))
        assert registration.freeze_source is not None
        return registration.freeze_source(source, credentials)

    def build(
        source: StoreProfile, credentials: Mapping[str, str], budget: TransferBudget
    ) -> DatasetSource:
        observed.append(("build", credentials["token"]))
        assert registration.build_source is not None
        return registration.build_source(source, credentials, budget)

    registry = StorageProviderRegistry()
    registry.register(default.require("posix"))
    registry.register(replace(registration, freeze_source=freeze, build_source=build))
    resolver = RotatingResolver()
    stores = StorageFactory(registry.freeze(), credentials=resolver).build(profile)
    try:
        assert resolver.calls == 1
        assert observed == [("freeze", "token-1"), ("build", "token-1")]
    finally:
        stores.close()


def test_oss_and_modelscope_are_peer_read_only_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport

    fake_oss = FakeOssTransport()
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda _cls, **_kwargs: fake_oss),
    )
    base = _profile(tmp_path)
    profile = replace(
        base,
        sources={
            **base.sources,
            "oss": StoreProfile(
                provider="aliyun_oss",
                root_uri="oss://source-bucket/dataset",
                credential_profile="oss_read",
                options={"endpoint": "https://oss.example"},
            ),
        },
    )
    stores = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {"oss_read": {"access_key_id": "key", "access_key_secret": "secret"}}
        ),
    ).build(profile)
    try:
        assert stores.source_set.select_for_uri("oss://source-bucket/dataset/meta/info.json")[
            0
        ] == ("oss")
        assert (
            stores.source_set.select_for_uri("modelscope://datasets/Team/One/meta/info.json")[0]
            == "one"
        )
        assert stores["results"].root_uri == (tmp_path / "results").as_uri()
    finally:
        stores.close()
    with pytest.raises(StorageConfigurationError, match="does not support Artifact output"):
        StorageFactory(create_default_storage_registry()).build(
            StorageProfile(
                stores={
                    "results": StoreProfile(
                        provider="modelscope",
                        root_uri="modelscope://datasets/Team/One",
                        options={"endpoint": "https://modelscope.cn", "commit": COMMIT},
                    )
                }
            )
        )


def test_oss_and_modelscope_datasets_share_remote_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport

    hub = _Hub()
    fake_oss = FakeOssTransport()
    for key, payload in hub.repos["One"].items():
        fake_oss.put_bytes(
            bucket="source-bucket",
            key=f"dataset/{key}",
            payload=payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    monkeypatch.setattr(modelscope._OPENER, "open", hub.open)
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda _cls, **_kwargs: fake_oss),
    )
    oss_root = "oss://source-bucket/dataset"
    profile = _profile(tmp_path)
    profile = replace(
        profile,
        sources={
            **profile.sources,
            "oss": StoreProfile(
                provider="aliyun_oss",
                root_uri=oss_root,
                credential_profile="oss_read",
                options={"endpoint": "https://oss.example"},
            ),
        },
        datasets=profile.datasets
        + (
            DatasetRoute(
                source_root_uri=oss_root,
                mirror_root_uri=(tmp_path / "mirror-oss").as_uri(),
            ),
        ),
    )
    stores = StorageFactory(
        create_default_storage_registry(),
        credentials=MappingCredentialResolver(
            {"oss_read": {"access_key_id": "key", "access_key_secret": "secret"}}
        ),
    ).build(profile)
    try:
        roots = (oss_root, "modelscope://datasets/Team/One")
        snapshot = RemoteLeRobotMetadataPreparer(
            stores, OutputRouter(stores), max_workers=2
        ).prepare(
            roots,
            snapshot_path=tmp_path / "mixed-snapshot.json",
            report_path=tmp_path / "mixed-report.json",
        )
        assert tuple(dataset.dataset_uri for dataset in snapshot.datasets) == tuple(sorted(roots))
        assert set(snapshot.source_bindings) == set(roots)
        assert {key for _, key, _ in fake_oss.opened_objects} == {
            f"dataset/{key}" for key in hub.repos["One"]
        }
    finally:
        stores.close()


def test_recipe_revision_selector_is_generic_reader_input() -> None:
    recipe = GovernSpec.from_dict(
        {
            "name": "source-revision",
            "reader": {
                "type": "lerobot",
                "paths": ["modelscope://datasets/Team/One/lerobot"],
                "revisions": {"modelscope://datasets/Team/One": "main"},
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )
    assert recipe.reader_revisions == {"modelscope://datasets/Team/One": "main"}


def test_revision_selector_is_frozen_once_for_worker_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = _profile(tmp_path)
    source = profile.sources["one"]
    profile = replace(
        profile,
        sources={
            **profile.sources,
            "one": replace(source, options={"endpoint": "https://modelscope.cn"}),
        },
    )
    bound = bind_storage_profile_dataset_inputs(
        profile,
        ["modelscope://datasets/Team/One"],
        {"modelscope://datasets/Team/One": "main"},
    )
    calls: list[list[str]] = []

    def ls_remote(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(
            args,
            0,
            stdout=f"{COMMIT}\trefs/heads/main\n",
        )

    monkeypatch.setattr(modelscope.subprocess, "run", ls_remote)
    stores = StorageFactory(create_default_storage_registry()).build(bound)
    assert len(calls) == 1
    assert stores.profile is not None
    assert stores.profile.sources["one"].options["commit"] == COMMIT
    rebuilt = StorageFactory(create_default_storage_registry()).build(stores.profile)
    try:
        assert len(calls) == 1
        assert rebuilt.source_set.select_for_uri("modelscope://datasets/Team/One")[1].root_uri == (
            "modelscope://datasets/Team/One"
        )
        restored = restore_frozen_source_profiles(
            bound, stores.profile, create_default_storage_registry()
        )
        assert restored.sources["one"].options["commit"] == COMMIT
        changed = replace(
            bound,
            sources={
                **bound.sources,
                "one": replace(
                    bound.sources["one"],
                    options={"endpoint": "https://www.modelscope.ai", "revision": "main"},
                ),
            },
        )
        with pytest.raises(StorageConfigurationError, match="source settings changed"):
            restore_frozen_source_profiles(
                changed, stores.profile, create_default_storage_registry()
            )
    finally:
        stores.close()
        rebuilt.close()


def _paginated_hub() -> tuple[_Hub, dict[str, int]]:
    """One repo with 250 data files plus a wrapper injecting TotalCount."""

    hub = _Hub()
    hub.repos["One"].update({f"data/f{i:03d}.parquet": b"x" for i in range(250)})
    state = {"walks": 0}
    real_open = hub.open

    def with_total(request, timeout: int):
        response = real_open(request, timeout)
        parsed = urlsplit(request.full_url)
        if not parsed.path.endswith("/repo/tree"):
            return response
        query = parse_qs(parsed.query)
        root = query.get("Root", [""])[0]
        if root == "data" and int(query["PageNumber"][0]) == 1:
            state["walks"] += 1
        body = json.loads(response.read())
        body["Data"]["TotalCount"] = 250
        return _Response(json.dumps(body).encode())

    hub.open = with_total  # type: ignore[method-assign]
    return hub, state


def test_stat_retries_truncated_tree_enumeration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, state = _paginated_hub()
    real_open = hub.open

    def truncate_once(request, timeout: int):
        response = real_open(request, timeout)
        parsed = urlsplit(request.full_url)
        query = parse_qs(parsed.query)
        if (
            parsed.path.endswith("/repo/tree")
            and query.get("Root", [""])[0] == "data"
            and int(query["PageNumber"][0]) == 2
            and state["walks"] == 1
        ):
            body = json.loads(response.read())
            body["Data"]["Files"] = body["Data"]["Files"][:40]
            return _Response(json.dumps(body).encode())
        return response

    monkeypatch.setattr(modelscope._OPENER, "open", truncate_once)
    monkeypatch.setattr(modelscope.time, "sleep", lambda _seconds: None)
    stores = StorageFactory(
        create_default_storage_registry(), credentials=MappingCredentialResolver({})
    ).build(_profile(tmp_path))
    try:
        uri = "modelscope://datasets/Team/One/data/f202.parquet"
        _, source = stores.source_set.select_for_uri(uri)
        stat = source.stat(source.parse_location(uri, role=StorageRole.ARTIFACT))
        assert stat.size_bytes == 1
        assert state["walks"] == 2
    finally:
        stores.close()


def test_stat_persistent_truncation_is_retryable_not_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, state = _paginated_hub()
    real_open = hub.open

    def always_truncate(request, timeout: int):
        response = real_open(request, timeout)
        parsed = urlsplit(request.full_url)
        query = parse_qs(parsed.query)
        if (
            parsed.path.endswith("/repo/tree")
            and query.get("Root", [""])[0] == "data"
            and int(query["PageNumber"][0]) == 2
        ):
            body = json.loads(response.read())
            body["Data"]["Files"] = body["Data"]["Files"][:40]
            return _Response(json.dumps(body).encode())
        return response

    monkeypatch.setattr(modelscope._OPENER, "open", always_truncate)
    monkeypatch.setattr(modelscope.time, "sleep", lambda _seconds: None)
    stores = StorageFactory(
        create_default_storage_registry(), credentials=MappingCredentialResolver({})
    ).build(_profile(tmp_path))
    try:
        uri = "modelscope://datasets/Team/One/data/f202.parquet"
        _, source = stores.source_set.select_for_uri(uri)
        with pytest.raises(RetryableStorageError, match="kept truncating"):
            source.stat(source.parse_location(uri, role=StorageRole.ARTIFACT))
        assert state["walks"] == 3
    finally:
        stores.close()


def test_stat_complete_enumeration_proves_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub, state = _paginated_hub()
    monkeypatch.setattr(modelscope._OPENER, "open", hub.open)
    stores = StorageFactory(
        create_default_storage_registry(), credentials=MappingCredentialResolver({})
    ).build(_profile(tmp_path))
    try:
        uri = "modelscope://datasets/Team/One/data/missing.parquet"
        _, source = stores.source_set.select_for_uri(uri)
        with pytest.raises(StorageNotFoundError, match="does not exist at frozen commit"):
            source.stat(source.parse_location(uri, role=StorageRole.ARTIFACT))
        assert state["walks"] == 1
    finally:
        stores.close()
