from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import DataInvariantError
from recipe.common.core.fields import EpisodeFields
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import DatasetTask
from recipe.common.storage import (
    ArtifactState,
    OssArtifactStore,
    OutputRouter,
    PosixArtifactStore,
    StoragePreconditionFailedError,
    StorageProfile,
    StorageRole,
    StorageScope,
    StoreSet,
    TransferBudget,
    TransferStorageProfile,
    join_uri,
)
from recipe.deployment import DeploymentProfile
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.readers.lerobot_remote import RemoteLeRobotMetadataSnapshot
from recipe.govern.stages.readers.lerobot_repeat_benchmark import LeRobotRepeatBenchmarkReader


def _metadata(episode_count: int = 1, *, version: str = "v2.1") -> dict[str, bytes]:
    info = {
        "chunks_size": 1000,
        "codebase_version": version,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {},
        "fps": 30,
        "splits": {},
        "total_chunks": 1,
        "total_episodes": episode_count,
        "total_frames": episode_count,
        "total_tasks": 1,
        "total_videos": 0,
        "video_path": None,
    }
    episodes = b"".join(
        (json.dumps({"episode_index": index, "length": 1, "tasks": ["push"]}) + "\n").encode()
        for index in range(episode_count)
    )
    return {
        "meta/info.json": json.dumps(info).encode(),
        "meta/episodes.jsonl": episodes,
        "meta/tasks.jsonl": b'{"task_index":0,"task":"push"}\n',
    }


def _runtime_storage(
    tmp_path: Path,
    *,
    transport: FakeOssTransport | None = None,
) -> tuple[StoreSet, OutputRouter, FakeOssTransport]:
    fake = transport or FakeOssTransport()
    transfer = TransferStorageProfile(
        max_transfer_workers=2,
        max_pending_transfers=2,
    )
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "datasets": {
                    "provider": "aliyun_oss",
                    "root_uri": "oss://bucket/root",
                }
            },
            "datasets": [
                {
                    "source_root_uri": "oss://bucket/root",
                    "mirror_root_uri": (tmp_path / "datasets").resolve().as_uri(),
                }
            ],
            "cache": {
                "local_root": str(tmp_path / "cache"),
                "scope": "node_local",
            },
            "transfer": transfer.to_dict(),
        }
    )
    budget = TransferBudget(transfer)
    store = OssArtifactStore("oss://bucket/root", transport=fake)
    stores = StoreSet({"datasets": store}, profile=profile, transfer_budget=budget)
    return stores, OutputRouter(stores), fake


def _publish_dataset(
    fake: FakeOssTransport, name: str, *, episode_count: int = 1, version: str = "v2.1"
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    sink = pa.BufferOutputStream()
    pq.write_table(pa.table({"task_index": [0]}), sink)
    parquet_payload = sink.getvalue().to_pybytes()
    for relative, payload in _metadata(episode_count, version=version).items():
        fake.put_bytes(
            bucket="bucket",
            key=f"root/{name}/{relative}",
            payload=payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    for index in range(episode_count):
        fake.put_bytes(
            bucket="bucket",
            key=f"root/{name}/data/chunk-000/episode_{index:06d}.parquet",
            payload=parquet_payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )


def _configured_reader(
    paths: list[str],
    *,
    stores: StoreSet,
    router: OutputRouter,
) -> LeRobotReader:
    assert stores.profile is not None
    reader = LeRobotReader(paths)
    reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )
    return reader


def _bind_payload_stores(reader: LeRobotReader, stores: StoreSet) -> None:
    from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore

    for dataset_uri, loader in reader._remote_fields_loaders.items():
        loader._stores = stores
        loader._files = ManifestlessDatasetArtifactFileStore({dataset_uri: loader.cache_root})


def test_remote_input_duration_uses_prepared_metadata_without_more_storage_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "group/a", episode_count=2)
    _publish_dataset(fake, "group/b", episode_count=3)
    _publish_dataset(fake, "other", episode_count=4)
    reader = _configured_reader(
        ["oss://bucket/root/group", "oss://bucket/root/other"], stores=stores, router=router
    )
    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json", report_path=tmp_path / "report.json"
    )
    opened = tuple(fake.opened_objects)
    listed = tuple(fake.listed_prefixes)

    def reject_head(*args, **kwargs):
        raise AssertionError("duration statistics must not issue storage requests")

    monkeypatch.setattr(fake, "head_object", reject_head)
    summary = reader.freeze_task_plan().input_data_summary.to_dict()

    assert tuple(fake.opened_objects) == opened
    assert tuple(fake.listed_prefixes) == listed
    assert [root["dataset_count"] for root in summary["roots"]] == [2, 1]
    assert [root["duration_seconds"] for root in summary["roots"]] == pytest.approx(
        [5 / 30, 4 / 30]
    )
    assert summary["total"]["duration_seconds"] == pytest.approx(9 / 30)


def test_repeat_benchmark_reuses_one_remote_dataset_with_unique_episode_ids(
    tmp_path: Path,
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "sample", episode_count=2)
    source_uri = "oss://bucket/root/sample"
    assert stores.profile is not None
    reader = LeRobotRepeatBenchmarkReader([source_uri] * 3)
    reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )

    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json",
        report_path=tmp_path / "report.json",
    )
    plans = reader.build_task_plans()
    _bind_payload_stores(reader, stores)
    episodes = [
        episode
        for plan in plans
        for task in plan.tasks
        for episode in reader.read_episode_task(task).episodes
    ]

    assert snapshot is not None and snapshot.input_roots == (source_uri,)
    assert len(snapshot.datasets) == 1
    assert len(plans) == 1 and plans[0].manifest.expected_episode_count == 6
    assert [episode.source_ref.episode_key for episode in episodes] == [str(i) for i in range(6)]
    assert len({episode.episode_uid for episode in episodes}) == 6
    assert [episode.source_ref.data_path for episode in episodes] == [
        f"data/chunk-000/episode_{index % 2:06d}.parquet" for index in range(6)
    ]


def test_remote_reader_recurses_across_buckets_and_freezes_both_roots(tmp_path: Path) -> None:
    roots = ("oss://bucket-a/input-a", "oss://bucket-b/input-b")
    fake = FakeOssTransport()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
        }
    )
    stores = StoreSet(
        {
            "first": OssArtifactStore(roots[0], transport=fake),
            "second": OssArtifactStore(roots[1], transport=fake),
        },
        profile=profile,
    )
    router = OutputRouter(stores)
    reader = _configured_reader(list(reversed(roots)), stores=stores, router=router)
    for bucket, prefix in (("bucket-a", "input-a"), ("bucket-b", "input-b")):
        for relative, payload in _metadata(1).items():
            fake.put_bytes(
                bucket=bucket,
                key=f"{prefix}/group/same/{relative}",
                payload=payload,
                metadata={},
                forbid_overwrite=True,
                expected_etag=None,
            )
        if bucket == "bucket-a":
            partial = reader.prepare_remote_metadata(
                snapshot_path=tmp_path / "partial-snapshot.json",
                report_path=tmp_path / "partial-report.json",
            )
            assert partial is not None
            assert partial.skipped_input_roots == ("oss://bucket-b/input-b",)

    reader = _configured_reader(list(reversed(roots)), stores=stores, router=router)
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json", report_path=tmp_path / "report.json"
    )

    assert snapshot is not None and snapshot.input_roots == roots
    assert [item.dataset_uri for item in reader.discover_datasets()] == [
        f"{root}/group/same" for root in roots
    ]
    assert [item.cache_root for item in snapshot.datasets] == [
        tmp_path / "cache/oss%3A%2F%2Fbucket-a%2Finput-a/group/same",
        tmp_path / "cache/oss%3A%2F%2Fbucket-b%2Finput-b/group/same",
    ]
    assert RemoteLeRobotMetadataSnapshot.load(tmp_path / "snapshot.json") == snapshot
    plans = reader.build_task_plans()
    assert [plan.manifest.expected_episode_count for plan in plans] == [1, 1]
    assert [plan.tasks[0].episode_refs[0].source_ref.dataset_uri for plan in plans] == [
        f"{root}/group/same" for root in roots
    ]


@pytest.mark.ray
def test_cross_bucket_zero_episode_run_publishes_one_catalog(tmp_path: Path) -> None:
    roots = ("oss://bucket-a/input", "oss://bucket-b/input")
    fake = FakeOssTransport()
    for bucket, name in (("bucket-a", "a"), ("bucket-b", "b")):
        for relative, payload in _metadata(0).items():
            fake.put_bytes(
                bucket=bucket,
                key=f"input/group/{name}/{relative}",
                payload=payload,
                metadata={},
                forbid_overwrite=True,
                expected_etag=None,
            )
    publication = tmp_path / "publication"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "first": {"provider": "aliyun_oss", "root_uri": roots[0]},
                "second": {"provider": "aliyun_oss", "root_uri": roots[1]},
                "publication": {
                    "provider": "posix",
                    "root_uri": publication.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": root} for root in roots],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1024**3},
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    stores = StoreSet(
        {
            "first": OssArtifactStore(roots[0], transport=fake),
            "second": OssArtifactStore(roots[1], transport=fake),
            "publication": PosixArtifactStore(
                publication, scope=StorageScope.CLUSTER_SHARED, create=True
            ),
        },
        profile=profile,
    )
    recipe = GovernSpec.from_dict(
        {
            "name": "cross-bucket-zero",
            "reader": {"type": "lerobot", "paths": list(reversed(roots))},
            "pipeline": [],
            "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
        }
    )

    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="cross-bucket-zero")

    assert result.output.total_episodes == 0
    assert len(result.output.datasets) == 2
    assert len(result.output.catalogs) == 1
    catalog = result.output.catalogs[0]
    assert catalog.input_roots == roots
    assert catalog.row_count == 0
    assert catalog.manifest_ref.location.uri.startswith(publication.as_uri())
    assert result.cleanup is not None and result.cleanup.pending
    report = json.loads(
        (tmp_path / "runs/runs/cross-bucket-zero/cache-runtime-deletion.json").read_text()
    )
    assert len(report["residual_ranges"]) == 2
    assert all(not item["stop_confirmed"] for item in report["residual_ranges"])

    for bucket, name in (("bucket-a", "a"), ("bucket-b", "b")):
        for relative in _metadata(0):
            fake.objects.pop((bucket, f"input/group/{name}/{relative}"))
    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="cross-bucket-zero")
    assert resumed.output.catalogs[0].generation_id == catalog.generation_id


@pytest.mark.ray
@pytest.mark.parametrize(
    ("reader_type", "paths", "expected_episodes", "deletion_startup_failure"),
    [
        ("lerobot", ["oss://bucket/root/a", "oss://bucket/root/b"], 2, False),
        (
            "lerobot_repeat_benchmark",
            ["oss://bucket/root/a", "oss://bucket/root/a", "oss://bucket/root/b"],
            3,
            False,
        ),
        ("lerobot", ["oss://bucket/root/a", "oss://bucket/root/b"], 2, True),
    ],
)
def test_remote_checkpoint_run_connects_after_planning_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader_type: str,
    paths: list[str],
    expected_episodes: int,
    deletion_startup_failure: bool,
) -> None:
    from recipe.common.storage import (
        PosixArtifactStore,
        StorageProviderRegistry,
        StorageScope,
        create_default_storage_registry,
    )
    from recipe.executor.cluster import ClusterClient, ClusterState

    source_stores, _, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "a")
    _publish_dataset(fake, "b")
    assert source_stores.profile is not None
    publication_root = (tmp_path / "publication").resolve()
    profile_raw = source_stores.profile.to_dict()
    profile_raw["stores"]["publication"] = {
        "provider": "posix",
        "root_uri": publication_root.as_uri(),
        "scope": "cluster_shared",
        "options": {"create": True},
    }
    profile_raw["publication"] = {"mode": "unified", "store": "publication"}
    profile = StorageProfile.from_dict(profile_raw)
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(defaults.require("posix"))
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda _profile: None,
            validate_credential_strategy=lambda _profile, _credentials: None,
            build=lambda store_profile, _credentials, _budget: OssArtifactStore(
                store_profile.root_uri or "oss://bucket/root",
                transport=fake,
            ),
        )
    )
    registry.freeze()
    stores = StoreSet(
        {
            "datasets": source_stores["datasets"],
            "publication": PosixArtifactStore(
                publication_root, scope=StorageScope.CLUSTER_SHARED, create=True
            ),
        },
        profile=profile,
        transfer_budget=source_stores.transfer_budget,
        registry=registry,
    )
    cached_relative = "data/chunk-000/episode_000000.parquet"
    cached_payload = b"frozen-parquet-source"
    for name in ("a", "b"):
        cached = tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / name / cached_relative
        cached.parent.mkdir(parents=True)
        cached.write_bytes(cached_payload)
        cached.with_name(f"{cached.name}.complete.json").write_text(
            json.dumps(
                {
                    "schema_version": "4",
                    "source_identity": "existing-cache-fixture",
                    "relative_key": cached_relative,
                    "size_bytes": len(cached_payload),
                }
            ),
            encoding="utf-8",
        )
    recipe = GovernSpec.from_dict(
        {
            "name": "remote-checkpoint",
            "reader": {
                "type": reader_type,
                "paths": paths,
                "validators": [],
                "max_episodes_per_task": 100,
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )
    cluster = ClusterClient(num_cpus=2)
    starts = 0
    original_start = ClusterClient.start
    original_prepare = Runtime._prepare_task_plan

    def count_start(client: ClusterClient) -> str:
        nonlocal starts
        if client is cluster:
            starts += 1
        return original_start(client)

    def prepare_without_ray(self: Runtime, *args: object, **kwargs: object) -> object:
        assert cluster.state is ClusterState.NEW
        return original_prepare(self, *args, **kwargs)

    monkeypatch.setattr(ClusterClient, "start", count_start)
    monkeypatch.setattr(Runtime, "_prepare_task_plan", prepare_without_ray)
    if deletion_startup_failure:
        from recipe.executor.ray_data import cache_deletion, cache_topology

        def unavailable(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("injected cache deletion Actor startup failure")

        monkeypatch.setattr(cache_deletion, "CacheDeletionCoordinator", unavailable)
        monkeypatch.setattr(cache_topology, "ResidualCacheDeletionCoordinator", unavailable)

    result = Runtime(
        cluster_client=cluster,
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="remote-checkpoint")

    assert result.output.total_episodes == expected_episodes
    assert starts == 1
    assert cluster.state is ClusterState.CLOSED
    assert (tmp_path / "runs" / "runs" / "remote-checkpoint" / "batch-ingestion.json").is_file()
    if deletion_startup_failure:
        assert result.cleanup is not None and result.cleanup.pending
        assert result.cleanup.reason is not None and "startup failure" in result.cleanup.reason
        receipt = json.loads(
            (tmp_path / "runs" / "runs" / "remote-checkpoint" / "cache-cleanup.json").read_text(
                encoding="utf-8"
            )
        )
        assert receipt["status"] == "pending"
        assert (
            tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a" / cached_relative
        ).is_file()
        startup_report = json.loads(
            (
                tmp_path / "runs" / "runs" / "remote-checkpoint" / "cache-runtime-deletion.json"
            ).read_text()
        )
        assert startup_report["failure_count"] == 1
        assert len(startup_report["residual_ranges"]) == 2
        return
    assert result.cleanup is not None
    if reader_type == "lerobot":
        assert result.cleanup.pending
        deletion_report = json.loads(
            (
                tmp_path / "runs" / "runs" / "remote-checkpoint" / "cache-runtime-deletion.json"
            ).read_text()
        )
        assert deletion_report["schema_version"] == "2"
        assert deletion_report["dispatched_tasks"] == 2
        assert deletion_report["completed_tasks"] == 2
        assert deletion_report["deleted_files"] == 4
        assert deletion_report["errors"] == []
        assert len(deletion_report["residual_ranges"]) == 2
        assert all(item["stop_confirmed"] for item in deletion_report["actors"])
        assert all(
            not (
                tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / name / cached_relative
            ).exists()
            for name in ("a", "b")
        )
        assert all(
            (tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / name / "meta/info.json").exists()
            for name in ("a", "b")
        )
    else:
        assert result.cleanup.status == "complete"
        assert not (tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a").exists()
        assert not (tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "b").exists()

    replay_cluster = ClusterClient(num_cpus=2)
    replay = Runtime(
        cluster_client=replay_cluster,
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="remote-checkpoint")
    assert replay.output.total_episodes == expected_episodes
    assert replay.cleanup == result.cleanup
    assert replay_cluster.state is ClusterState.NEW

    pending_dataset = tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a"
    pending_dataset.mkdir(parents=True, exist_ok=True)
    (pending_dataset / "incomplete-download").write_bytes(b"stale")
    receipt = tmp_path / "runs" / "runs" / "remote-checkpoint" / "cache-cleanup.json"
    receipt.write_text(
        json.dumps({"status": "pending", "deleted": [], "reason": "interrupted"}),
        encoding="utf-8",
    )
    retry_cluster = ClusterClient(num_cpus=2)
    retried = Runtime(
        cluster_client=retry_cluster,
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="remote-checkpoint")
    assert retried.cleanup is not None and retried.cleanup.pending
    assert retry_cluster.state is ClusterState.NEW
    assert (pending_dataset / "incomplete-download").read_bytes() == b"stale"


@pytest.mark.parametrize("version", ["v2.0", "v2.1"])
def test_remote_reader_discovers_prepares_and_restores_exact_three_file_closure(
    tmp_path: Path,
    version: str,
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "b", episode_count=2)
    _publish_dataset(fake, "a", episode_count=1, version=version)
    snapshot_path = tmp_path / "plan" / "reader-metadata.json"
    report_path = tmp_path / "run" / "metadata-preparation.json"
    reader = _configured_reader(
        ["oss://bucket/root"],
        stores=stores,
        router=router,
    )

    snapshot = reader.prepare_remote_metadata(
        snapshot_path=snapshot_path,
        report_path=report_path,
    )
    assert snapshot is not None
    source = reader.freeze_task_plan()
    tasks = tuple(
        task for manifest in source.manifests for task in source.iter_dataset_tasks(manifest)
    )

    assert [dataset.dataset_uri for dataset in snapshot.datasets] == [
        "oss://bucket/root/a",
        "oss://bucket/root/b",
    ]
    assert [dataset.cache_root for dataset in snapshot.datasets] == [
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a",
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "b",
    ]
    assert (
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a" / "meta" / "info.json"
    ).is_file()
    assert not (
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "a" / "meta" / "info.json"
    ).is_symlink()
    assert (
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "b" / "meta" / "episodes.jsonl"
    ).is_file()
    assert not (
        tmp_path / "datasets" / "oss%3A%2F%2Fbucket%2Froot" / "b" / "meta" / "episodes.jsonl"
    ).is_symlink()
    assert all(
        artifact.state is ArtifactState.PRESENT_UNVERIFIED and artifact.version is not None
        for dataset in snapshot.datasets
        for artifact in dataset.artifacts
    )
    assert len(tasks) == 2
    assert sum(len(task.episode_refs) for task in tasks) == 3
    assert all(
        ref.source_ref.dataset_uri.startswith("oss://bucket/root/")
        for task in tasks
        for ref in task.episode_refs
    )
    assert source.required_metadata_bytes == snapshot.byte_count
    assert (
        json.loads(
            (snapshot.datasets[0].cache_root / "meta/info.json").read_text(encoding="utf-8")
        )["codebase_version"]
        == version
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dataset_count"] == 2
    assert report["metadata_file_count"] == 6

    assert report["max_active_preparations_observed"] <= 2
    assert RemoteLeRobotMetadataSnapshot.load(snapshot_path) == snapshot

    for bucket, key in tuple(fake.objects):
        if "/meta/" in key:
            del fake.objects[(bucket, key)]
    recovering = _configured_reader(
        ["oss://bucket/root"],
        stores=stores,
        router=router,
    )
    assert (
        recovering.restore_prepared_remote_metadata(
            snapshot_path,
            report_path=report_path,
        )
        == snapshot
    )
    assert json.loads(report_path.read_text(encoding="utf-8"))["status"] == "restored"

    restored = _configured_reader(
        ["oss://bucket/root"],
        stores=stores,
        router=router,
    )
    restored.restore_remote_metadata(
        snapshot_path,
        expected_source_identity=source.source_identity,
    )
    restored_source = restored.freeze_task_plan()
    assert restored_source.source_identity == source.source_identity
    assert (
        tuple(
            task
            for manifest in restored_source.manifests
            for task in restored_source.iter_dataset_tasks(manifest)
        )
        == tasks
    )
    stores.close()


@pytest.mark.parametrize("rejection", ["exception", "semantic_status"])
def test_remote_plan_restores_complete_source_after_dataset_stage_skip(
    tmp_path: Path, rejection: str
) -> None:
    from recipe.govern.pipeline.task_plan_store import TaskPlanStore

    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=2)
    _publish_dataset(fake, "bad", episode_count=3)
    calls: list[str] = []

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            calls.append(task.manifest.dataset_uri)
            if task.manifest.dataset_uri == "oss://bucket/root/bad":
                if rejection == "exception":
                    raise DataInvariantError("invalid dataset")
                return task.with_operator_result(
                    "dataset_semantic_parsing_status",
                    {"success": False, "error_type": "DataInvariantError", "error": "invalid view"},
                )
            return task

    reader = LeRobotReader(["oss://bucket/root"], dataset_stages=[CheckStage()])
    assert stores.profile is not None
    reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )
    snapshot_path = tmp_path / "reader-metadata.json"
    try:
        snapshot = reader.prepare_remote_metadata(
            snapshot_path=snapshot_path, report_path=tmp_path / "metadata-report.json"
        )
        assert snapshot is not None
        source = reader.freeze_task_plan(skip_report_path=tmp_path / "dataset-plan-skips.json")
        assert source.required_metadata_bytes == snapshot.byte_count
        plan_store = TaskPlanStore(tmp_path / "task-plan")
        frozen = plan_store.prepare(source, memory_budget_bytes=0, persist=True).source
        assert [manifest.dataset_uri for manifest in frozen.manifests] == ["oss://bucket/root/good"]
        tasks = tuple(frozen.iter_dataset_tasks(frozen.manifests[0]))
        assert sum(len(task.episode_refs) for task in tasks) == 2
        assert sorted(calls) == ["oss://bucket/root/bad", "oss://bucket/root/good"]
        opened = tuple(fake.opened_objects)
        listed = tuple(fake.listed_prefixes)

        restored = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
        restored.restore_remote_metadata(
            snapshot_path, expected_source_identity=frozen.source_identity
        )
        reopened = plan_store.open_source()

        assert reopened.source_identity == frozen.source_identity
        assert reopened.manifests == frozen.manifests
        assert tuple(reopened.iter_dataset_tasks(reopened.manifests[0])) == tasks
        assert len(restored.discover_datasets()) == 2
        assert len(calls) == 2
        assert tuple(fake.opened_objects) == opened
        assert tuple(fake.listed_prefixes) == listed
        assert (
            json.loads((tmp_path / "dataset-plan-skips.json").read_text())["skipped_dataset_count"]
            == 1
        )
    finally:
        stores.close()


@pytest.mark.parametrize("change", ["rejected_metadata", "add_dataset", "remove_rejected_dataset"])
def test_remote_dataset_skip_keeps_full_discovery_change_detection(
    tmp_path: Path, change: str
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good")
    _publish_dataset(fake, "bad")

    class CheckStage(Stage[DatasetTask, DatasetTask]):
        def __init__(self) -> None:
            super().__init__(name="check", role=StageRole.PROCESSOR)

        def process(self, task: DatasetTask) -> DatasetTask:
            if task.manifest.dataset_uri == "oss://bucket/root/bad":
                raise DataInvariantError("invalid dataset")
            return task

    reader = LeRobotReader(["oss://bucket/root"], dataset_stages=[CheckStage()])
    assert stores.profile is not None
    reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )
    try:
        reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "metadata.json", report_path=tmp_path / "report.json"
        )
        identity = reader.freeze_task_plan().source_identity
        reader.verify_discovery_source_identity(identity)
        if change == "rejected_metadata":
            key = "root/bad/meta/info.json"
            fake.corrupt(
                "bucket", key, fake.objects[("bucket", key)].payload + b" ", preserve_metadata=False
            )
        elif change == "add_dataset":
            _publish_dataset(fake, "added")
        else:
            for bucket, key in tuple(fake.objects):
                if key.startswith("root/bad/"):
                    del fake.objects[(bucket, key)]
        fresh = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
        fresh.prepare_remote_metadata(
            snapshot_path=tmp_path / "fresh-metadata.json",
            report_path=tmp_path / "fresh-report.json",
        )
        with pytest.raises(DataInvariantError, match="Reader discovery differs"):
            fresh.verify_discovery_source_identity(identity)
    finally:
        stores.close()


def test_remote_reader_excludes_orphans_prefixed_prefixes_from_discovery(
    tmp_path: Path,
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good")
    _publish_dataset(fake, "_orphans/franka")
    _publish_dataset(fake, "group/_orphans-archive/dataset")
    snapshot_path = tmp_path / "run" / "reader-metadata.json"
    report_path = tmp_path / "run" / "metadata-preparation.json"
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=router)

    snapshot = reader.prepare_remote_metadata(
        snapshot_path=snapshot_path,
        report_path=report_path,
    )

    assert snapshot is not None
    assert [item.dataset_uri for item in snapshot.datasets] == ["oss://bucket/root/good"]
    report = json.loads(report_path.read_text())
    assert report["dataset_count"] == 1
    assert report["skipped_dataset_count"] == 0
    assert report["skipped_datasets"] == []
    stores.close()


def test_bucket_root_reader_discovers_dataset_and_prepares_mirror(tmp_path: Path) -> None:
    original_stores, _, fake = _runtime_storage(tmp_path)
    assert original_stores.profile is not None
    profile_raw = original_stores.profile.to_dict()
    profile_raw["stores"]["datasets"]["root_uri"] = "oss://bucket/"
    profile_raw["datasets"][0]["source_root_uri"] = "oss://bucket/"
    profile = StorageProfile.from_dict(profile_raw)
    stores = StoreSet(
        {"datasets": OssArtifactStore("oss://bucket/", transport=fake)},
        profile=profile,
        transfer_budget=original_stores.transfer_budget,
    )
    for relative, payload in _metadata().items():
        fake.put_bytes(
            bucket="bucket",
            key=f"group/dataset/{relative}",
            payload=payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    reader = _configured_reader(["oss://bucket/"], stores=stores, router=OutputRouter(stores))

    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json",
        report_path=tmp_path / "report.json",
    )

    assert snapshot is not None
    assert snapshot.input_roots == ("oss://bucket/",)
    assert [dataset.dataset_uri for dataset in snapshot.datasets] == ["oss://bucket/group/dataset"]
    assert (
        snapshot.datasets[0].cache_root == tmp_path / "datasets/oss%3A%2F%2Fbucket%2F/group/dataset"
    )
    assert (tmp_path / "datasets/oss%3A%2F%2Fbucket%2F/group/dataset/meta/info.json").is_file()
    assert reader.freeze_task_plan().manifests[0].expected_episode_count == 1


@pytest.mark.ray
def test_bucket_root_zero_episode_run_publishes_catalog(tmp_path: Path) -> None:
    fake = FakeOssTransport()
    for relative, payload in _metadata(0).items():
        fake.put_bytes(
            bucket="bucket",
            key=f"group/dataset/{relative}",
            payload=payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    publication = tmp_path / "publication"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {"provider": "aliyun_oss", "root_uri": "oss://bucket/"},
                "publication": {
                    "provider": "posix",
                    "root_uri": publication.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": "oss://bucket/"}],
            "cache": {"local_root": str(tmp_path / "cache"), "scope": "node_local"},
            "catalog": {"local_root": str(tmp_path / "catalog"), "max_bytes": 1024**3},
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    stores = StoreSet(
        {
            "source": OssArtifactStore("oss://bucket/", transport=fake),
            "publication": PosixArtifactStore(
                publication, scope=StorageScope.CLUSTER_SHARED, create=True
            ),
        },
        profile=profile,
    )
    recipe = GovernSpec.from_dict(
        {
            "name": "bucket-root-zero",
            "reader": {"type": "lerobot", "paths": ["oss://bucket/"]},
            "pipeline": [],
            "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
        }
    )

    result = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path / "runs"),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(recipe, run_id="bucket-root-zero")

    assert result.output.total_episodes == 0
    assert len(result.output.datasets) == len(result.output.catalogs) == 1
    assert result.output.catalogs[0].manifest_ref.location.uri.startswith(
        publication.as_uri() + "/collections/collection-"
    )


def test_remote_reader_skips_incomplete_explicit_root_and_freezes_diagnostic(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=0)
    _publish_dataset(fake, "bad", episode_count=0)
    fake.objects.pop(("bucket", "root/bad/meta/tasks.jsonl"))
    snapshot_path = tmp_path / "run" / "reader-metadata.json"
    report_path = tmp_path / "run" / "metadata-preparation.json"
    roots = ["oss://bucket/root/bad", "oss://bucket/root/good"]
    reader = _configured_reader(roots, stores=stores, router=router)

    snapshot = reader.prepare_remote_metadata(snapshot_path=snapshot_path, report_path=report_path)
    assert snapshot is not None
    assert [item.dataset_uri for item in reader.discover_datasets()] == ["oss://bucket/root/good"]
    assert snapshot.skipped_input_roots == ("oss://bucket/root/bad",)
    report = json.loads(report_path.read_text())
    assert report["skipped_datasets"] == [
        {
            "dataset_uri": "oss://bucket/root/bad",
            "input_root_uri": "oss://bucket/root/bad",
            "missing_paths": ["meta/tasks.jsonl"],
            "reason": "missing_required_metadata",
        }
    ]
    assert "oss://bucket/root/bad" in caplog.text
    legacy_v3 = replace(snapshot, schema_version="3")
    legacy_v3_path = tmp_path / "run" / "legacy-v3-reader-metadata.json"
    legacy_v3.write(legacy_v3_path)
    assert RemoteLeRobotMetadataSnapshot.load(legacy_v3_path) == legacy_v3

    resumed = _configured_reader(roots, stores=stores, router=router)
    restored = resumed.prepare_remote_metadata(snapshot_path=snapshot_path, report_path=report_path)
    assert restored == snapshot
    assert json.loads(report_path.read_text())["skipped_input_roots"] == ["oss://bucket/root/bad"]
    fake.put_bytes(
        bucket="bucket",
        key="root/bad/meta/tasks.jsonl",
        payload=_metadata(0)["meta/tasks.jsonl"],
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    fresh = _configured_reader(roots, stores=stores, router=router)
    new_snapshot = fresh.prepare_remote_metadata(
        snapshot_path=tmp_path / "new-run" / "reader-metadata.json",
        report_path=tmp_path / "new-run" / "metadata-preparation.json",
    )
    assert new_snapshot is not None
    assert len(new_snapshot.datasets) == 2
    stores.close()


def test_remote_reader_all_incomplete_roots_fail_at_combined_discovery(tmp_path: Path) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "bad", episode_count=0)
    fake.objects.pop(("bucket", "root/bad/meta/info.json"))
    reader = _configured_reader(["oss://bucket/root/bad"], stores=stores, router=router)
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run" / "reader-metadata.json",
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )

    assert snapshot is not None and snapshot.datasets == ()
    with pytest.raises(DataInvariantError, match="across all input roots"):
        reader.discover_datasets()
    stores.close()


def test_remote_reader_reports_missing_meta_directory_from_data_chunk(tmp_path: Path) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=0)
    _publish_dataset(fake, "bad", episode_count=1)
    for relative in _metadata(1):
        fake.objects.pop(("bucket", f"root/bad/{relative}"))
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=router)

    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run" / "reader-metadata.json",
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )

    assert snapshot is not None
    assert [dataset.dataset_uri for dataset in snapshot.datasets] == ["oss://bucket/root/good"]
    assert snapshot.skipped_datasets[0].missing_paths == (
        "meta/episodes.jsonl",
        "meta/info.json",
        "meta/tasks.jsonl",
    )
    stores.close()


@pytest.mark.parametrize(
    "index, expected", [(0, "push"), (99, "task with typo"), (None, "task with typo")]
)
def test_remote_reader_accepts_episode_descriptions_not_in_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: int | None, expected: str
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=0)
    _publish_dataset(fake, "bad", episode_count=1)
    fake.put_bytes(
        bucket="bucket",
        key="root/bad/meta/episodes.jsonl",
        payload=b'{"episode_index":0,"length":1,"tasks":["task with typo"]}\n',
        metadata={},
        forbid_overwrite=False,
        expected_etag=None,
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    sink = pa.BufferOutputStream()
    pq.write_table(
        pa.table({"task_index": [index]} if index is not None else {"timestamp": [0.0]}), sink
    )
    fake.corrupt(
        "bucket",
        "root/bad/data/chunk-000/episode_000000.parquet",
        sink.getvalue().to_pybytes(),
        preserve_metadata=False,
    )
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
    snapshot_path = tmp_path / "run" / "reader-metadata.json"
    report_path = tmp_path / "run" / "metadata-preparation.json"

    snapshot = reader.prepare_remote_metadata(snapshot_path=snapshot_path, report_path=report_path)

    assert snapshot is not None
    assert [dataset.dataset_uri for dataset in snapshot.datasets] == [
        "oss://bucket/root/bad",
        "oss://bucket/root/good",
    ]
    assert snapshot.skipped_datasets == ()
    report = json.loads(report_path.read_text())
    assert report["skipped_datasets"] == []
    _bind_payload_stores(reader, stores)
    plans = reader.build_task_plans()
    assert plans[0].tasks[0].episode_refs[0].task_names == (expected,)
    assert plans[0].tasks[0].episode_refs[0].source_ref.data_version is not None
    assert plans[0].tasks[0].episode_refs[0].task_indices == (None if index is None else (index,))
    opened_before = tuple(fake.opened_objects)

    def unexpected_head(*, bucket: str, key: str) -> None:
        raise AssertionError(f"S2 must not stat payloads: {bucket}/{key}")

    monkeypatch.setattr(fake, "head_object", unexpected_head)
    episode = reader.read_episode_task(plans[0].tasks[0]).episodes[0]
    assert tuple(fake.opened_objects) == opened_before
    assert episode.metadata["task_description"] == expected
    assert episode.ref.task_names == (expected,)
    assert RemoteLeRobotMetadataSnapshot.load(snapshot_path) == snapshot
    stores.close()


def test_reader_accepts_local_dataset_when_every_remote_root_is_skipped(tmp_path: Path) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "bad", episode_count=0)
    fake.objects.pop(("bucket", "root/bad/meta/tasks.jsonl"))
    local = tmp_path / "local"
    for relative, payload in _metadata(0).items():
        target = local / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    reader = _configured_reader(["oss://bucket/root/bad", str(local)], stores=stores, router=router)

    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run" / "reader-metadata.json",
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )

    assert [plan.manifest.dataset_uri for plan in reader.build_task_plans()] == [
        local.resolve().as_uri()
    ]
    stores.close()


def test_remote_snapshot_v2_identity_remains_readable(tmp_path: Path) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=0)
    reader = _configured_reader(["oss://bucket/root/good"], stores=stores, router=router)
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run" / "reader-metadata.json",
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )
    assert snapshot is not None
    legacy = RemoteLeRobotMetadataSnapshot(
        snapshot.datasets, snapshot.input_roots, schema_version="2"
    )
    legacy_path = tmp_path / "run" / "legacy-reader-metadata.json"
    legacy.write(legacy_path)

    assert RemoteLeRobotMetadataSnapshot.load(legacy_path) == legacy
    legacy_reader = _configured_reader(["oss://bucket/root/good"], stores=stores, router=router)
    legacy_reader.prepare_remote_metadata(
        snapshot_path=legacy_path,
        report_path=tmp_path / "run" / "legacy-preparation.json",
    )
    restored = _configured_reader(["oss://bucket/root/good"], stores=stores, router=router)
    restored.restore_remote_metadata(
        legacy_path,
        expected_source_identity=legacy_reader.freeze_task_plan().source_identity,
    )
    stores.close()


@pytest.mark.parametrize("schema_version", ["3", "4"])
def test_remote_snapshot_rejects_dataset_outside_input_roots(
    tmp_path: Path, schema_version: str
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "good", episode_count=0)
    reader = _configured_reader(["oss://bucket/root/good"], stores=stores, router=router)
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run" / "reader-metadata.json",
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )
    assert snapshot is not None
    with pytest.raises(ValueError, match="outside the input roots"):
        replace(
            snapshot,
            schema_version=schema_version,
            input_roots=("oss://bucket/other",),
            skipped_input_roots=("oss://bucket/other",),
        )
    raw = snapshot.to_dict()
    raw["schema_version"] = schema_version
    raw["input_roots"] = ["oss://bucket/other"]
    raw["skipped_input_roots"] = ["oss://bucket/other"]
    digest = hashlib.sha256()
    for value in (
        {"input_roots": raw["input_roots"]},
        *raw["datasets"],
        {
            "skipped_datasets": raw["skipped_datasets"],
            "skipped_input_roots": raw["skipped_input_roots"],
        },
    ):
        digest.update((json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode())
    raw["source_identity"] = digest.hexdigest()
    corrupted_path = tmp_path / "run" / "corrupted-reader-metadata.json"
    corrupted_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DataInvariantError, match="outside the input roots"):
        RemoteLeRobotMetadataSnapshot.load(corrupted_path)
    stores.close()


def test_remote_snapshot_rejects_retired_basename_mirror_layout(tmp_path: Path) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset")
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
    snapshot_path = tmp_path / "plan" / "reader-metadata.json"
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=snapshot_path,
        report_path=tmp_path / "run" / "preparation.json",
    )
    assert snapshot is not None
    dataset = snapshot.datasets[0]
    retired = replace(
        snapshot,
        datasets=(replace(dataset, cache_root=tmp_path / "datasets/dataset"),),
    )
    retired.write(snapshot_path)
    resumed = _configured_reader(["oss://bucket/root"], stores=stores, router=router)
    with pytest.raises(DataInvariantError, match="different Dataset mirror layout"):
        resumed.prepare_remote_metadata(
            snapshot_path=snapshot_path,
            report_path=tmp_path / "run" / "resumed-preparation.json",
        )
    stores.close()


def test_remote_plan_defers_episode_object_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset", episode_count=1025)
    info_key = "root/dataset/meta/info.json"
    info = json.loads(fake.objects[("bucket", info_key)].payload)
    info["features"] = {"observation.images.camera": {"dtype": "video"}}
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    fake.corrupt("bucket", info_key, json.dumps(info).encode(), preserve_metadata=False)
    video_key = "root/dataset/videos/chunk-000/observation.images.camera/episode_000000.mp4"
    fake.put_bytes(
        bucket="bucket",
        key=video_key,
        payload=b"frozen-video",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    reader = _configured_reader(["oss://bucket/root/dataset"], stores=stores, router=router)
    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "plan" / "metadata.json",
        report_path=tmp_path / "run" / "preparation.json",
    )
    with monkeypatch.context() as planning:
        planning.setattr(
            fake, "head_object", lambda **_: pytest.fail("planning requested OSS HEAD")
        )
        task_source = reader.freeze_task_plan()
        tasks = tuple(task_source.iter_dataset_tasks(task_source.manifests[0]))
    assert sum(len(task.episode_refs) for task in tasks) == 1025
    task = tasks[0]
    source = task.episode_refs[0].source_ref
    assert source.media_refs == ()
    assert source.data_version is None
    _bind_payload_stores(reader, stores)
    episode = reader.read_episode_task(task).episodes[0]
    assert episode.media["observation.images.camera"].source_ref.version is None
    fake.corrupt("bucket", video_key, b"new-version", preserve_metadata=False)
    assert fake.objects[("bucket", video_key)].payload == b"new-version"
    stores.close()


@pytest.mark.parametrize("dedup", [False, True])
def test_opensearch_binding_does_not_scan_video_or_parquet_during_planning(
    tmp_path, monkeypatch, dedup
):
    from recipe.govern.registry import create_builtin_registry

    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset", episode_count=4)
    info_key = "root/dataset/meta/info.json"
    info = json.loads(fake.objects[("bucket", info_key)].payload)
    info["features"] = {key: {"dtype": "video", "shape": [8, 8, 3]} for key in ("left", "right")}
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    )
    info["total_videos"] = 8
    fake.corrupt("bucket", info_key, json.dumps(info).encode(), preserve_metadata=False)
    spec = GovernSpec.from_dict(
        {
            "name": "reference",
            "reader": {"type": "lerobot", "paths": ["oss://bucket/root/dataset"]},
            "pipeline": [
                {
                    "video_embedding": {
                        "output_mode": "opensearch",
                        "model_id": "embedding-v1",
                        "base_url": "https://unused.invalid",
                        "dimension": 2,
                    }
                }
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    if dedup:
        raw = spec.to_dict()
        raw["pipeline"].append(
            {
                "converge": {
                    "op": "dataset_embedding_dedup",
                    "feature_from": "pipeline.0.video_embedding",
                    "similarity_threshold": 0.99,
                    "provider": {
                        "type": "inline_evidence",
                        "fields": {"operator_results": "operator_results"},
                    },
                }
            }
        )
        spec = GovernSpec.from_dict(raw)
    components = spec.bind(
        create_builtin_registry(
            opensearch_client_factory=lambda: pytest.fail("planning opened a service client")
        )
    )
    reader = components.reader
    reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )
    try:
        reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "metadata.json", report_path=tmp_path / "metadata-report.json"
        )
        original = fake.head_object

        def head(**kwargs):
            assert "/data/" not in kwargs["key"] and "/videos/" not in kwargs["key"]
            return original(**kwargs)

        monkeypatch.setattr(fake, "head_object", head)
        source = reader.freeze_task_plan()
        tasks = tuple(source.iter_dataset_tasks(source.manifests[0]))
        assert sum(len(task.episode_refs) for task in tasks) == 4
        assert all(
            ref.source_ref.data_version is None for task in tasks for ref in task.episode_refs
        )
        from recipe.govern.pipeline.task_plan_store import TaskPlanStore

        plan_store = TaskPlanStore(tmp_path / "task-plan")
        prepared = plan_store.prepare(source, memory_budget_bytes=0, persist=True)
        reader.restore_remote_metadata(
            tmp_path / "metadata.json",
            expected_source_identity=prepared.source.source_identity,
        )
        restored = plan_store.open_source()
        restored_tasks = tuple(restored.iter_dataset_tasks(restored.manifests[0]))
        assert restored_tasks == tasks
        assert all(
            ref.source_ref.media_refs == () for task in restored_tasks for ref in task.episode_refs
        )
    finally:
        stores.close()


def test_remote_episode_fields_redownload_after_user_removes_copy(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore

    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset")
    info_key = "root/dataset/meta/info.json"
    info = json.loads(fake.objects[("bucket", info_key)].payload)
    info["features"] = {"action": {"dtype": "float32", "shape": [1]}}
    fake.corrupt("bucket", info_key, json.dumps(info).encode(), preserve_metadata=False)
    parquet = tmp_path / "episode.parquet"
    pq.write_table(pa.table({"action": [[1.0]]}), parquet)
    parquet_key = "root/dataset/data/chunk-000/episode_000000.parquet"
    fake.corrupt("bucket", parquet_key, parquet.read_bytes(), preserve_metadata=False)
    reader = _configured_reader(["oss://bucket/root/dataset"], stores=stores, router=router)
    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "plan" / "metadata.json",
        report_path=tmp_path / "run" / "preparation.json",
    )
    task_source = reader.freeze_task_plan()
    task = next(task_source.iter_dataset_tasks(task_source.manifests[0]))
    ref = task.episode_refs[0]
    dataset_uri = ref.source_ref.dataset_uri

    def bind() -> None:
        loader = reader._remote_fields_loaders[dataset_uri]
        loader._stores = stores
        metadata_loader = reader._remote_metadata_loaders[dataset_uri]
        loader._files = ManifestlessDatasetArtifactFileStore(
            {dataset_uri: metadata_loader.dataset.cache_root},
        )
        metadata_loader._stores = stores
        metadata_loader._files = ManifestlessDatasetArtifactFileStore(
            {dataset_uri: metadata_loader.dataset.cache_root},
        )

    bind()
    first = reader.read_episode_task(task).episodes[0]
    assert first.fields["action"]
    assert ref.source_ref.data_path is not None
    original_path = (
        reader._remote_metadata_loaders[dataset_uri].dataset.cache_root / ref.source_ref.data_path
    )
    assert original_path.is_file() and not original_path.is_symlink()
    assert original_path.is_file()
    first_gets = len(fake.opened_objects)
    assert first_gets > 0

    assert reader.read_episode_task(task).episodes[0].fields["action"]
    assert len(fake.opened_objects) == first_gets
    original_path.unlink()
    original_path.with_name(original_path.name + ".complete.json").unlink()
    assert not original_path.exists()

    bind()
    second = reader.read_episode_task(task).episodes[0]
    assert second.fields["action"] == first.fields["action"]
    assert original_path.is_file() and not original_path.is_symlink()
    assert len(fake.opened_objects) > first_gets

    pinned_episode = reader.read_episode_task(task).episodes[0]
    assert isinstance(pinned_episode.fields, EpisodeFields)
    _, source = stores.source_set.select_for_uri(dataset_uri)
    location = source.parse_location(
        join_uri(dataset_uri, ref.source_ref.data_path), role=StorageRole.ARTIFACT
    )
    stat = source.stat(location)
    raw = original_path.read_bytes()
    pinned_episode.fields.pin_source(
        version=stat.version, size_bytes=stat.size_bytes, sha256=hashlib.sha256(raw).hexdigest()
    )
    original_path.write_bytes(b"X" + raw[1:])
    with pytest.raises(StoragePreconditionFailedError, match="Parquet checksum differs"):
        pinned_episode.fields["action"]
    stores.close()


def test_remote_metadata_loader_refreshes_stale_mirror_file(tmp_path: Path) -> None:
    from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore

    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset")
    reader = _configured_reader(["oss://bucket/root/dataset"], stores=stores, router=router)
    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "plan" / "metadata.json",
        report_path=tmp_path / "run" / "preparation.json",
    )
    dataset_uri = "oss://bucket/root/dataset"
    loader = reader._remote_metadata_loaders[dataset_uri]
    loader._stores = stores
    loader._files = ManifestlessDatasetArtifactFileStore({dataset_uri: loader.dataset.cache_root})
    path = loader.dataset.cache_root / "meta/info.json"
    original = path.read_bytes()
    path.write_bytes(b"x" * len(original))
    marker = path.with_name(path.name + ".complete.json")
    record = json.loads(marker.read_text(encoding="utf-8"))
    record["source_identity"] = "other-dataset"
    marker.write_text(json.dumps(record), encoding="utf-8")

    assert loader.materialize("meta/info.json") == path
    assert path.read_bytes() == original
    stores.close()


def test_remote_reader_rejects_version_change_between_freeze_and_download(
    tmp_path: Path,
) -> None:
    class ReplacingTransport(FakeOssTransport):
        def __init__(self) -> None:
            super().__init__()
            self.replaced = False

        def open_object(self, **kwargs: object):  # type: ignore[no-untyped-def]
            if not self.replaced:
                self.replaced = True
                self.corrupt(
                    "bucket",
                    "root/dataset/meta/info.json",
                    b'{"replacement":true}',
                    preserve_metadata=False,
                )
            return super().open_object(**kwargs)  # type: ignore[arg-type]

    transport = ReplacingTransport()
    stores, router, fake = _runtime_storage(tmp_path, transport=transport)
    _publish_dataset(fake, "dataset")
    reader = _configured_reader(
        ["oss://bucket/root/dataset"],
        stores=stores,
        router=router,
    )

    with pytest.raises(StoragePreconditionFailedError):
        reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "plan" / "reader-metadata.json",
            report_path=tmp_path / "run" / "metadata-preparation.json",
        )

    assert not (tmp_path / "plan" / "reader-metadata.json").exists()
    failure = json.loads(
        (tmp_path / "run" / "metadata-preparation.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "failed"
    assert failure["error_type"] == "StoragePreconditionFailedError"
    stores.close()


def test_remote_reader_rejects_staged_snapshot_for_different_input_roots(
    tmp_path: Path,
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "a")
    snapshot_path = tmp_path / "plan" / "reader-metadata.json"
    _configured_reader(
        ["oss://bucket/root/a"],
        stores=stores,
        router=router,
    ).prepare_remote_metadata(
        snapshot_path=snapshot_path,
        report_path=tmp_path / "run" / "metadata-preparation.json",
    )

    with pytest.raises(DataInvariantError, match="input roots differ"):
        _configured_reader(
            ["oss://bucket/root"],
            stores=stores,
            router=router,
        ).prepare_remote_metadata(
            snapshot_path=snapshot_path,
            report_path=tmp_path / "run" / "metadata-preparation.json",
        )
    stores.close()


def test_remote_reader_prepares_metadata_without_capacity_policy(
    tmp_path: Path,
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset")
    report_path = tmp_path / "run" / "metadata-preparation.json"

    _configured_reader(
        ["oss://bucket/root/dataset"],
        stores=stores,
        router=router,
    ).prepare_remote_metadata(
        snapshot_path=tmp_path / "plan" / "reader-metadata.json",
        report_path=report_path,
    )

    assert fake.opened_ranges
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert "required_cache_bytes" not in report
    stores.close()


@pytest.mark.ray
def test_remote_runtime_reuses_finalized_memory_plan_without_source_metadata(
    tmp_path: Path,
) -> None:
    stores, _, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "dataset", episode_count=0)
    run_id = "remote-plan-recovery"
    run_root = tmp_path / "runs"
    environment = {
        "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
        "EC_RUN_DIR": str(run_root),
    }
    recipe = GovernSpec.from_dict(
        {
            "name": "remote-plan-recovery",
            "reader": {
                "type": "lerobot",
                "paths": ["oss://bucket/root/dataset"],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )

    first = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "governance",
        environment=environment,
    ).run(recipe, run_id=run_id)
    plan_root = run_root / "plans" / "runs" / run_id
    assert not (plan_root / "collection-seal.json").exists()
    metadata_snapshot = run_root / "runs" / run_id / "reader-metadata.json"
    assert RemoteLeRobotMetadataSnapshot.load(metadata_snapshot).input_roots == (
        "oss://bucket/root/dataset",
    )

    for relative in _metadata(0):
        fake.objects.pop(("bucket", f"root/dataset/{relative}"))
    fake.listed_prefixes.clear()
    resumed = Runtime(
        stores=stores,
        governance_scratch_root=tmp_path / "governance",
        environment=environment,
    ).run(recipe, run_id=run_id)

    assert len(first.output.datasets) == len(resumed.output.datasets) == 1
    assert (
        resumed.output.datasets[0].artifact_ref.identity
        == first.output.datasets[0].artifact_ref.identity
    )
    assert resumed.output.datasets[0].row_count == first.output.datasets[0].row_count == 0
    assert fake.listed_prefixes == []
    stores.close()


def test_remote_duplicate_source_keeps_first_across_snapshot_restore(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    stores, router, fake = _runtime_storage(tmp_path)
    payloads = _metadata(2)
    payloads["meta/episodes.jsonl"] += b'{"episode_index":0,"length":99,"tasks":["discard"]}\n'
    info = json.loads(payloads["meta/info.json"])
    info.update(total_episodes=3, total_frames=101)
    payloads["meta/info.json"] = json.dumps(info).encode()
    for name, payload in payloads.items():
        fake.put_bytes(
            bucket="bucket",
            key=f"root/duplicate/{name}",
            payload=payload,
            metadata={},
            forbid_overwrite=True,
            expected_etag=None,
        )
    uri = "oss://bucket/root/duplicate"
    reader = _configured_reader([uri], stores=stores, router=router)
    snapshot = tmp_path / "snapshot.json"
    reader.prepare_remote_metadata(snapshot_path=snapshot, report_path=tmp_path / "prepare.json")
    plan = reader.freeze_task_plan()
    assert plan.manifests[0].expected_episode_count == 2
    assert plan.input_data_summary.roots[0].known_duration_seconds == pytest.approx(2 / 30)
    refs = reader.enumerate_episode_refs(plan.manifests[0])
    assert [r.frame_count for r in refs] == [1, 1]
    assert "oss://bucket/root/duplicate/meta/episodes.jsonl" in caplog.text
    restored = _configured_reader([uri], stores=stores, router=router)
    restored.restore_prepared_remote_metadata(snapshot, report_path=tmp_path / "restore.json")
    assert restored.freeze_task_plan().source_identity == plan.source_identity
    assert restored.enumerate_episode_refs(plan.manifests[0]) == refs
    frozen = json.loads(snapshot.read_text())
    cache = Path(frozen["datasets"][0]["cache_root"])
    assert all((cache / name).read_bytes() == payload for name, payload in payloads.items())
    assert all("/meta/" in key for _, key, _ in fake.opened_objects)
