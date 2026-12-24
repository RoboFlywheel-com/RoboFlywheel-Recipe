from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from tests.collection_fixtures import load_test_collection
from tests.storage_fakes import FakeOssTransport

from recipe.common.storage import (
    ArtifactIdentity,
    ObjectArtifactStore,
    OssArtifactStore,
    OutputRouter,
    PolicyObjectArtifactStore,
    StorageBackend,
    StoragePolicy,
    StorageProfile,
    StorageProviderRegistration,
    StorageProviderRegistry,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.common.storage._io import compute_file_identity
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.stages import LeRobotV21Format
from recipe.govern.stages.readers.lerobot_remote import RemoteLeRobotMetadataPreparer

pytestmark = pytest.mark.usefixtures("example_stage_registry")

_SAMPLES = load_test_collection()


def _sample_roots() -> tuple[Path, ...]:
    return tuple(_SAMPLES / name for name in ("lerobot_pusht", "lerobot_sample_dataset"))


def _upload_sample_metadata(store: ObjectArtifactStore) -> None:
    for dataset_root in _sample_roots():
        for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS:
            source = dataset_root / relative
            target = store.resolve(
                f"{dataset_root.name}/{relative.as_posix()}",
                role=StorageRole.ARTIFACT,
            )
            store.commit_file(
                source,
                target,
                compute_file_identity(source),
                kind="dataset_metadata",
            )


def _profile(root_uri: str, cache_root: Path, *, provider: str) -> StorageProfile:
    return StorageProfile.from_dict(
        {
            "stores": {
                "datasets": {
                    "provider": provider,
                    "root_uri": root_uri,
                    "scope": StorageScope.SERVICE_SHARED.value,
                    "options": {},
                }
            },
            "datasets": [
                {
                    "source_root_uri": root_uri,
                    "publish_root_uri": root_uri,
                }
            ],
            "cache": {
                "scope": "node_local",
                "local_root": str(cache_root),
            },
            "catalog": {
                "local_root": str(cache_root.parent / "catalog"),
                "max_bytes": 64 * 1024 * 1024,
            },
        }
    )


def _semantic_digest(snapshot: object) -> str:
    datasets = snapshot.datasets  # type: ignore[attr-defined]
    semantic: list[dict[str, object]] = []
    for dataset in datasets:
        root = dataset.cache_root
        semantic.append(
            {
                "dataset": Path(urlsplit(dataset.dataset_uri).path).name,
                "metadata": {
                    relative.as_posix(): hashlib.sha256((root / relative).read_bytes()).hexdigest()
                    for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
                },
            }
        )
    return hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@pytest.mark.parametrize(
    ("provider", "root_uri", "store_factory"),
    (
        (
            "aliyun_oss",
            "oss://provider-gate/repositories",
            lambda transport: OssArtifactStore(
                "oss://provider-gate/repositories",
                transport=transport,
                write_prefixes=None,
            ),
        ),
        (
            "second_object",
            "blobx://provider-gate/repositories",
            lambda transport: PolicyObjectArtifactStore(
                "blobx://provider-gate/repositories",
                transport=transport,
                scheme="blobx",
                policy=StoragePolicy(
                    prohibited_write_prefixes=(),
                    allow_exact_key_delete=False,
                ),
            ),
        ),
    ),
)
def test_two_repository_remote_metadata_and_exact_key_replay_are_provider_neutral(
    tmp_path: Path,
    provider: str,
    root_uri: str,
    store_factory: object,
    request: pytest.FixtureRequest,
) -> None:
    transport = FakeOssTransport()
    store = store_factory(transport)  # type: ignore[operator]
    _upload_sample_metadata(store)
    cache_root = tmp_path / provider / "cache"
    cache_root.mkdir(parents=True)
    profile = _profile(root_uri, cache_root, provider=provider)
    stores = StoreSet({"datasets": store}, profile=profile)
    preparer = RemoteLeRobotMetadataPreparer(
        stores,
        OutputRouter(stores),
        max_workers=2,
    )
    output_root = tmp_path / provider / "evidence"
    output_root.mkdir(parents=True)
    snapshot = preparer.prepare(
        (root_uri,),
        snapshot_path=output_root / "remote-metadata.json",
        report_path=output_root / "remote-metadata-report.json",
    )

    assert len(snapshot.datasets) == 2
    digest = _semantic_digest(snapshot)
    source_semantic = []
    for dataset_root in _sample_roots():
        source_semantic.append(
            {
                "dataset": dataset_root.name,
                "metadata": {
                    relative.as_posix(): hashlib.sha256(
                        (dataset_root / relative).read_bytes()
                    ).hexdigest()
                    for relative in LeRobotV21Format.REQUIRED_DISCOVERY_PATHS
                },
            }
        )
    expected_digest = hashlib.sha256(
        json.dumps(source_semantic, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == expected_digest
    request.node.user_properties.append(("semantic_digest", digest))
    (output_root / "semantic-digest.txt").write_text(digest + "\n", encoding="utf-8")

    publication_payload = json.dumps(
        {
            "datasets": sorted(
                Path(urlsplit(item.dataset_uri).path).name for item in snapshot.datasets
            ),
            "semantic_digest": digest,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    local = output_root / "provider-neutral-record.json"
    local.write_bytes(publication_payload)
    identity = ArtifactIdentity(
        size_bytes=len(publication_payload),
        sha256=hashlib.sha256(publication_payload).hexdigest(),
    )
    refs = []
    for key in (
        "meta/roboflywheel/governance/run.json",
        "meta/roboflywheel/annotations/run.json",
        "roboflywheel/catalogs/run.json",
        "roboflywheel/checkpoint-snapshots/run.json",
    ):
        target = store.resolve(key, role=StorageRole.ARTIFACT)
        first = store.commit_file(local, target, identity, kind="provider_neutral_evidence")
        replay = store.commit_file(local, target, identity, kind="provider_neutral_evidence")
        assert first.identity == replay.identity == identity
        assert store.verify(replay).valid
        refs.append(replay)
    assert len({ref.sha256 for ref in refs}) == 1


@pytest.mark.ray
@pytest.mark.parametrize(
    ("provider", "scheme"),
    (("aliyun_oss", "oss"), ("second_object", "blobx")),
)
def test_two_repository_recipe_publication_and_checkpoint_recovery(
    tmp_path: Path,
    provider: str,
    scheme: str,
) -> None:
    pytest.importorskip("ray")
    root_uri = f"{scheme}://provider-gate/repositories"
    transport = FakeOssTransport()
    if scheme == "oss":
        store = OssArtifactStore(root_uri, transport=transport, write_prefixes=None)
    else:
        store = PolicyObjectArtifactStore(
            root_uri,
            transport=transport,
            scheme=scheme,
            policy=StoragePolicy(prohibited_write_prefixes=()),
        )
    _upload_sample_metadata(store)
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    profile = _profile(root_uri, cache_root, provider=provider)
    registry = StorageProviderRegistry()
    registry.register(
        StorageProviderRegistration(
            name=provider,
            uri_schemes=frozenset({scheme}),
            backend=StorageBackend.OBJECT,
            contract_id=f"test.{provider}.v1",
            implementation_version="1",
            build=lambda profile, credentials, budget: store,
        )
    )
    registry.freeze()
    stores = StoreSet({"datasets": store}, profile=profile, registry=registry)
    recipe = GovernSpec.from_dict(
        {
            "name": "provider-neutral",
            "reader": {
                "type": "lerobot",
                "paths": [root_uri],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 100,
                "max_frames_per_task": None,
            },
            "pipeline": [
                {
                    "example_derivation": {
                        "label_en": "whole episode",
                        "track_name": "subtask",
                        "fps": 30,
                    },
                    "outputs": {"tags": ["derived"]},
                }
            ],
            "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
        }
    )
    environment = {
        "EC_RUN_DIR": str(tmp_path / "workspace"),
        "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
    }
    run_id = f"{provider}-real-run"

    def runtime() -> Runtime:
        return Runtime(
            stores=stores,
            governance_scratch_root=tmp_path / "governance-scratch",
            environment=environment,
        )

    first = runtime().run(recipe, run_id=run_id)
    assert first.output.total_episodes == 208
    assert len(first.output.datasets) == 2
    assert any("/governance/" in key for _, key in transport.objects)
    assert any("/annotations/" in key for _, key in transport.objects)
    assert any("/catalogs/" in key for _, key in transport.objects)
    assert (tmp_path / "checkpoints" / run_id / "checkpoint.mdb").is_file()
    qualification = json.loads(
        (
            tmp_path / "workspace" / "runs" / run_id / "evidence" / "storage-qualification.json"
        ).read_text(encoding="utf-8")
    )
    assert qualification["run_id"] == run_id
    assert qualification["stores"][0]["exact_key_verified"] is True

    published_keys = set(transport.objects)
    replay = runtime().run(recipe, run_id=run_id)
    assert replay.output == first.output
    assert replay.execution.outputs == ()
    assert set(transport.objects) == published_keys
    (tmp_path / "published-objects.json").write_text(
        json.dumps(
            [
                {
                    "bucket": bucket,
                    "key": key,
                    "sha256": hashlib.sha256(value.payload).hexdigest(),
                    "size_bytes": len(value.payload),
                }
                for (bucket, key), value in sorted(transport.objects.items())
            ],
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
