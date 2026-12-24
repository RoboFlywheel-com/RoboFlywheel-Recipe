from dataclasses import replace
from pathlib import Path

from tests.deployment_fixtures import deployment_document

from recipe.common.storage import (
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
)
from recipe.deployment import DeploymentProfile
from recipe.govern.operator_resources import OperatorResources


def test_reusable_vector_reference_names_the_actual_manifest_store(tmp_path):
    from types import SimpleNamespace

    from recipe.common.media.downsample import VideoDownsampleConfig
    from recipe.common.storage import PosixArtifactStore, StorageScope
    from recipe.govern.operator_resources import ReusableFaissResources

    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    workers = SimpleNamespace(
        artifact_store=lambda: store,
        source_stores=lambda: SimpleNamespace(
            profile=SimpleNamespace(
                manifests=SimpleNamespace(store="manifest_artifacts"),
            )
        ),
        video_downsample=VideoDownsampleConfig(),
    )
    vectors = ReusableFaissResources(workers)()
    assert vectors.store is store
    assert vectors.store_name == "manifest_artifacts"


def test_materialize_dataset_artifact_reads_configured_source(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    dataset = root / "source" / "dataset"
    artifact = dataset / "meta" / "schema.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b'{"schema": 1}')
    profile = DeploymentProfile.from_dict(
        deployment_document(root, source=(root / "source").as_uri())
    )
    assert profile.storage is not None
    profile = replace(
        profile,
        storage=bind_storage_profile_dataset_inputs(profile.storage, [dataset.as_uri()]),
    )

    resources = OperatorResources(
        profile.freeze(), root / "media-cache", create_default_storage_registry()
    )

    assert (
        resources.materialize_dataset_artifact(dataset.as_uri(), "meta/schema.json").read_bytes()
        == b'{"schema": 1}'
    )


def test_materialize_dataset_artifact_isolates_same_named_dataset_cache(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    datasets = [root / "source" / name / "agilex" for name in ("robomind2", "robomind")]
    for dataset, payload in zip(datasets, (b"old schema", b"new schema"), strict=True):
        artifact = dataset / "meta" / "schema.json"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(payload)

    paths = []
    for dataset in datasets:
        profile = DeploymentProfile.from_dict(
            deployment_document(root, source=(root / "source").as_uri())
        )
        assert profile.storage is not None
        profile = replace(
            profile,
            storage=bind_storage_profile_dataset_inputs(profile.storage, [dataset.as_uri()]),
        )
        resources = OperatorResources(
            profile.freeze(), root / "media-cache", create_default_storage_registry()
        )
        paths.append(resources.materialize_dataset_artifact(dataset.as_uri(), "meta/schema.json"))

    assert paths[0] != paths[1]
    assert paths[0].read_bytes() == b"old schema"
    assert paths[1].read_bytes() == b"new schema"
