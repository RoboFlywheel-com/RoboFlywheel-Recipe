"""Training reads input Sources without requiring a writable input Store."""

from pathlib import Path

import pytest
from tests.deployment_fixtures import deployment_document

from recipe.common.storage import (
    StorageConfigurationError,
    StorageFactory,
    create_default_storage_registry,
)
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.deployment.configuration import DeploymentProfile
from recipe.mix.consume import source_file


def test_source_read_without_version_audit_with_separate_output_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    path = inputs / "payload"
    path.write_bytes(b"frozen input")
    profile = DeploymentProfile.from_dict(
        deployment_document(tmp_path / "workspace", source=inputs.as_uri())
    )
    stores = StorageFactory(create_default_storage_registry()).build(profile.storage)
    try:
        with pytest.raises(StorageConfigurationError):
            stores.select_for_uri(path.as_uri())
        artifacts = TrainingArtifacts(stores, "training", tmp_path / "scratch")

        def forbid_stat(*args, **kwargs):
            raise AssertionError("source read must not audit the file version")

        source = stores.source_set.select_for_uri(path.as_uri())[1]
        monkeypatch.setattr(type(source), "stat", forbid_stat)
        reference = {"uri": path.as_uri()}
        with source_file(reference, artifacts) as local:
            assert local.read_bytes() == b"frozen input"
        published = artifacts.commit_json("roboflywheel/test.json", {"ok": True})
        assert artifacts.read_json(published) == {"ok": True}
        path.write_bytes(b"changed input version")
        with source_file(reference, artifacts) as local:
            assert local.read_bytes() == b"changed input version"
    finally:
        stores.close()
