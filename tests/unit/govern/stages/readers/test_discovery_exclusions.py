from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from tests.deployment_fixtures import deployment_document
from tests.unit.govern.stages.readers.test_lerobot_reader import write_dataset
from tests.unit.govern.stages.readers.test_lerobot_remote import (
    _configured_reader,
    _publish_dataset,
    _runtime_storage,
)

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import OutputRouter
from recipe.deployment import DeploymentProfile
from recipe.deployment.resume import record_compatible_deployment_resume
from recipe.govern.stages.readers.lerobot_remote import RemoteLeRobotMetadataSnapshot
from recipe.govern.stages.readers.lerobot_v21 import _discover_dataset_roots


def test_discovery_exclusions_round_trip_and_default_compatibility(tmp_path: Path) -> None:
    raw = deployment_document(tmp_path)
    default = DeploymentProfile.from_dict(raw)
    assert "discovery_exclude_paths" not in default.to_dict()["storage"]
    assert "discovery_exclude_paths" not in default.to_effective_dict()["storage"]
    raw["storage"]["discovery_exclude_paths"] = [
        "oss://bucket/root/z",
        "oss://bucket/root/a",
        "oss://bucket/root/z",
    ]
    profile = DeploymentProfile.from_dict(raw)
    assert profile.storage.discovery_exclude_paths == ("oss://bucket/root/a", "oss://bucket/root/z")
    assert DeploymentProfile.from_dict(profile.to_dict()) == profile
    assert profile.freeze().thaw() == profile


@pytest.mark.parametrize(
    "value",
    [
        None,
        "oss://bucket/root",
        [1],
        ["relative/path"],
        ["file:relative"],
        ["oss://bucket/root/"],
        ["oss://bucket/root?secret=x"],
        ["oss://user@bucket/root"],
        ["oss://bucket/a/../root"],
    ],
)
def test_invalid_discovery_exclusions_fail_at_load(tmp_path: Path, value: object) -> None:
    raw = deployment_document(tmp_path)
    raw["storage"]["discovery_exclude_paths"] = value
    with pytest.raises(ConfigurationError):
        DeploymentProfile.from_dict(raw)


def test_changed_discovery_exclusions_cannot_resume(tmp_path: Path) -> None:
    original = DeploymentProfile.from_dict(deployment_document(tmp_path)).to_dict()
    target = tmp_path / "deployment.yaml"
    target.write_text(yaml.safe_dump(original))
    changed = DeploymentProfile.from_dict(original)
    changed = replace(
        changed,
        storage=replace(changed.storage, discovery_exclude_paths=("oss://bucket/root/_staging",)),
    )
    with pytest.raises(ConfigurationError, match="storage.discovery_exclude_paths"):
        record_compatible_deployment_resume(target, changed.to_dict())
    assert yaml.safe_load(target.read_text()) == original
    assert not (tmp_path / "deployment-current.yaml").exists()


def test_local_exclusion_prunes_before_metadata_or_listing_and_follows_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excluded = tmp_path / "_staging"
    keep = tmp_path / "_staging-next" / "dataset"
    write_dataset(excluded / "child")
    write_dataset(keep)
    (tmp_path / "alias").symlink_to(excluded, target_is_directory=True)
    stores, _, _ = _runtime_storage(tmp_path / "runtime")
    stores = replace(
        stores, profile=replace(stores.profile, discovery_exclude_paths=(excluded.as_uri(),))
    )
    original = Path.iterdir

    def guarded_iterdir(path):
        assert not path.is_relative_to(excluded)
        return original(path)

    from recipe.govern.stages.lerobot_format import LeRobotV21Format

    is_root = LeRobotV21Format.is_dataset_root

    def guarded_is_root(path):
        assert not path.is_relative_to(excluded)
        return is_root(path)

    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    monkeypatch.setattr(LeRobotV21Format, "is_dataset_root", guarded_is_root)
    found, skipped = _discover_dataset_roots(tmp_path, exclude=stores.is_discovery_excluded)
    assert found == {keep}
    assert skipped == ()
    assert _discover_dataset_roots(excluded, exclude=stores.is_discovery_excluded) == (set(), ())


@pytest.mark.parametrize("explicit_root", [False, True])
def test_remote_exclusion_issues_no_requests_under_subtree_and_freezes_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_root: bool
) -> None:
    stores, _, fake = _runtime_storage(tmp_path)
    excluded = "oss://bucket/root/_staging"
    stores = replace(stores, profile=replace(stores.profile, discovery_exclude_paths=(excluded,)))
    _publish_dataset(fake, "_staging/child")
    _publish_dataset(fake, "_staging-next/keep")
    head, listing = fake.head_object, fake.list_common_prefixes

    def guarded_head(**kwargs):
        assert not kwargs["key"].startswith("root/_staging/")
        return head(**kwargs)

    def guarded_listing(**kwargs):
        assert not kwargs["key_prefix"].startswith("root/_staging/")
        return listing(**kwargs)

    monkeypatch.setattr(fake, "head_object", guarded_head)
    monkeypatch.setattr(fake, "list_common_prefixes", guarded_listing)
    inputs = (
        [excluded, "oss://bucket/root/_staging-next"] if explicit_root else ["oss://bucket/root"]
    )
    reader = _configured_reader(inputs, stores=stores, router=OutputRouter(stores))
    snapshot_path = tmp_path / "snapshot.json"
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=snapshot_path, report_path=tmp_path / "report.json"
    )
    assert [item.dataset_uri for item in snapshot.datasets] == [
        "oss://bucket/root/_staging-next/keep"
    ]
    assert all(not key.startswith("root/_staging/") for _, key, _ in fake.opened_objects)
    assert (
        RemoteLeRobotMetadataSnapshot.load(snapshot_path).source_identity
        == snapshot.source_identity
    )
    source_identity = reader.freeze_task_plan().source_identity
    reader.restore_remote_metadata(snapshot_path, expected_source_identity=source_identity)
    changed = replace(stores, profile=replace(stores.profile, discovery_exclude_paths=()))
    other = _configured_reader(inputs, stores=changed, router=OutputRouter(changed))
    with pytest.raises(DataInvariantError, match="source binding"):
        other.prepare_remote_metadata(
            snapshot_path=snapshot_path, report_path=tmp_path / "changed.json"
        )


def test_remote_excluding_only_root_makes_no_storage_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores, _, fake = _runtime_storage(tmp_path)
    stores = replace(
        stores, profile=replace(stores.profile, discovery_exclude_paths=("oss://bucket/root",))
    )
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=OutputRouter(stores))

    def reject_head(**kwargs):
        raise AssertionError("excluded root must not probe metadata")

    monkeypatch.setattr(fake, "head_object", reject_head)
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json", report_path=tmp_path / "report.json"
    )
    assert snapshot.datasets == ()
    assert fake.listed_prefixes == []
    assert fake.opened_objects == []
    with pytest.raises(DataInvariantError, match="no LeRobot"):
        reader.discover_datasets()


def test_remote_payload_marker_does_not_list_an_excluded_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores, _, fake = _runtime_storage(tmp_path)
    stores = replace(
        stores, profile=replace(stores.profile, discovery_exclude_paths=("oss://bucket/root/data",))
    )
    _publish_dataset(fake, "data/chunk-000/hidden")
    _publish_dataset(fake, "keep")
    listing = fake.list_common_prefixes

    def guarded_listing(**kwargs):
        assert not kwargs["key_prefix"].startswith("root/data/")
        return listing(**kwargs)

    monkeypatch.setattr(fake, "list_common_prefixes", guarded_listing)
    reader = _configured_reader(["oss://bucket/root"], stores=stores, router=OutputRouter(stores))
    snapshot = reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "snapshot.json", report_path=tmp_path / "report.json"
    )
    assert [item.dataset_uri for item in snapshot.datasets] == ["oss://bucket/root/keep"]
