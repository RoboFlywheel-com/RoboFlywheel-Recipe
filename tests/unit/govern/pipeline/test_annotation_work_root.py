from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.runtime import RuntimeContextCompiler, driver_paths


def test_annotation_scratch_uses_driver_root_instead_of_shared_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = tmp_path / "shared"
    local = tmp_path / "driver"
    plan = replace(
        RuntimeContextCompiler({"EC_RUN_DIR": str(shared)}).compile(),
        driver_work_root=local,
    )
    monkeypatch.setattr(
        driver_paths,
        "_mounted_filesystem",
        lambda path: "nfs4" if path == shared or shared in path.parents else "apfs",
    )
    runtime = Runtime(runtime_plan=plan, governance_scratch_root=shared / "publish")
    runtime._publish_annotations((), (), run_id="local-annotations")

    expected = local / "runs/local-annotations/scratch/annotations"
    assert runtime._annotation_work_root("local-annotations") == expected
    assert expected.is_dir()
    assert not shared.exists()
    assert not tuple(expected.iterdir())


@pytest.mark.parametrize("symlink", [False, True])
def test_annotation_scratch_rejects_network_mount_before_creating_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, symlink: bool
) -> None:
    remote = tmp_path / "remote"
    remote.mkdir()
    scratch = remote
    if symlink:
        scratch = tmp_path / "alias"
        scratch.symlink_to(remote, target_is_directory=True)
    monkeypatch.setattr(
        driver_paths,
        "_mounted_filesystem",
        lambda path: "nfs4" if path == remote or remote in path.parents else "apfs",
    )
    runtime = Runtime(annotation_scratch_root=scratch)
    with pytest.raises(ConfigurationError, match="annotation_scratch_root.*local filesystem"):
        runtime._publish_annotations((), (), run_id="remote-annotations")
    assert not tuple(remote.iterdir())


def test_annotation_repair_uses_checked_driver_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.driver import GovernExecutionDriver
    from recipe.govern.stages.writers import GovernanceCollectionWriteResult

    observed: list[Path] = []

    def factory(*args, scratch_root, **kwargs):
        observed.append(Path(scratch_root))
        return object()

    monkeypatch.setattr("recipe.govern.driver.AnnotationPublisher", factory)
    monkeypatch.setattr("recipe.govern.driver.AnnotationDatasetVerifier", factory)
    adapter = SimpleNamespace(bootstrap=SimpleNamespace(output_routers={"a": object()}))
    driver = GovernExecutionDriver(adapter)
    root = tmp_path / "driver/runs/repair/scratch/annotations"
    assert (
        driver._repair_annotations(
            "a", object(), GovernanceCollectionWriteResult(()), [], (), "repair", scratch_root=root
        )
        == []
    )
    assert len(observed) == 2
    assert all(path.parent == root and not path.exists() for path in observed)

    monkeypatch.setattr(driver_paths, "_mounted_filesystem", lambda path: "nfs4")
    with pytest.raises(ConfigurationError, match="annotation_scratch_root.*local filesystem"):
        driver._repair_annotations(
            "a", object(), GovernanceCollectionWriteResult(()), [], (), "repair", scratch_root=root
        )
