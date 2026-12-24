from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.deployment import DeploymentProfile
from recipe.deployment.checkpoint import CheckpointConfig
from recipe.deployment.plan_store import PlanStoreConfig, PlanStoreScope
from recipe.govern.runtime import RuntimeContextCompiler
from recipe.govern.runtime.bootstrap import RuntimeBootstrapCompiler
from recipe.govern.runtime.driver_paths import ensure_driver_paths


def test_driver_paths_validate_and_snapshot_explicit_roots(tmp_path: Path) -> None:
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    plan = replace(
        base,
        driver_work_root=tmp_path / "driver",
        planning_scratch_root=tmp_path / "staging",
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "sealed", 1),
    )
    context = plan.bind("run-1", generate=False)

    ensure_driver_paths(context)

    assert plan.to_dict()["driver_work_root"] == str((tmp_path / "driver").resolve())
    assert plan.to_dict()["planning_scratch_root"] == str((tmp_path / "staging").resolve())
    assert (tmp_path / "driver").is_dir()
    assert (tmp_path / "sealed").is_dir()


def test_author_roots_derive_fixed_driver_paths_and_reject_old_schema(tmp_path: Path) -> None:
    from tests.deployment_fixtures import deployment_document

    profile = DeploymentProfile.from_dict(deployment_document(tmp_path))
    assert profile.runtime.driver_work_root == tmp_path.resolve()
    assert profile.runtime.planning_scratch_root == tmp_path.resolve() / "plans"
    with pytest.raises(ConfigurationError, match="old configurations"):
        DeploymentProfile.from_dict({"runtime": {"run_root": str(tmp_path)}})


def test_driver_paths_reject_shared_scope_before_run(tmp_path: Path) -> None:
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    plan = replace(
        base,
        plan_store=PlanStoreConfig(PlanStoreScope.CLUSTER_SHARED, tmp_path / "shared", 1),
    )
    with pytest.raises(ConfigurationError, match="must be node_local"):
        ensure_driver_paths(plan.bind("run-1", generate=False))

    assert not (tmp_path / "shared").exists()


def test_driver_paths_reject_cache_or_nested_plan_root(tmp_path: Path) -> None:
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    context = base.bind("run-1", generate=False)
    with pytest.raises(ConfigurationError, match="storage.cache.local_root"):
        ensure_driver_paths(context, cache_root=base.plan_store.path)

    nested = replace(
        base,
        plan_store=PlanStoreConfig(
            PlanStoreScope.NODE_LOCAL,
            base.effective_driver_work_root / "runs" / "run-1" / "scratch" / "sealed",
            1,
        ),
    )
    with pytest.raises(ConfigurationError, match="directories overlap"):
        ensure_driver_paths(nested.bind("run-1", generate=False))


def test_driver_paths_allow_derived_directories_below_sealed_root(tmp_path: Path) -> None:
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    root = tmp_path / "local"
    plan = replace(
        base,
        driver_work_root=root,
        planning_scratch_root=root,
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, root, 1),
    )

    ensure_driver_paths(plan.bind("run-1", generate=False))


def test_driver_paths_reject_remote_mount_after_symlink_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.runtime import driver_paths

    actual = tmp_path / "remote"
    actual.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    plan = replace(base, driver_work_root=alias)
    monkeypatch.setattr(
        driver_paths,
        "_mounted_filesystem",
        lambda path: "nfs4" if path == actual.resolve() else "apfs",
    )
    with pytest.raises(ConfigurationError, match="persistent local filesystem"):
        ensure_driver_paths(plan.bind("run-1", generate=False))


def test_bootstrap_rejects_remote_checkpoint_before_execution_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.runtime import driver_paths

    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    checkpoint_root = tmp_path / "remote-checkpoint"
    plan = replace(base, checkpoint=CheckpointConfig(path=checkpoint_root))
    monkeypatch.setattr(
        driver_paths,
        "_mounted_filesystem",
        lambda path: "nfs4" if path == checkpoint_root.resolve() else "apfs",
    )

    with pytest.raises(ConfigurationError, match="checkpoint.path.*persistent local filesystem"):
        RuntimeBootstrapCompiler(runtime_plan=plan).compile("run-1", generate=False)
    assert not (tmp_path / "run" / "runs" / "run-1").exists()


def test_driver_paths_report_unwritable_root_as_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.runtime import driver_paths

    root = tmp_path / "unwritable"
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    plan = replace(base, driver_work_root=root)
    monkeypatch.setattr(driver_paths, "_mounted_filesystem", lambda _: "apfs")
    original_mkdir = Path.mkdir

    def deny_mkdir(path: Path, *args: object, **kwargs: object) -> None:
        if path == root:
            raise PermissionError("denied")
        original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny_mkdir)
    with pytest.raises(ConfigurationError, match="driver_work_root is not writable"):
        ensure_driver_paths(plan.bind("run-1", generate=False))


def test_bootstrap_rejects_remote_plan_store_before_execution_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.runtime import driver_paths

    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "run")}).compile()
    plan_root = tmp_path / "remote-plan"
    plan = replace(
        base,
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, plan_root, 1),
        planning_scratch_root=tmp_path / "staging",
    )
    monkeypatch.setattr(
        driver_paths,
        "_mounted_filesystem",
        lambda path: "nfs4" if path == plan_root.resolve() else "apfs",
    )
    with pytest.raises(ConfigurationError, match="plan_store.path"):
        RuntimeBootstrapCompiler(runtime_plan=plan).compile("run-1", generate=False)
    assert not (tmp_path / "run" / "runs" / "run-1").exists()
