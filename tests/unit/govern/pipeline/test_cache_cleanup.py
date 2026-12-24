from __future__ import annotations

import json
from pathlib import Path

import pytest

from recipe.common.storage import (
    OutputRouter,
    PosixArtifactStore,
    ResourceLifecycle,
    StorageConfigurationError,
    StorageProfile,
    StorageScope,
    StoreSet,
)
from recipe.common.storage.cache.deletion import delete_residual_root, prune_empty_mirror_parents
from recipe.govern.pipeline.cache_cleanup import cleanup_after_writer


class LocalCoordinator:
    def cleanup_roots(
        self, roots: tuple[Path, ...], *, cache_root: Path | None = None
    ) -> tuple[Path, ...]:
        for root in roots:
            delete_residual_root(root, concurrency=2)
        if cache_root is not None:
            for root in roots:
                if root.is_relative_to(cache_root):
                    prune_empty_mirror_parents(root, cache_root)
        return roots


@pytest.fixture
def legacy_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    def cleanup(roots, **kwargs):
        return LocalCoordinator().cleanup_roots(roots, cache_root=kwargs.get("cache_root"))

    monkeypatch.setattr(
        "recipe.executor.ray_data.cache_topology.delete_dataset_mirrors_with_ray", cleanup
    )


def _plan(tmp_path: Path, mode: str):
    source = tmp_path / "source" / "dataset"
    source.mkdir(parents=True)
    mirror = tmp_path / "mirrors"
    cache_root = tmp_path / "cache"
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "dataset": {
                    "provider": "posix",
                    "root_uri": (tmp_path / "source").as_uri(),
                    "scope": "node_local",
                }
            },
            "datasets": [
                {
                    "source_root_uri": (tmp_path / "source").as_uri(),
                    "mirror_root_uri": mirror.as_uri(),
                }
            ],
            "cache": {"local_root": str(cache_root), "scope": "node_local", "mode": mode},
        }
    )
    stores = StoreSet(
        {"dataset": PosixArtifactStore(tmp_path / "source", scope=StorageScope.NODE_LOCAL)},
        profile=profile,
    )
    plan = OutputRouter(stores).compile_for_datasets((source.as_uri(),))
    assert plan.datasets[0].cache is not None
    return plan, profile.cache, plan.datasets[0].cache.root, cache_root


def test_run_scoped_deletes_only_managed_mirror_after_writer(
    tmp_path: Path, legacy_cleanup: None
) -> None:
    plan, profile, dataset, cache_root = _plan(tmp_path, "run_scoped")
    assert profile is not None
    dataset.mkdir(parents=True)
    (dataset / "episode.parquet").write_bytes(b"episode")
    cache_root.mkdir()
    (cache_root / "identity").write_text("keep", encoding="utf-8")
    assert plan.datasets[0].cache is not None
    assert plan.datasets[0].cache.binding.lifecycle is ResourceLifecycle.RUN_SCOPED

    result = cleanup_after_writer(plan, profile, node_ids=("local",), run_id="run-1")

    assert result.status == "complete"
    assert result.deleted == (dataset,)
    assert not dataset.exists()
    assert (cache_root / "identity").read_text(encoding="utf-8") == "keep"
    assert (
        cleanup_after_writer(plan, profile, node_ids=("local",), run_id="run-1").status
        == "complete"
    )


def test_reusable_retains_managed_mirror(tmp_path: Path) -> None:
    plan, profile, dataset, _ = _plan(tmp_path, "reusable")
    dataset.mkdir(parents=True)
    (dataset / "episode.parquet").write_bytes(b"episode")
    assert plan.datasets[0].cache is not None
    assert plan.datasets[0].cache.binding.lifecycle is ResourceLifecycle.REUSABLE

    result = cleanup_after_writer(plan, profile, node_ids=(), run_id="run-1")

    assert result.status == "not_applicable"
    assert (dataset / "episode.parquet").exists()


def test_symlink_in_mirror_leaves_cleanup_pending(tmp_path: Path, legacy_cleanup: None) -> None:
    plan, profile, dataset, _ = _plan(tmp_path, "run_scoped")
    dataset.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.write_text("keep", encoding="utf-8")
    (dataset / "external").symlink_to(outside)

    result = cleanup_after_writer(plan, profile, node_ids=("local",), run_id="run-1")

    assert result.pending
    assert dataset.exists()
    assert outside.read_text(encoding="utf-8") == "keep"


def test_run_scoped_without_ray_nodes_keeps_mirror_pending(tmp_path: Path) -> None:
    plan, profile, dataset, _ = _plan(tmp_path, "run_scoped")
    assert profile is not None
    dataset.mkdir(parents=True)
    (dataset / "episode.parquet").write_bytes(b"episode")

    result = cleanup_after_writer(plan, profile, node_ids=(), run_id="run-1")

    assert result.pending
    assert result.reason is not None and "Ray cache deletion nodes" in result.reason
    assert (dataset / "episode.parquet").exists()


def test_local_source_cannot_be_configured_as_a_managed_mirror(tmp_path: Path) -> None:
    source = tmp_path / "source"
    with pytest.raises(StorageConfigurationError, match="must not overlap"):
        StorageProfile.from_dict(
            {
                "stores": {
                    "dataset": {
                        "provider": "posix",
                        "root_uri": source.as_uri(),
                        "scope": "node_local",
                    }
                },
                "datasets": [
                    {
                        "source_root_uri": source.as_uri(),
                        "mirror_root_uri": source.as_uri(),
                    }
                ],
                "cache": {
                    "local_root": str((tmp_path / "cache").resolve()),
                    "scope": "node_local",
                },
            }
        )


def test_task_deletion_coordinator_never_runs_residual_cleanup(tmp_path: Path) -> None:
    plan, profile, dataset, _ = _plan(tmp_path, "run_scoped")
    dataset.mkdir(parents=True)
    metadata = dataset / "info.json"
    metadata.write_text("retain for manual cleanup")
    result = cleanup_after_writer(
        plan, profile, node_ids=(), run_id="run-1", coordinator=LocalCoordinator()
    )
    assert result.pending and metadata.exists()
    assert "manual cleanup" in result.reason


@pytest.fixture
def finalized_runtime(tmp_path: Path):
    pytest.importorskip("ray")
    from types import SimpleNamespace

    from recipe.common.storage.config import CacheMode
    from recipe.govern.pipeline.runtime import Runtime

    directory = tmp_path / "run"
    directory.mkdir()
    frozen = directory / "runtime-plan.json"
    frozen.write_text(
        json.dumps(
            {
                "resolved_output_plan": {
                    "datasets": [
                        {
                            "dataset_uri": "oss://bucket/dataset",
                            "cache": {"root": str(tmp_path / "mirror")},
                        }
                    ]
                }
            }
        )
    )
    runtime = object.__new__(Runtime)
    runtime.stores = SimpleNamespace(
        profile=SimpleNamespace(cache=SimpleNamespace(mode=CacheMode.RUN_SCOPED))
    )
    runtime._require_context = lambda: SimpleNamespace(
        layout=SimpleNamespace(directory=directory, effective_plan_file=frozen)
    )
    return runtime, directory


@pytest.mark.parametrize("historical_status", ("pending", "not_applicable", None))
def test_finalized_legacy_receipt_only_adds_manual_frozen_root_report(
    finalized_runtime,
    historical_status,
) -> None:
    runtime, directory = finalized_runtime
    if historical_status is not None:
        (directory / "cache-cleanup.json").write_text(
            json.dumps(
                {
                    "status": historical_status,
                    "deleted": [],
                    "reason": "historic",
                }
            )
        )
    result = runtime._recover_finalized_cache_cleanup("run-1")
    assert result.pending
    report = json.loads((directory / "cache-runtime-deletion.json").read_text())
    assert report["schema_version"] == "2"
    assert report["actors"] == [] and report["finalized_reuse"]
    assert report["residual_ranges"][0]["root"] == str(directory.parent / "mirror")
    assert report["residual_ranges"][0]["stop_confirmed"] is False


def test_finalized_pending_preserves_existing_v2_report(finalized_runtime) -> None:
    runtime, directory = finalized_runtime
    (directory / "cache-cleanup.json").write_text(
        json.dumps(
            {
                "status": "pending",
                "deleted": [],
                "reason": "historic",
            }
        )
    )
    report = directory / "cache-runtime-deletion.json"
    payload = json.dumps({"schema_version": "2", "residual_ranges": [], "detail": "keep"})
    report.write_text(payload)
    assert runtime._recover_finalized_cache_cleanup("run-1").pending
    assert report.read_text() == payload


def test_finalized_report_write_failure_is_visible(finalized_runtime) -> None:
    runtime, directory = finalized_runtime
    (directory / "cache-runtime-deletion.json").mkdir()
    result = runtime._recover_finalized_cache_cleanup("run-1")
    assert result.pending and "report unavailable" in result.reason
    assert not (directory / "cache-cleanup.json").exists()
