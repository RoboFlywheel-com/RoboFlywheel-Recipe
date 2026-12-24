from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, NoReturn, cast

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.core import ConfigurationError
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient, ClusterState
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import VideoEmbeddingOperator
from recipe.govern.stages.writers import GovernanceSidecarWriter


@pytest.fixture(autouse=True)
def _isolated_run_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _governance_recipe(dataset_root: Path | None = None) -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "faiss",
            "reader": {
                "type": "lerobot",
                "paths": [str(dataset_root) if dataset_root is not None else "unused"],
            },
            "pipeline": [],
            "writer": {"type": "governance_sidecar"},
        }
    )


def _direct_faiss_recipe(dataset_root: Path | None = None) -> GovernSpec:
    document = _governance_recipe(dataset_root).to_dict()
    document["pipeline"] = [
        {
            "video_embedding": {
                "streams": ["observation.images.camera"],
                "output_mode": "faiss",
                "model_id": "test-embedding",
                "base_url": "https://example.invalid/v1",
            }
        }
    ]
    return GovernSpec.from_dict(document)


class _RecordingFaissCoordinator:
    def __init__(
        self,
        events: list[str],
        cluster: ClusterClient,
        *,
        fail_stage: bool = False,
        fail_shutdown: bool = False,
    ) -> None:
        self.events = events
        self.cluster = cluster
        self.fail_stage = fail_stage
        self.fail_shutdown = fail_shutdown
        self.publications: tuple[object, ...] = ()

    def prepare(self, plans: object) -> None:
        assert self.cluster.state is ClusterState.CONNECTED
        tuple(plans)  # type: ignore[arg-type]
        self.events.append("prepare")

    def prepare_task_source(self, source: object) -> None:
        assert self.cluster.state is ClusterState.CONNECTED
        self.events.append("prepare")

    def stage(self) -> tuple[str, ...]:
        assert self.cluster.state is ClusterState.CONNECTED
        self.events.append("stage")
        if self.fail_stage:
            raise RuntimeError("faiss stage failed")
        return ("staged",)

    def commit(self, staged: object) -> None:
        assert tuple(staged) == ("staged",)  # type: ignore[arg-type]
        self.events.append("commit")

    def shutdown(self) -> None:
        self.events.append("shutdown")
        if self.fail_shutdown:
            raise OSError("faiss shutdown failed")


def _patch_cluster_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> None:
    def start(cluster: ClusterClient) -> str:
        events.append("cluster-start")
        cluster.state = ClusterState.CONNECTED
        return "local"

    def close(cluster: ClusterClient) -> None:
        events.append("cluster-close")
        cluster.state = ClusterState.CLOSED

    monkeypatch.setattr(ClusterClient, "start", start)
    monkeypatch.setattr(ClusterClient, "close", close)
    monkeypatch.setattr(RayDataExecutor, "cache_node_ids", lambda self: ())


def test_builtin_registry_injects_same_faiss_coordinator_into_operator_and_writer() -> None:
    coordinator = object()
    components = _direct_faiss_recipe().bind(
        create_builtin_registry(faiss_index_coordinator=cast(Any, coordinator))
    )

    operator = components.operators[0]
    writer = components.writer
    assert isinstance(operator, VideoEmbeddingOperator)
    assert isinstance(writer, GovernanceSidecarWriter)
    assert operator._faiss_index_coordinator is coordinator
    assert writer._faiss_index_coordinator is coordinator


def test_runtime_rejects_checkpoint_with_direct_faiss_before_cluster_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    cluster = ClusterClient()
    coordinator = _RecordingFaissCoordinator(events, cluster)
    _patch_cluster_lifecycle(monkeypatch, events)

    def fail_if_enumerated(*args: object, **kwargs: object) -> None:
        raise AssertionError("checkpoint conflict must fail before dataset enumeration")

    monkeypatch.setattr(Runtime, "_prepare_task_plan", fail_if_enumerated)
    registry = create_builtin_registry(faiss_index_coordinator=cast(Any, coordinator))
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()

    with pytest.raises(ConfigurationError, match="direct Faiss.*checkpoint"):
        Runtime(
            registry=registry,
            cluster_client=cluster,
            stores=StoreSet(
                {
                    "datasets": PosixArtifactStore(
                        dataset_root,
                        scope=StorageScope.CLUSTER_SHARED,
                    )
                }
            ),
            governance_scratch_root=tmp_path / "scratch",
            environment={"EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint")},
        ).run(_direct_faiss_recipe(dataset_root), run_id="faiss-run")

    assert events == ["shutdown"]


def test_runtime_failure_shuts_faiss_down_before_cluster_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    cluster = ClusterClient()
    coordinator = _RecordingFaissCoordinator(events, cluster, fail_stage=True)
    _patch_cluster_lifecycle(monkeypatch, events)
    dataset_root = tmp_path / "datasets/source"
    write_lerobot_dataset(dataset_root, episode_count=0)
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                tmp_path / "datasets",
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )

    with pytest.raises(RuntimeError, match="faiss stage failed"):
        Runtime(
            registry=create_builtin_registry(faiss_index_coordinator=cast(Any, coordinator)),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=tmp_path / "scratch",
            environment={},
        ).run(_direct_faiss_recipe(dataset_root), run_id="faiss-run")

    assert events == ["cluster-start", "prepare", "stage", "shutdown", "cluster-close"]


def test_empty_direct_faiss_dataset_stages_inside_cluster_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    cluster = ClusterClient()
    coordinator = _RecordingFaissCoordinator(events, cluster)
    _patch_cluster_lifecycle(monkeypatch, events)
    dataset_root = tmp_path / "datasets/source"
    write_lerobot_dataset(dataset_root, episode_count=0)
    stores = StoreSet(
        {
            "datasets": PosixArtifactStore(
                tmp_path / "datasets",
                scope=StorageScope.CLUSTER_SHARED,
            )
        }
    )

    Runtime(
        registry=create_builtin_registry(faiss_index_coordinator=cast(Any, coordinator)),
        cluster_client=cluster,
        stores=stores,
        governance_scratch_root=tmp_path / "scratch",
        environment={},
    ).run(_direct_faiss_recipe(dataset_root), run_id="faiss-run")

    assert events == ["cluster-start", "prepare", "stage", "commit", "shutdown", "cluster-close"]


def test_runtime_preserves_business_error_when_both_cleanups_fail(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []
    cluster = ClusterClient()
    cluster.state = ClusterState.CONNECTED
    coordinator = _RecordingFaissCoordinator(events, cluster, fail_shutdown=True)
    runtime = Runtime(cluster_client=cluster)
    runtime._faiss_index_coordinator = cast(Any, coordinator)

    def fail_run(*args: object, **kwargs: object) -> NoReturn:
        raise RuntimeError("business failed")

    def fail_close(client: ClusterClient) -> None:
        events.append("cluster-close")
        raise ValueError("cluster close failed")

    monkeypatch.setattr(runtime, "_run_with_observer", fail_run)
    monkeypatch.setattr(ClusterClient, "close", fail_close)

    with (
        caplog.at_level(logging.WARNING, logger="recipe.govern.pipeline.runtime"),
        pytest.raises(RuntimeError, match="business failed"),
    ):
        runtime.run(_direct_faiss_recipe(), run_id="faiss-run")

    assert events == ["shutdown", "cluster-close"]
    assert sum("cleanup failed" in record.getMessage() for record in caplog.records) == 2


def test_runtime_raises_first_cleanup_error_after_trying_all_cleanups(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []
    cluster = ClusterClient()
    cluster.state = ClusterState.CONNECTED
    coordinator = _RecordingFaissCoordinator(events, cluster, fail_shutdown=True)
    runtime = Runtime(cluster_client=cluster)
    runtime._faiss_index_coordinator = cast(Any, coordinator)

    def complete_run(*args: object, **kwargs: object) -> object:
        return object()

    def fail_close(client: ClusterClient) -> None:
        events.append("cluster-close")
        raise ValueError("cluster close failed")

    monkeypatch.setattr(runtime, "_run_with_observer", complete_run)
    monkeypatch.setattr(ClusterClient, "close", fail_close)

    with (
        caplog.at_level(logging.WARNING, logger="recipe.govern.pipeline.runtime"),
        pytest.raises(OSError, match="faiss shutdown failed"),
    ):
        runtime.run(_direct_faiss_recipe(), run_id="faiss-run")

    assert events == ["shutdown", "cluster-close"]
    assert sum("cleanup failed" in record.getMessage() for record in caplog.records) == 1
