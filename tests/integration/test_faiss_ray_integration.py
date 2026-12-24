from __future__ import annotations

# ruff: noqa: E402
import shutil
import sys
import tempfile
from collections.abc import Generator
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import pytest

faiss = pytest.importorskip("faiss")
np = pytest.importorskip("numpy")
ray = pytest.importorskip("ray")
pytestmark = pytest.mark.ray

from recipe.common.core import (
    DatasetManifest,
    DatasetTaskPlan,
    EpisodeRef,
    EpisodeRefTask,
    SourceRef,
)
from recipe.common.storage import PosixArtifactStore, StorageScope
from recipe.govern.vector.faiss_index import EMPTY_FAISS_INDEX_FINGERPRINT, stable_faiss_id
from recipe.govern.vector.faiss_ray import FaissIndexCoordinator

_METADATA = {
    "model_id": "Searchium-ai/clip4clip-webvid150k",
    "revision": "requested-revision",
    "resolved_revision": "resolved-revision",
    "frame_rate": 1.0,
    "image_size": 224,
}


def _task_plan(dataset_uri: str, episode_uid: str) -> DatasetTaskPlan:
    ref = EpisodeRef(
        episode_uid=episode_uid,
        source_ref=SourceRef(
            format_name="lerobot_v2.1",
            dataset_uri=dataset_uri,
            episode_key=episode_uid,
            source_order=0,
        ),
    )
    return DatasetTaskPlan(
        manifest=DatasetManifest(
            format_name="lerobot_v2.1",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
            expected_episode_count=1,
        ),
        tasks=(EpisodeRefTask.from_refs((ref,)),),
    )


def _empty_task_plan(dataset_uri: str) -> DatasetTaskPlan:
    return DatasetTaskPlan(
        manifest=DatasetManifest(
            format_name="lerobot_v2.1",
            dataset_uri=dataset_uri,
            episode_index_uri=f"{dataset_uri}/meta/episodes.jsonl",
            expected_episode_count=0,
        ),
        tasks=(),
    )


def _path(uri: str) -> Path:
    return Path(unquote(urlsplit(uri).path))


@pytest.fixture
def one_cpu_ray_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    from ray._private.runtime_env import uv_runtime_env_hook

    del tmp_path
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    # Ray 2.58 otherwise wraps local workers in a fresh nested `uv run` environment.
    monkeypatch.setattr(uv_runtime_env_hook, "_get_uv_run_cmdline", lambda: None)
    ray_temp = tempfile.mkdtemp(prefix="r", dir="/tmp")
    ray.init(
        num_cpus=1,
        include_dashboard=False,
        log_to_driver=False,
        runtime_env={"py_executable": sys.executable},
        _temp_dir=ray_temp,
    )
    try:
        yield
    finally:
        ray.shutdown()
        shutil.rmtree(ray_temp, ignore_errors=True)


def test_two_datasets_build_separate_queryable_indexes(
    one_cpu_ray_cluster: None, tmp_path: Path
) -> None:
    del one_cpu_ray_cluster
    plans = (
        _task_plan("file:///dataset-b", "ep-b"),
        _empty_task_plan("file:///dataset-empty"),
        _task_plan("file:///dataset-a", "ep-a"),
    )
    store_factory = partial(
        PosixArtifactStore,
        tmp_path / "artifacts",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    coordinator = FaissIndexCoordinator(f"run-{uuid4().hex}", store_factory)
    try:
        coordinator.prepare(plans)

        def submit_from_one_cpu_worker() -> dict[str, int]:
            return coordinator.submit_episode(
                "file:///dataset-a",
                "ep-a",
                0,
                {"cam": [1.0, 0.0]},
                {},
                "fingerprint-1",
                _METADATA,
            )

        first = ray.get(
            ray.remote(num_cpus=1)(submit_from_one_cpu_worker).remote(),
            timeout=15,
        )
        assert (
            coordinator.submit_episode(
                "file:///dataset-a",
                "ep-a",
                0,
                {"cam": [1.0, 0.0]},
                {},
                "fingerprint-1",
                _METADATA,
            )
            == first
        )
        coordinator.submit_episode(
            "file:///dataset-b",
            "ep-b",
            0,
            {"cam": [0.0, 1.0]},
            {},
            "fingerprint-1",
            _METADATA,
        )
        with pytest.raises(Exception, match="index fingerprint"):
            coordinator.submit_episode(
                "file:///dataset-a",
                "ep-a",
                0,
                {"cam": [1.0, 0.0]},
                {},
                "fingerprint-2",
                _METADATA,
            )

        staged = coordinator.stage()
        publications = coordinator.commit(staged)

        assert [item.plan.dataset_id for item in staged] == sorted(
            plan.manifest.dataset_id for plan in plans
        )
        assert [item.manifest.dataset_id for item in publications] == [
            item.plan.dataset_id for item in staged
        ]
        empty = next(
            item for item in publications if item.manifest.dataset_uri == "file:///dataset-empty"
        )
        assert empty.manifest.operator_fingerprint == EMPTY_FAISS_INDEX_FINGERPRINT
        assert empty.manifest.operator_metadata is None
        assert all(
            item.manifest.operator_fingerprint == "fingerprint-1"
            and item.manifest.operator_metadata == _METADATA
            for item in publications
            if item is not empty
        )
        expected = {
            "file:///dataset-a": ([1.0, 0.0], "ep-a"),
            "file:///dataset-b": ([0.0, 1.0], "ep-b"),
        }
        for publication in publications:
            index = faiss.read_index(str(_path(publication.manifest.index_ref.location.uri)))
            if publication is empty:
                assert index.ntotal == 0
                continue
            vector, episode_uid = expected[publication.manifest.dataset_uri]
            _, ids = index.search(np.asarray([vector], dtype=np.float32), 1)
            assert int(ids[0, 0]) == stable_faiss_id(
                publication.manifest.dataset_uri, episode_uid, "cam"
            )
    finally:
        coordinator.shutdown()
        coordinator.shutdown()
