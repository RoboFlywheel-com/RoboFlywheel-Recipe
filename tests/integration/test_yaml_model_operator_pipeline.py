from __future__ import annotations

import json
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from pathlib import Path
from threading import Thread

import pytest

from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec

cv2 = import_module("cv2")
np = import_module("numpy")
pa = import_module("pyarrow")
pq = import_module("pyarrow.parquet")


def _write_video(path: Path, values: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (16, 12),
    )
    if not writer.isOpened():
        raise RuntimeError("test video writer is unavailable")
    try:
        for value in values:
            writer.write(np.full((12, 16, 3), value, dtype=np.uint8))
    finally:
        writer.release()


def _write_lerobot_dataset(root: Path, *, episode_count: int) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "total_episodes": episode_count,
        "total_frames": episode_count * 3,
        "total_tasks": 1,
        "total_videos": episode_count,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.avi"
        ),
        "fps": 5,
        "features": {
            "action": {"dtype": "float32", "shape": [1]},
            "observation.state": {"dtype": "float32", "shape": [1]},
            "camera": {"dtype": "video", "shape": [12, 16, 3]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    episodes = [
        {"episode_index": index, "tasks": ["test"], "length": 3} for index in range(episode_count)
    ]
    (meta / "episodes.jsonl").write_text(
        "".join(f"{json.dumps(episode)}\n" for episode in episodes),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        f"{json.dumps({'task_index': 0, 'task': 'test'})}\n",
        encoding="utf-8",
    )
    for episode_index in range(episode_count):
        data_path = root / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "action": [[0.0], [0.1], [0.2]],
                    "observation.state": [[-0.1], [0.0], [0.1]],
                }
            ),
            data_path,
        )
        _write_video(
            root / f"videos/chunk-000/camera/episode_{episode_index:06d}.avi",
            [40 + episode_index, 60 + episode_index, 80 + episode_index],
        )


@pytest.mark.ray
def test_yaml_video_embedding_runs_in_ray_task_and_persists_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = (tmp_path / "source-a", tmp_path / "source-b")
    recipe_path = tmp_path / "recipe.yaml"
    for source in sources:
        _write_lerobot_dataset(source, episode_count=1)
    secret = tmp_path / "api-key"
    secret.write_text("local-test-token\n", encoding="utf-8")
    monkeypatch.delenv("TEST_MODEL_KEY", raising=False)
    monkeypatch.setenv("TEST_MODEL_KEY_FILE", str(secret))
    monkeypatch.setenv("EC_RUN_DIR", str(tmp_path / "run-control"))
    requests: list[tuple[str, str | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization")))
            embeddings = [
                {"index": index, "type": "vl", "embedding": [float(index + 1), 1.0]}
                for index, _ in enumerate(payload["input"]["contents"])
            ]
            data = json.dumps({"output": {"embeddings": embeddings}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    GovernSpec.from_dict(
        {
            "name": "video_embedding",
            "reader": {
                "type": "lerobot",
                "paths": [str(source) for source in sources],
                "semantic_map": {},
                "validators": [],
                "max_episodes_per_task": 2,
            },
            "pipeline": [
                {
                    "video_quality": {"streams": ["camera"]},
                    "outputs": {
                        "scores": [
                            "video_blur_score",
                            "video_exposure_score",
                            "video_low_contrast_score",
                            "video_frozen_frame_score",
                            "video_dropped_frame_score",
                            "video_corrupted_frame_score",
                            "video_multiview_sync_offset_seconds",
                        ],
                        "tags": [
                            "video_quality_evaluated",
                            "video_quality_passed",
                            "video_quality_failed",
                            "video_blur_detected",
                            "video_exposure_detected",
                            "video_low_contrast_detected",
                            "video_frozen_frame_detected",
                            "video_dropped_frame_detected",
                            "video_corrupted_frame_detected",
                        ],
                        "attributes": [{"key": "video_quality_stream_count", "type": "int64"}],
                    },
                },
                {
                    "video_embedding": {
                        "streams": ["camera"],
                        "frame_rate": 5.0,
                        "model_id": "local-test-embedding",
                        "base_url": f"http://127.0.0.1:{server.server_port}/embedding",
                        "api_key_env": "TEST_MODEL_KEY",
                        "inference_batch_size": 2,
                    },
                    "outputs": {
                        "tags": [
                            "video_embedding_available",
                        ],
                        "attributes": [
                            {"key": "video_embedding_stream_count", "type": "int64"},
                            {"key": "video_embedding_dimension", "type": "int64"},
                            {"key": "video_embedding_model", "type": "string"},
                        ],
                    },
                },
            ],
            "writer": {
                "type": "governance_sidecar",
                "format": "jsonl",
            },
        }
    ).to_yaml(recipe_path)

    try:
        result = GovernSpec.from_yaml(recipe_path).run(
            registry=create_builtin_registry(),
            cluster_client=ClusterClient(num_cpus=2),
            stores=StoreSet(
                {"datasets": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            governance_scratch_root=tmp_path / "governance-scratch",
            run_id="external-embedding-integration",
        )
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()

    assert result.output.total_episodes == 2
    for source in sources:
        _, governance = read_governance_file(
            source / "meta/roboflywheel/governance/external-embedding-integration.jsonl",
            storage_format=GovernanceFormat.JSONL,
        )
        assert len(governance) == 1
        outputs = governance[0].output_mapping
        assert outputs["video_quality_passed"] is True
        assert outputs["video_embedding_available"] is True
        assert outputs["video_embedding_dimension"] == 4
        assert outputs["video_embedding_stream_count"] == 1
        assert outputs["video_embedding_model"] == "local-test-embedding"
    assert requests
    assert all(
        path == "/embedding" and auth == "Bearer local-test-token" for path, auth in requests
    )
