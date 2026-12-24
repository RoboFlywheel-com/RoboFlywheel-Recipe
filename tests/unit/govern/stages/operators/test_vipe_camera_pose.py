from __future__ import annotations

import io
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core import Episode, EpisodeMedia, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    OssArtifactStore,
    PosixArtifactStore,
    StorageRole,
    StorageScope,
    StoreSet,
)
from recipe.govern.stages.operators import VipeCameraPoseOperator, decode_operator_file


def _episode(source_ref: ArtifactRef) -> Episode:
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri="oss://example-bucket/datasets/sample",
                episode_key="0",
                source_order=0,
            )
        ),
        metadata={
            "fps": 30,
            "dataset_operator_results": {
                "dataset_semantic_parsing": {
                    "main_video_view": [
                        {"key_name": "observation.images.ego", "type": "image", "distort": "common"}
                    ]
                }
            },
        },
    )
    episode.media["observation.images.ego"] = EpisodeMedia(source_ref=source_ref)
    return episode


def _oss_fixture(tmp_path: Path) -> tuple[ArtifactRef, MediaAccessor]:
    media_uri = "oss://example-bucket/datasets/sample/videos/episode_000000.mp4"
    transport = FakeOssTransport()
    transport.put_bytes(
        bucket="example-bucket",
        key="datasets/sample/videos/episode_000000.mp4",
        payload=b"compressed-video",
        metadata={},
        forbid_overwrite=True,
        expected_etag=None,
    )
    source_store = OssArtifactStore(
        "oss://example-bucket/datasets/sample",
        transport=transport,
        write_prefixes=(),
    )
    observed = source_store.stat(source_store.parse_location(media_uri, role=StorageRole.ARTIFACT))
    source_ref = ArtifactRef(
        location=source_store.parse_location(media_uri, role=StorageRole.ARTIFACT),
        kind="media",
        size_bytes=observed.size_bytes,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version=observed.version,
    )
    accessor = MediaAccessor(
        sources=StoreSet({"source": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "cache",
            store_id="vipe-test-cache",
            node_id="test-node",
        ),
    )
    return source_ref, accessor


def test_vipe_public_configuration_validation() -> None:
    def factory(
        pipeline: str,
        execution_mode: str,
        save_viz: bool,
        save_slam_map: bool,
        save_render_video: bool,
        hydra_overrides: Sequence[str],
    ) -> Any:
        return None

    operator = VipeCameraPoseOperator(
        streams=None,
        pipeline="default",
        fps=None,
        max_seconds=None,
        max_long_edge=None,
        execution_mode="python",
        save_viz=True,
        save_slam_map=True,
        save_render_video=False,
        hydra_overrides=["pipeline.slam.keyframe_interval=8"],
        gpu_memory_gb=8,
        _backend_factory=factory,
    )

    assert operator.resources.gpu_memory_gb == 8
    assert operator.hydra_overrides == ("pipeline.slam.keyframe_interval=8",)

    with pytest.raises(ValueError, match="managed by Curator"):
        VipeCameraPoseOperator(
            hydra_overrides=["streams.base_path=/tmp/input.mp4"],
            _backend_factory=factory,
        )
    with pytest.raises(ValueError, match="CLI"):
        VipeCameraPoseOperator(execution_mode="cli", save_slam_map=True)


def test_vipe_materializes_oss_video_and_stores_verified_npz(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="recipe.govern.stages.operators.vipe_camera_pose")
    source_ref, accessor = _oss_fixture(tmp_path)
    seen: dict[str, Any] = {"factory_calls": 0, "infer_calls": []}

    def backend_factory(
        pipeline: str,
        execution_mode: str,
        save_viz: bool,
        save_slam_map: bool,
        save_render_video: bool,
        hydra_overrides: Sequence[str],
    ) -> Any:
        seen["factory_calls"] += 1
        seen["factory_config"] = (
            pipeline,
            execution_mode,
            save_viz,
            save_slam_map,
            save_render_video,
            hydra_overrides,
        )

        def infer(
            path: Path,
            fps: float,
            max_seconds: float | None,
            max_long_edge: int | None,
            work_dir: Path,
        ) -> dict[str, object]:
            seen["video_bytes"] = path.read_bytes()
            seen["infer_calls"].append((fps, max_seconds, max_long_edge))
            return {
                "frame_indices": np.array([0, 1], dtype=np.int64),
                "intrins": np.array(
                    [[100.0, 101.0, 50.0, 40.0], [100.0, 101.0, 50.0, 40.0]],
                    dtype=np.float32,
                ),
                "c2w": np.array([np.eye(4), np.eye(4)], dtype=np.float32),
                "height": 480,
                "width": 640,
                "runtime_identity": {"upstream": "nv-tlabs/vipe", "version": "test"},
            }

        return infer

    operator = VipeCameraPoseOperator(
        pipeline="default",
        fps=24,
        max_seconds=None,
        max_long_edge=1080,
        gpu_memory_gb=8,
        media_accessor_factory=lambda: accessor,
        _backend_factory=backend_factory,
    )
    operator.setup_on_node()
    operator.setup()
    episodes = [_episode(source_ref), _episode(source_ref)]

    for episode in episodes:
        operator.process(EpisodeTask.from_episodes([episode]))

    timing = [record.message for record in caplog.records if "elapsed_seconds=" in record.message]
    assert len(timing) == 2
    assert all(
        f"stage=vipe_camera_pose episode_uid={episodes[0].episode_uid}" in message
        for message in timing
    )

    assert seen["factory_calls"] == 1
    assert seen["video_bytes"] == b"compressed-video"
    assert seen["infer_calls"] == [(24.0, None, 1080), (24.0, None, 1080)]
    result = episodes[0].metadata["operator_results"]["vipe_camera_pose"]
    assert result["success"] is True
    assert "camera_intrinsics" not in result
    artifact = episodes[0].metadata["operator_artifacts"]["vipe_camera_pose"]
    assert len(artifact["files"]) == 1
    with np.load(io.BytesIO(decode_operator_file(artifact["files"][0]))) as archive:
        assert archive["c2w"].shape == (2, 4, 4)
        assert archive["intrins"].shape == (2, 4)
        assert archive["frame_indices"].tolist() == [0, 1]
    assert artifact["manifest"]["effective_config"]["pipeline"] == "default"
    assert result["effective_config_sha256"] == artifact["manifest"]["effective_config_sha256"]
    assert operator.worker_setup_signature == (True, True)


@pytest.mark.parametrize("interpolated", [False, True])
def test_vipe_publishes_large_native_map_and_reports_actual_coverage(
    tmp_path: Path, interpolated: bool
) -> None:
    from recipe.common.media._artifacts import read_operator_file
    from recipe.govern.stages.operators.vipe_camera_pose import _stream_slug

    source_ref, accessor = _oss_fixture(tmp_path)
    store = PosixArtifactStore(tmp_path / "outputs", scope=StorageScope.NODE_LOCAL, create=True)
    paths = []

    def infer(
        path: Path, fps: float, seconds: float | None, edge: int | None, work_dir: Path
    ) -> dict[str, object]:
        map_path = work_dir / "map.pt"
        with map_path.open("wb") as output:
            output.truncate(9 * 1024 * 1024)
        prepared = work_dir / "prepared.mp4"
        prepared.write_bytes(b"prepared-video")
        decoded = work_dir / "00001.png"
        decoded.write_bytes(b"decoded-frame")
        paths.append(map_path)
        count = 4 if interpolated else 2
        return {
            "frame_indices": np.arange(4) if interpolated else np.array([0, 2]),
            "expected_frame_count": 4,
            "observed_frame_count": 2,
            "chunks": [{"start_frame": 0, "stop_frame": 4}],
            "intrins": np.tile([100, 100, 50, 40], (count, 1)),
            "c2w": np.repeat(np.eye(4)[None], count, axis=0),
            "height": 80,
            "width": 100,
            "camera_type": "pinhole",
            "fps": fps,
            "prepared_video": "prepared.mp4",
            "decoded_frames_prefix": "decoded_frames",
            "decoded_frame_count": 1,
            "output_file_paths": {
                "native/vipe/input_slam_map.pt": map_path,
                "prepared.mp4": prepared,
                "decoded_frames/00001.png": decoded,
            },
        }

    operator = VipeCameraPoseOperator(
        media_accessor_factory=lambda: accessor,
        artifact_store_factory=lambda: store,
        _backend_factory=lambda *args: infer,
    )
    operator.setup_on_node()
    operator.setup()
    episode = _episode(source_ref)
    original_ref = episode.ref
    operator.process_episode(episode)
    assert episode.ref == original_ref
    assert episode.media["observation.images.ego"].source_ref == source_ref
    result = episode.metadata["operator_results"]["vipe_camera_pose"]
    assert result["streams"][0]["pose_coverage"] == 0.5
    artifact = episode.metadata["operator_artifacts"]["vipe_camera_pose"]
    assert "manifest_ref" in artifact
    assert all("artifact_ref" in record for record in artifact["files"])
    assert all("data_base64" not in record for record in artifact["files"])
    stream = artifact["streams"][0]
    assert stream["expected_frame_count"] == 4
    assert stream["camera_type"] == "pinhole"
    assert stream["observed_frame_count"] == 2
    assert stream["chunks"] == [{"start_frame": 0, "stop_frame": 4}]
    assert stream["source_ref"] == source_ref.to_dict()
    assert stream["decoded_frames_prefix"] == (
        f"{_stream_slug('observation.images.ego')}/decoded_frames"
    )
    assert stream["decoded_frame_count"] == 1
    files = {record["name"]: record for record in artifact["files"]}
    assert read_operator_file(files[stream["prepared_video"]], store) == b"prepared-video"
    decoded_name = f"{stream['decoded_frames_prefix']}/00001.png"
    assert read_operator_file(files[decoded_name], store) == b"decoded-frame"
    assert not paths[0].exists()
    assert _stream_slug("camera/left") != _stream_slug("camera.left")


def test_vipe_public_backend_collects_decoded_png_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.stages.operators.vipe_camera_pose import _finish_result

    native = tmp_path / "native"
    (native / "pose").mkdir(parents=True)
    (native / "intrinsics").mkdir()
    np.savez(native / "pose" / "input.npz", data=np.eye(4)[None], inds=[0])
    np.savez(
        native / "intrinsics" / "input.npz",
        data=np.array([[100.0, 100.0, 16.0, 12.0]]),
        inds=[0],
    )
    (native / "intrinsics" / "input_camera.txt").write_text("0: PINHOLE\n")
    prepared = tmp_path / "prepared.mp4"
    prepared.write_bytes(b"video")
    frames = tmp_path / "images"
    frames.mkdir()
    (frames / "00001.png").write_bytes(b"frame-1")
    (frames / "00002.png").write_bytes(b"frame-2")
    monkeypatch.setattr(
        "recipe.govern.stages.operators.vipe_camera_pose._video_metadata",
        lambda _path: {"height": 24, "width": 32, "expected_frame_count": 2, "fps": 24.0},
    )

    result = _finish_result(
        tmp_path,
        native,
        prepared,
        None,
        24.0,
        False,
        False,
        {"upstream": "nv-tlabs/vipe"},
    )

    assert result["decoded_frames_prefix"] == "decoded_frames"
    assert result["decoded_frame_count"] == 2
    assert result["output_file_paths"]["decoded_frames/00001.png"] == frames / "00001.png"
    assert result["output_file_paths"]["decoded_frames/00002.png"] == frames / "00002.png"
