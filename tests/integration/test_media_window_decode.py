from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.media import FfmpegVideoDecoder, LocalMediaFileStore, MediaAccessor, VideoWindow
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.stages.readers import LeRobotReader

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="real media window probe requires ffmpeg and ffprobe",
)


def _write_media_dataset(root: Path, *, width: int, height: int) -> None:
    write_lerobot_dataset(root, episode_count=1, frames_per_episode=3)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["total_videos"] = 1
    info["video_path"] = (
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.avi"
    )
    info["features"]["camera"] = {"dtype": "video", "shape": [height, width, 3]}
    info_path.write_text(json.dumps(info), encoding="utf-8")
    video_path = root / "videos/chunk-000/camera/episode_000000.avi"
    video_path.parent.mkdir(parents=True)
    subprocess.run(
        [
            str(shutil.which("ffmpeg")),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate=10:duration=1",
            "-c:v",
            "mjpeg",
            str(video_path),
        ],
        check=True,
    )


def test_two_real_datasets_materialize_and_decode_only_a_bounded_window(tmp_path: Path) -> None:
    datasets_root = tmp_path / "datasets"
    _write_media_dataset(datasets_root / "lerobot_pusht", width=96, height=96)
    _write_media_dataset(datasets_root / "lerobot_sample_dataset", width=640, height=480)
    reader = LeRobotReader([datasets_root], max_episodes_per_task=1)
    plans = reader.build_task_plans()
    assert {Path(unquote(urlsplit(plan.manifest.dataset_uri).path)).name for plan in plans} == {
        "lerobot_pusht",
        "lerobot_sample_dataset",
    }

    source_store = PosixArtifactStore(datasets_root, scope=StorageScope.NODE_LOCAL)
    accessor = MediaAccessor(
        sources=StoreSet({"examples": source_store}),
        files=LocalMediaFileStore(
            tmp_path / "media-cache",
            store_id="integration-media",
            node_id="local-test-node",
        ),
    )
    decoder = FfmpegVideoDecoder()

    decoded_shapes: dict[str, tuple[int, int]] = {}
    for plan in plans:
        episode = reader.read_episode_task(plan.tasks[0]).episodes[0]
        media_key = next(iter(episode.media))

        with accessor.acquire(episode, media_key) as lease:
            stream = decoder.probe(lease.path)
            frames = tuple(
                decoder.iter_frames(
                    lease.path,
                    window=VideoWindow(
                        start_seconds=0,
                        duration_seconds=0.3,
                        max_frames=2,
                    ),
                )
            )

        assert len(frames) == 2
        assert [frame.ordinal for frame in frames] == [0, 1]
        assert all(
            len(frame.data) == stream.rgb24_frame_size_bytes
            and (frame.width, frame.height) == (stream.width, stream.height)
            for frame in frames
        )
        assert episode.media[media_key].materializations
        dataset_name = Path(unquote(urlsplit(plan.manifest.dataset_uri).path)).name
        decoded_shapes[dataset_name] = (stream.width, stream.height)

    assert decoded_shapes == {
        "lerobot_pusht": (96, 96),
        "lerobot_sample_dataset": (640, 480),
    }


@pytest.mark.ray
def test_ray_consumer_actor_keeps_decoded_frames_out_of_episode_payload(tmp_path: Path) -> None:
    import hashlib
    import tempfile

    import ray

    from recipe.common.core import (
        Episode,
        EpisodeDataError,
        EpisodeRefTask,
        EpisodeTask,
        FailurePolicy,
    )
    from recipe.executor.ray_data import RayDataExecutor
    from recipe.govern.pipeline import Pipeline
    from recipe.govern.stages import Stage, StageRole
    from recipe.govern.stages.operators import Operator, OperatorProperties

    class ReadEpisodeSourceStage(Stage[EpisodeRefTask, EpisodeTask]):
        def __init__(self, source_reader: LeRobotReader) -> None:
            super().__init__(name="media_probe_read", role=StageRole.SOURCE)
            self._reader = source_reader

        def process(self, task: EpisodeRefTask) -> EpisodeTask:
            return self._reader.read_episode_task(task)

    class MediaWindowProbeOperator(Operator):
        def __init__(self, *, datasets_root: Path, cache_root: Path) -> None:
            super().__init__(
                name="media_window_probe",
                properties=OperatorProperties(
                    deterministic=True,
                    idempotent=True,
                    has_side_effects=False,
                    allows_retry=True,
                ),
            )
            self._datasets_root = datasets_root
            self._cache_root = cache_root
            self._accessor: MediaAccessor | None = None
            self._decoder: FfmpegVideoDecoder | None = None

        def setup_on_node(self) -> None:
            source_store = PosixArtifactStore(
                self._datasets_root,
                scope=StorageScope.NODE_LOCAL,
            )
            self._accessor = MediaAccessor(
                sources=StoreSet({"examples": source_store}),
                files=LocalMediaFileStore(
                    self._cache_root,
                    store_id="ray-probe-media",
                    node_id="ray-probe-node",
                ),
            )

        def setup(self) -> None:
            self._decoder = FfmpegVideoDecoder()

        def process_episode(self, episode: Episode) -> None:
            if self._accessor is None or self._decoder is None:
                raise RuntimeError("media probe dependencies were not initialized")
            if not episode.media:
                raise EpisodeDataError("episode does not declare media")
            media_key = next(iter(episode.media))
            with self._accessor.acquire(episode, media_key) as lease:
                frames = self._decoder.iter_frames(
                    lease.path,
                    window=VideoWindow(
                        start_seconds=0,
                        duration_seconds=0.2,
                        max_frames=1,
                    ),
                )
                try:
                    frame = next(frames)
                except StopIteration as error:
                    raise EpisodeDataError("video window did not yield a frame") from error
                finally:
                    close = getattr(frames, "close", None)
                    if close is not None:
                        close()
            episode.metadata["media_window_probe"] = {
                "media_key": media_key,
                "width": frame.width,
                "height": frame.height,
                "sha256": hashlib.sha256(frame.data).hexdigest(),
            }
            episode.record_passed(self.name)

    class EpisodeTaskSink(Stage[EpisodeTask, EpisodeTask]):
        def __init__(self) -> None:
            super().__init__(name="media_probe_sink", role=StageRole.SINK)

        def process(self, task: EpisodeTask) -> EpisodeTask:
            return task

    datasets_root = tmp_path / "datasets"
    _write_media_dataset(datasets_root / "lerobot_pusht", width=96, height=96)
    _write_media_dataset(datasets_root / "lerobot_sample_dataset", width=640, height=480)
    reader = LeRobotReader([datasets_root], max_episodes_per_task=1)
    initial_tasks = tuple(plan.tasks[0] for plan in reader.build_task_plans())
    pipeline = Pipeline.from_stages(
        (
            ReadEpisodeSourceStage(reader),
            MediaWindowProbeOperator(
                datasets_root=datasets_root,
                cache_root=tmp_path / "ray-media-cache",
            ),
            EpisodeTaskSink(),
        ),
        name="media-window-probe",
    )

    ray_temp_dir = tempfile.mkdtemp(prefix="rfc-media-ray-", dir="/tmp")
    ray.init(num_cpus=2, include_dashboard=False, _temp_dir=ray_temp_dir)
    try:
        result = RayDataExecutor(actor_pool_size=1).execute_pipeline(
            pipeline,
            failure_policy=FailurePolicy(max_attempts=1),
            initial_tasks=initial_tasks,
        )
    finally:
        ray.shutdown()
        shutil.rmtree(ray_temp_dir, ignore_errors=True)

    assert result.failures == ()
    assert result.skipped == ()
    assert len(result.outputs) == 2
    output_tasks = tuple(task for task in result.outputs if isinstance(task, EpisodeTask))
    assert len(output_tasks) == len(result.outputs)
    episodes = [episode for task in output_tasks for episode in task.episodes]
    assert len(episodes) == 2
    assert all(episode.metadata["media_window_probe"]["sha256"] for episode in episodes)
    assert all(
        not any(isinstance(value, bytes) for value in episode.metadata.values())
        for episode in episodes
    )
