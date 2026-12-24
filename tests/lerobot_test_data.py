from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]


def corrupt_middle_video_packet(path: Path) -> None:
    """Damage an MPEG-4 packet without changing the MP4 container metadata."""
    with av.open(str(path)) as container:
        packets = [(packet.pos, packet.size) for packet in container.demux(video=0) if packet.size]
    if len(packets) < 3:
        raise ValueError("middle-packet fixture requires at least three frames")
    position, size = packets[len(packets) // 2]
    with path.open("r+b") as stream:
        stream.seek(position)
        stream.write(b"\x00" * size)


def write_lerobot_dataset(
    root: Path,
    *,
    episode_count: int = 2,
    frames_per_episode: int = 3,
    video_key: str | None = None,
) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "total_episodes": episode_count,
                "total_frames": episode_count * frames_per_episode,
                "total_tasks": 1,
                "total_videos": episode_count if video_key else 0,
                "total_chunks": 1,
                "chunks_size": 1000,
                "fps": 30,
                "data_path": ("data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"),
                "video_path": (
                    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
                    if video_key
                    else None
                ),
                "features": {
                    "action": {"dtype": "float32", "shape": [1]},
                    "observation.state": {"dtype": "float32", "shape": [1]},
                    **(
                        {
                            video_key: {
                                "dtype": "video",
                                "shape": [16, 16, 3],
                                "names": ["height", "width", "channels"],
                                "info": {
                                    "video.height": 16,
                                    "video.width": 16,
                                    "video.channels": 3,
                                    "video.codec": "mpeg4",
                                    "video.pix_fmt": "yuv420p",
                                    "video.fps": 30,
                                    "video.is_depth_map": False,
                                    "has_audio": False,
                                },
                            }
                        }
                        if video_key
                        else {}
                    ),
                },
            }
        ),
        encoding="utf-8",
    )
    (meta / "episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": index, "tasks": ["test"], "length": frames_per_episode})
            + "\n"
            for index in range(episode_count)
        ),
        encoding="utf-8",
    )
    (meta / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "test"}) + "\n",
        encoding="utf-8",
    )
    for episode_index in range(episode_count):
        data_path = root / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        values = [[float(index)] for index in range(frames_per_episode)]
        pq.write_table(
            pa.table({"action": values, "observation.state": values}),
            data_path,
        )
        if video_key:
            _write_video(
                root / "videos" / "chunk-000" / video_key / f"episode_{episode_index:06d}.mp4",
                frames_per_episode,
            )


def _write_video(path: Path, frame_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            image = np.full((16, 16, 3), (index * 40) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
