"""Small generated sparse sources; no production-only test behavior."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tests.lerobot_test_data import write_lerobot_dataset


def write_sparse_dataset(root: Path, indexes: tuple[int, ...], *, video: bool = False) -> None:
    write_lerobot_dataset(
        root,
        episode_count=len(indexes),
        frames_per_episode=3,
        video_key="observation.images.camera" if video else None,
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"].update(
        {
            **{
                name: {"dtype": "int64", "shape": [1]}
                for name in ("episode_index", "frame_index", "index", "task_index")
            },
            "timestamp": {"dtype": "float64", "shape": [1]},
        }
    )
    info_path.write_text(json.dumps(info))
    records = []
    for position in reversed(range(len(indexes))):
        index = indexes[position]
        assert index >= position
        original = root / f"data/chunk-000/episode_{position:06d}.parquet"
        table = pq.read_table(original)
        for name, values in (
            ("episode_index", [index] * 3),
            ("frame_index", list(range(3))),
            ("index", list(range(position * 3, position * 3 + 3))),
            ("task_index", [0] * 3),
        ):
            table = table.append_column(name, pa.array(values, type=pa.int64()))
        table = table.append_column("timestamp", pa.array([i / 30 for i in range(3)]))
        target = root / f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet"
        original.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)
        if video:
            old = root / f"videos/chunk-000/observation.images.camera/episode_{position:06d}.mp4"
            new = (
                root
                / f"videos/chunk-{index // 1000:03d}/observation.images.camera"
                / f"episode_{index:06d}.mp4"
            )
            new.parent.mkdir(parents=True, exist_ok=True)
            old.rename(new)
        records.append({"episode_index": index, "tasks": ["test"], "length": 3})
    (root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in reversed(records))
    )
