from __future__ import annotations

import base64
import bisect
import io
import pickle
from fractions import Fraction

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from tests.unit.training.test_samples import VIEW, sample_spec, write_sample_dataset

from recipe.common.storage import StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.training.frame_alignment import select_frames
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_encoding import INDEX_FIELDS, encode_episode
from recipe.training.trace_runtime import encode_trace_episode
from recipe.training.trace_storage import TRACE_FIELDS, read_trace_row


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("data_rate,video_rate", [(20, 20), (10, 30), (40, 20), (30, 20)])
def test_exact_rational_times_are_independent_alignment_oracle(dtype, data_rate, video_rate):
    times = [Fraction(i, data_rate) for i in range(112)]
    video = [Fraction(i, video_rate) for i in range(180)]
    expected = [min(bisect.bisect_left(video, t), len(video) - 1) for t in times]
    stored = np.asarray([float(t) for t in times], dtype=dtype).astype(np.float64)
    actual = list(
        select_frames(
            [(i, float(t), None) for i, t in enumerate(video)], stored, timestamp_dtype=dtype
        )
    )
    assert [r[0] for r in actual] == expected
    assert [r[1] for r in actual] == [float(video[i]) for i in expected]


def test_nonuniform_pts_offsets_and_real_between_frame_times():
    video = [(0, 0.0, "a"), (1, 0.05, "b"), (2, 0.17, "c"), (3, 0.35, "d")]
    data = np.asarray([0, 0.05, 0.06, 0.17, 0.18, 0.5], dtype=np.float32).astype(float)
    assert [r[0] for r in select_frames(video, data, timestamp_dtype="float32")] == [
        0,
        1,
        2,
        2,
        3,
        3,
    ]
    assert [r[0] for r in select_frames(video, [0.050000001, 0.170000001])] == [2, 3]
    # Real positive offsets must not be swallowed by a global millisecond tolerance.
    assert [
        r[0] for r in select_frames(video, [float(np.float32(0.05001))], timestamp_dtype="float32")
    ] == [2]


@pytest.mark.parametrize("repeat", [1, 2, 8])
def test_precision_ambiguity_and_dtype_validation(repeat):
    with pytest.raises(ValueError, match="ambiguous"):
        list(
            select_frames(
                [(i, 2**20, None) for i in range(repeat)] + [(repeat, 2**20 + 0.05, None)],
                [float(2**20)],
                timestamp_dtype="float32",
            )
        )
    with pytest.raises(ValueError, match="timestamp_dtype"):
        list(select_frames([(0, 0.0, None)], [0.0], timestamp_dtype="float16"))
    with pytest.raises(ValueError, match="declared precision"):
        list(select_frames([(0, 0.0, None), (1, 0.1, None)], [0.1], timestamp_dtype="float32"))


def test_one_frame_lookahead_is_bounded_and_repeated_times_reuse_first():
    consumed = []

    def frames():
        for i in range(10000):
            consumed.append(i)
            yield i, i / 20, object()

    chosen = select_frames(frames(), [0.0, 0.0, float(np.float32(0.05))], timestamp_dtype="float32")
    first = next(chosen)
    assert consumed == [0, 1]
    assert next(chosen) is first
    assert next(chosen)[0] == 1
    assert consumed == [0, 1, 2]


def test_duplicate_pts_keep_first_match_and_last_frame_at_eof():
    frames = [(0, 0.0, "first"), (1, 0.0, "last")]
    actual = list(select_frames(frames, [0.0, 0.0, 1.0], timestamp_dtype="float32"))
    assert [r[2] for r in actual] == ["first", "first", "last"]


class FrameMarkerBackend:
    def traces(self, path):
        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                trace = {
                    name: np.zeros(shape, dtype) for name, (dtype, shape) in TRACE_FIELDS.items()
                }
                trace["anchor_uvz"][:, 2] = 1 + i / 100
                trace["cls"].fill(-1)
                trace["instance"].fill(-1)
                yield i, float(frame.time), trace


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("data_rate", [10, 20, 40])
def test_real_parquet_dual_view_jpeg_trace_and_action_use_independent_source_oracle(
    tmp_path, dtype, data_rate
):
    root = tmp_path / "input"
    count = 8
    write_sample_dataset(root, count=1, frames=count)
    data = root / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(data)
    source_times = [Fraction(i, data_rate) for i in range(count)]
    table = table.set_column(
        table.column_names.index("timestamp"),
        "timestamp",
        pa.array(np.asarray([float(t) for t in source_times], dtype=dtype)),
    )
    pq.write_table(table, data)
    views = [VIEW, "observation.images.wrist"]
    expected_images = {}
    media = {}
    for ordinal, view in enumerate(views):
        path = root / f"videos/chunk-000/{view}/episode_000000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=20)
            stream.width = stream.height = 16
            stream.pix_fmt = "yuv420p"
            for i in range(16):
                rgb = np.full((16, 16, 3), i * 13 if ordinal == 0 else 230 - i * 11, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        with av.open(str(path)) as container:
            decoded = list(container.decode(video=0))
        assert [Fraction(f.pts) * f.time_base for f in decoded] == [
            Fraction(i, 20) for i in range(16)
        ]
        expected_images[view] = []
        for frame in decoded:
            output = io.BytesIO()
            Image.fromarray(frame.to_ndarray(format="rgb24")).resize(
                (8, 8), Image.Resampling.BICUBIC
            ).save(output, format="JPEG", quality=95)
            expected_images[view].append(output.getvalue())
        media[view] = {"uri": path.as_uri()}
    stores = StoreSet(
        {
            "input": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED),
            "output": PosixArtifactStore(
                tmp_path / "output", create=True, scope=StorageScope.CLUSTER_SHARED
            ),
        }
    )
    artifacts = TrainingArtifacts(stores, "output", tmp_path / "scratch")
    job = {
        "ordinal": 0,
        "row": {
            "source_id": "source",
            "episode_uid": "ep0",
            "dataset_id": "dataset0",
            "frame_count": count,
        },
        "dataset": {
            "metadata": [{"uri": (root / "meta/tasks.jsonl").as_uri()}],
            "fields": {k: {"components": [{}]} for k in ("action", "observation.state")},
        },
        "files": {"data": {"uri": data.as_uri()}, "media": media},
    }
    config = sample_spec()
    config["bindings"]["source"]["views"] = views
    try:
        encoded = encode_episode(
            job,
            TrainingSampleSpec.from_dict(config),
            artifacts,
            prefix="samples",
            shard_bytes=2**20,
        )
        traced = encode_trace_episode(
            job, VIEW, FrameMarkerBackend(), artifacts, prefix="traces", shard_bytes=2**20
        )
        expected = [
            min(bisect.bisect_left([Fraction(j, 20) for j in range(16)], t), 15)
            for t in source_times
        ]
        trace_rows = []
        for shard in traced["shards"]:
            with artifacts.local_file(shard["artifact"]) as path, pq.ParquetFile(path) as file:
                trace_rows.extend(read_trace_row(file, i) for i in range(file.num_row_groups))
        indexes = np.frombuffer(base64.b64decode(encoded["index_b64"]), dtype=INDEX_FIELDS)
        for i, entry in enumerate(indexes):
            anchor = min(i, count - 1)
            with artifacts.local_file(encoded["files"][entry["file_id"]]) as path:
                record = pickle.loads(
                    path.read_bytes()[entry["offset"] : entry["offset"] + entry["size"]]
                )
            assert record["state"] == [anchor]
            assert record["action"] == [[min(i + j, count - 1)] for j in range(5)]
            for view in views:
                assert record["image_bytes"][view] == expected_images[view][expected[anchor]]
            trace = trace_rows[anchor]
            assert trace["data_frame_index"] == anchor
            assert trace["video_frame_index"] == expected[anchor]
            assert trace["video_timestamp"] == float(Fraction(expected[anchor], 20))
            np.testing.assert_array_equal(
                trace["anchor_uvz"][:, 2], np.full(256, 1 + expected[anchor] / 100, np.float32)
            )
    finally:
        stores.close()
