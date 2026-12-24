from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import av
import numpy as np
import pyarrow.parquet as pq
import pytest
from tests.storage_fakes import FakeOssTransport
from tests.training_loader_fixtures import make_loader_delivery
from tests.unit.training.test_samples import VIEW, make_full_recipe, sample_spec

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.object import ObjectArtifactStore
from recipe.common.storage.providers.aliyun_oss import OssArtifactStore
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.deployment import load_deployment_profile
from recipe.deployment.track4world import IDENTITY_KEYS, Track4WorldRuntime
from recipe.training.frame_alignment import select_frames
from recipe.training.local_samples import LocalTrainingSamples
from recipe.training.prepare_evo import prepare_delivery
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.trace_backend import model_asset_identity, stream_traces
from recipe.training.trace_geometry import DenseOutput, compute_grid_traces, stitch_dense_chunks
from recipe.training.trace_runtime import encode_trace_episode, trace_implementation
from recipe.training.trace_storage import (
    TRACE_FIELDS,
    TRACE_SCHEMA,
    read_trace_row,
    trace_table,
    write_trace_shards,
)


def dense_chunk(frames):
    count = len(frames)
    height = width = 32
    first = int(frames[0][0, 0, 0])
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    points = np.broadcast_to(
        np.stack((xx / width, yy / height, np.ones_like(xx)), -1), (count, height, width, 3)
    ).copy()
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (count, 4, 4)).copy()
    poses[:, 0, 3] = np.arange(count, dtype=np.float32) / 100
    flow = np.broadcast_to(np.stack((xx, yy)), (count - 1, 2, height, width)).copy()
    confidence = np.ones_like(flow)
    if first <= 70 < first + count - 1:
        confidence[70 - first, :, :12] = 0
    return DenseOutput(
        flow,
        confidence,
        points,
        np.ones((count, height, width), np.float32),
        poses,
        np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)).copy(),
        (height, width),
        (1.0, 1.0),
    )


@pytest.mark.parametrize("count", [2, 47, 48, 49, 80, 81, 130])
def test_streamed_dense_owners_and_geometry_match_reference(count):
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(count)]
    chunks = []
    for start in range(0, count, 32):
        chunks.append((start, dense_chunk(frames[start : start + 48])))
        if start + 48 >= count:
            break
    dense = (
        chunks[0][1]
        if len(chunks) == 1
        else stitch_dense_chunks(chunks, frame_count=count, overlap=16)
    )
    expected = compute_grid_traces(dense, compensate=True)
    actual = list(stream_traces(enumerate(frames), dense_chunk))
    assert [x[0] for x in actual] == list(range(count))
    for field, values in zip(("uvz", "valid", "anchor_uvz", "anchor_valid"), expected, strict=True):
        np.testing.assert_array_equal(np.stack([row[2][field] for row in actual]), values)
    assert not actual[-1][2]["valid"].any()


def test_shared_timestamp_selection_and_invalid_input():
    frames = [(0, 0.0, "a"), (1, 0.1, "b"), (2, 0.2, "c")]
    assert [v[0] for v in select_frames(frames, [0, 0.001, 0.1, 0.11, 0.5])] == [0, 1, 1, 2, 2]
    for invalid in ([0, float("nan")], [0.2, 0.1]):
        with pytest.raises(ValueError, match="timestamps"):
            list(select_frames(frames, invalid))
    with pytest.raises(ValueError, match="timestamps"):
        list(select_frames([(0, 0.2, 0), (1, 0.1, 1)], [0.3]))
    with pytest.raises(ValueError, match="two video"):
        list(stream_traces([(0, np.zeros((2, 2, 3), np.uint8))], dense_chunk))


def test_streaming_first_anchor_does_not_decode_the_complete_episode():
    decoded = []
    chunks = []

    def frames():
        for i in range(1000):
            decoded.append(i)
            yield i / 30, np.full((2, 2, 3), i % 256, np.uint8)

    def infer(values):
        chunks.append(len(values))
        return dense_chunk(values)

    traces = stream_traces(frames(), infer)
    try:
        index, _, labels = next(traces)
        assert index == 0 and labels["uvz"].shape == (256, 50, 3)
        # Two fixed chunks supply the first 51 owned frames plus one-frame EOF lookahead.
        assert len(decoded) == 81 and chunks == [48, 48]
    finally:
        traces.close()


class FakeTraceBackend:
    def traces(self, video):
        with av.open(str(video)) as container:
            frames = [
                (frame.time, frame.to_ndarray(format="rgb24"))
                for frame in container.decode(video=0)
            ]
        yield from stream_traces(frames, dense_chunk)


def fake_runtime():
    return Track4WorldRuntime.from_dict(
        {
            "repository_root": "/model/source",
            "checkpoint_path": "/model/weights.pth",
            "hf_home": "/model/hf",
            "torch_home": "/model/torch",
            "identity": {k: "1" * (64 if k.endswith("sha256") else 40) for k in IDENTITY_KEYS},
        }
    )


def test_asset_identity_covers_da3_architecture_and_every_weight(tmp_path):
    runtime = replace(
        fake_runtime(),
        repository_root=str(tmp_path / "source"),
        checkpoint_path=str(tmp_path / "main.pth"),
        hf_home=str(tmp_path / "hf"),
        torch_home=str(tmp_path / "torch"),
    )
    da3 = tmp_path / "hf/hub/models--depth-anything--DA3NESTED-GIANT-LARGE-1.1"
    paths = {
        "source_sha256": tmp_path / "source/track4world/nets/external/da3/config.yaml",
        "weights_sha256": tmp_path / "main.pth",
        "da3_config_sha256": da3 / "snapshots" / ("1" * 40) / "config.json",
        "da3_weights_sha256": da3 / "snapshots" / ("1" * 40) / "model.safetensors",
        "convnext_weights_sha256": tmp_path / "torch/hub/checkpoints/convnext_tiny-983f1562.pth",
    }
    config = tmp_path / "source/track4world/config/eval/v1.json"
    for path in (*paths.values(), config, da3 / "refs/main"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    (da3 / "refs/main").write_text("1" * 40)
    original = model_asset_identity(runtime)
    for field, path in paths.items():
        path.write_text("different")
        modified = model_asset_identity(runtime)
        assert modified[field] != original[field]
        assert all(modified[k] == original[k] for k in original if k != field)
        path.write_text("fixture")
    (da3 / "refs/main").write_text("2" * 40)
    with pytest.raises(ValueError, match="frozen revision"):
        model_asset_identity(runtime)


def make_trace_delivery(root, backend="posix", version=3, *, shard_bytes=300000):
    if backend == "posix":
        output = PosixArtifactStore(root / "store", create=True, scope=StorageScope.CLUSTER_SHARED)
    elif backend == "oss":
        output = OssArtifactStore("oss://test/traces", transport=FakeOssTransport())
    else:
        output = ObjectArtifactStore("oss://test/traces", transport=FakeOssTransport())
    _, receipt = make_loader_delivery(root, version, output_store=output)
    artifacts = TrainingArtifacts(
        StoreSet(
            {
                "inputs": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED),
                "output": output,
            }
        ),
        "output",
        root / "trace-scratch",
    )
    receipt = deepcopy(receipt)
    receipt["config"]["trace"] = {"op": "track4world_trace"}
    receipt["trace_identity"] = {
        "model": dict(fake_runtime().identity),
        "implementation": trace_implementation(),
    }
    for source in receipt["sources"]:
        name = source["source_id"]
        receipt["config"]["bindings"][name]["trace_view"] = VIEW
        job = json.loads((root / (name + ".jsonl")).read_text())
        encoded = encode_trace_episode(
            job,
            VIEW,
            FakeTraceBackend(),
            artifacts,
            prefix="trace/" + name,
            shard_bytes=shard_bytes,
        )
        inputs = {
            "model": receipt["trace_identity"]["model"],
            "implementation": trace_implementation(),
            "input": digest(job),
            "view": VIEW,
        }
        library = artifacts.commit_receipt(
            "trace/" + name + "/receipt.json",
            {
                "kind": "training_trace",
                "trace_schema": TRACE_SCHEMA,
                "identity": digest(inputs),
                "inputs": inputs,
                "source_id": name,
                "view": VIEW,
                "selection_digest": source["selection_digest"],
                "episode_count": 1,
                "frame_count": job["row"]["frame_count"],
                "shards": encoded["shards"],
            },
        )
        source["trace"] = artifacts.commit_json("trace/" + name + "/receipt.json", library)
    receipt.pop("receipt_digest")
    receipt["identity"] = digest(
        {"trace_fixture": str(root), "backend": backend, "version": version}
    )
    receipt["receipt_digest"] = digest(receipt)
    return prepare_delivery(receipt, artifacts, root / "with-trace"), receipt, artifacts


@pytest.mark.parametrize("backend", ["posix", "oss"])
@pytest.mark.parametrize("version", [2, 3])
def test_trace_delivery_preserves_raw_records_and_laziness(tmp_path, backend, version):
    path, receipt, artifacts = make_trace_delivery(tmp_path, backend, version)
    reader = LocalTrainingSamples(path)
    assert reader._trace_reader is None
    assert set(reader[0]) == {
        "dataset_key",
        "state",
        "action",
        "prompt",
        "view_order",
        "image_bytes",
    }
    assert reader._trace_reader is None
    with pytest.raises(TypeError):
        reader.read_trace(0.5)
    with pytest.raises(IndexError):
        reader.read_trace(-1)
    for index in [0, 9, 2, 4, 3, 8, 9]:
        trace = reader.read_trace(index)
        assert trace["terminal"] == (index in (3, 9))
        for field, (dtype, shape) in TRACE_FIELDS.items():
            assert trace[field].shape == shape and trace[field].dtype == dtype
        if trace["terminal"]:
            assert not trace["valid"].any()
    assert len(reader._trace_reader.files) <= 2
    opened = reader._trace_reader
    reader.close()
    assert not opened.files and not opened.episodes
    assert reader.read_trace(0)["video_frame_index"] == 0
    # Mutating a returned mask must not alter the cached Parquet or subsequent reads.
    mask = reader.read_trace(0)["valid"]
    mask.fill(0)
    assert reader.read_trace(0)["valid"].any()
    reader.close()
    artifacts.stores.close()


def test_trace_corruption_is_lazy_and_fails_loudly(tmp_path):
    path, _, _ = make_trace_delivery(tmp_path)
    value = json.loads(path.read_text())
    ref = value["sources"][0]["trace"]["shards"][0]["artifact"]
    (path.parents[2] / ref["path"]).write_bytes(b"broken")
    reader = LocalTrainingSamples(path)
    assert reader[0]["state"]
    with pytest.raises(ValueError, match="checksum"):
        reader.read_trace(0)
    reader.close()


def test_trace_view_must_match_delivery_binding(tmp_path, monkeypatch):
    path, _, _ = make_trace_delivery(tmp_path)
    reader = LocalTrainingSamples(path)
    read_json = reader.read_json

    def changed(ref):
        value = read_json(ref)
        if value.get("kind") == "training_trace":
            value["view"] = "another_camera"
            value.pop("receipt_digest")
            value["receipt_digest"] = digest(value)
        return value

    monkeypatch.setattr(reader, "read_json", changed)
    with pytest.raises(ValueError, match="view differs"):
        reader.read_trace(0)
    reader.close()


def test_parquet_roundtrip_and_cross_episode_shards(tmp_path):
    from tests.training_fixtures import make_artifacts

    artifacts = make_artifacts(tmp_path)
    trace = {
        name: np.full(shape, -1 if name in ("cls", "instance") else 1, dtype=dtype)
        for name, (dtype, shape) in TRACE_FIELDS.items()
    }
    rng = np.random.default_rng(42)
    for name in ("uvz", "anchor_uvz"):
        trace[name][...] = rng.uniform(-1, 2, trace[name].shape).astype(np.float32)
        trace[name][..., 2] = rng.uniform(0.1, 3.0, trace[name].shape[:-1]).astype(np.float32)
        trace[name].flat[0] = np.float32(-0.0)
    rows = [trace_table(uid, 0, 7, 0.35, trace) for uid in ("first", "second")]
    shards = write_trace_shards(iter(rows), artifacts, "packed", 1024**2)
    assert len(shards) == 1 and shards[0]["stop"] == 2
    with artifacts.local_file(shards[0]["artifact"]) as path, pq.ParquetFile(path) as parquet:
        assert parquet.num_row_groups == 2
        for i, uid in enumerate(("first", "second")):
            result = read_trace_row(parquet, i)
            assert result["episode_uid"] == uid and result["video_frame_index"] == 7
            for field in TRACE_FIELDS:
                np.testing.assert_array_equal(result[field], trace[field])
                if trace[field].dtype == np.float32:
                    np.testing.assert_array_equal(
                        result[field].view(np.uint32), trace[field].view(np.uint32)
                    )
        assert "BYTE_STREAM_SPLIT" in parquet.metadata.row_group(0).column(4).encodings


def test_recipe_and_deployment_roundtrip(tmp_path):
    raw = sample_spec()
    base = TrainingSampleSpec.from_dict(raw)
    raw["trace"] = {"op": "track4world_trace"}
    with pytest.raises(ConfigurationError, match="trace_view"):
        TrainingSampleSpec.from_dict(raw)
    raw["bindings"]["source"]["trace_view"] = VIEW
    spec = TrainingSampleSpec.from_dict(raw)
    assert spec.encoding_dict() == base.encoding_dict()
    assert TrainingSampleSpec.from_dict(spec.to_dict()) == spec
    _, path, _ = make_full_recipe(tmp_path)
    deployment = load_deployment_profile(path)
    value = deployment.to_dict()
    value["track4world"] = fake_runtime().to_dict()
    from recipe.deployment.configuration import DeploymentProfile

    parsed = DeploymentProfile.from_dict(value)
    assert (
        DeploymentProfile.from_effective_dict(parsed.to_effective_dict()).track4world
        == fake_runtime()
    )
    assert parsed.to_dict()["track4world"] == value["track4world"]
    value["track4world"]["identity"]["source_commit"] = "short"
    with pytest.raises(ValueError, match="source_commit"):
        DeploymentProfile.from_dict(value)
