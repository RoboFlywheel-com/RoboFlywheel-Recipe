from __future__ import annotations

import base64
import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from tests.unit.govern.stages.test_lerobot_format import write_fixture
from tests.unit.training.test_samples import VIEW, write_sample_dataset

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.govern.stages.lerobot_format import LeRobotV21Format
from recipe.govern.stages.readers import LeRobotReader
from recipe.training.rfw_encoding import encode_rfw_episode, validate_pose_field
from recipe.training.rfw_library import validate_rfw_library, write_rfw_library
from recipe.training.rfw_prepare import prepare_rfw
from recipe.training.sample_config import RFW_FORMAT, RFW_POSE, TrainingSampleSpec


def config():
    return {
        "use": "selected",
        "format": RFW_FORMAT,
        "bindings": {
            "arm": {
                "state": "observation.state",
                "action": "action",
                "views": [VIEW, "wrist"],
                "arm_key": "franka",
                "pose_contract": RFW_POSE,
                "target_version": "aligned",
                "text_source": "episodes",
            }
        },
    }


@pytest.mark.parametrize(
    "change",
    [
        {"views": [VIEW]},
        {"pose_contract": "joint"},
        {"action_delta": {}},
        {"text_source": "parquet"},
        {"trace_view": "wrist"},
    ],
)
def test_rejects_incompatible_source(change):
    raw = config()
    raw["bindings"]["arm"].update(change)
    with pytest.raises(ConfigurationError):
        TrainingSampleSpec.from_dict(raw)


def test_profile_roundtrip_and_fixed_values():
    doc = config()
    spec = TrainingSampleSpec.from_dict(doc)
    assert TrainingSampleSpec.from_dict(spec.to_dict()) == spec
    assert (spec.image_size, spec.jpeg_quality, spec.action_horizon) == (256, 90, 50)
    with pytest.raises(ConfigurationError, match="fixes"):
        TrainingSampleSpec.from_dict({**doc, "image_size": 224})


def test_numpy_compatibility_is_specific_to_rfw(monkeypatch):
    from importlib import metadata

    from recipe.training.sample_library import implementation_identity

    version = metadata.version
    monkeypatch.setattr(
        metadata, "version", lambda name: "2.0" if name == "numpy" else version(name)
    )
    with pytest.raises(ValueError, match="training-rfw"):
        implementation_identity(RFW_FORMAT)
    assert implementation_identity("evo1_pickle_v1")["dependencies"]["numpy"] == "2.0"


def test_sparse_reader_preserves_physical_index_and_uid(tmp_path):
    write_fixture(tmp_path)
    path = tmp_path / "meta/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[1]["episode_index"] = 1234
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def refs(**opts):
        reader = LeRobotReader([tmp_path], **opts)
        return list(reader.iter_episode_refs(reader.discover_datasets()[0]))

    default = refs()[-1]
    assert default.source_ref.source_order == 1234
    all_refs = refs(allow_sparse_episode_indices=True)
    one = all_refs[-1]
    physical = list(
        LeRobotV21Format(tmp_path, allow_sparse_episode_indices=True).iter_episode_refs()
    )[-1]
    assert physical.source_ref.source_order == 1234
    assert one.episode_uid == physical.episode_uid == default.episode_uid
    assert one.source_ref.source_order == 1 and one.source_ref.episode_key == "1234"
    assert one.source_ref.data_path == "data/chunk-001/episode_001234.parquet"


@pytest.mark.parametrize(
    ("source_frames", "exact_roles"),
    [(7, []), (10_000_000, ["action"]), (10**12, ["observation.state", "action"])],
)
def test_native_record_index_and_statistics(tmp_path, source_frames, exact_roles, monkeypatch):
    root = tmp_path / "src"
    write_sample_dataset(root, count=1, frames=3)
    table_path = root / "data/chunk-000/episode_000000.parquet"
    pose = np.array([[i, 0, 0, 1, 0, 0, 0, 0.5] for i in range(3)], dtype=np.float32)
    action = pose.copy()
    action[:, 0] += 10
    action[:, 3] = -1
    table = pq.read_table(table_path)
    for k, val in (("observation.state", pose), ("action", action)):
        table = table.set_column(table.schema.get_field_index(k), k, pa.array(val.tolist()))
    pq.write_table(table, table_path)
    store = PosixArtifactStore(tmp_path / "out", create=True, scope=StorageScope.CLUSTER_SHARED)
    artifacts = TrainingArtifacts(
        StoreSet({"out": store, "in": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED)}),
        "out",
        tmp_path / "tmp",
    )
    media = {"uri": (root / f"videos/chunk-000/{VIEW}/episode_000000.mp4").as_uri()}
    job = {
        "ordinal": 0,
        "row": {
            "episode_uid": "u",
            "dataset_id": "d",
            "episode_key": "0",
            "frame_count": 3,
            "source_id": "arm",
        },
        "files": {"data": {"uri": table_path.as_uri()}, "media": {VIEW: media, "wrist": media}},
        "rfw": {"source_frames": source_frames, "source_episodes": 2, "prompt": "pick"},
        "dataset": {"dataset_uri": root.as_uri()},
    }
    spec = TrainingSampleSpec.from_dict(config())
    result = encode_rfw_episode(job, spec, artifacts, "lib")
    sizes = np.frombuffer(base64.b64decode(result["sizes"]), dtype="<u4")
    assert len(sizes) == 3
    with artifacts.local_file(result["files"][0]) as path, path.open("rb") as fp:
        for i, size in enumerate(sizes):
            record = pickle.loads(fp.read(int(size)))
            assert record["state_abs"].dtype == np.float32 and record["frame_index"] == i
            np.testing.assert_array_equal(
                record["action_abs"], action[np.minimum(i + np.arange(50), 2)]
            )
            assert Image.open(io.BytesIO(record["image_bytes"]["image_1"])).size == (256, 256)
    source = {"source_id": "arm", "selection_digest": "selected"}
    payload = write_rfw_library(iter([(job, result)]), artifacts, spec, source, "lib", 1, 3)
    receipt = artifacts.commit_receipt("lib/receipt.json", payload)
    validate_rfw_library(receipt, artifacts)
    manifest = artifacts.read_json(receipt["manifest"])
    assert manifest["partial"] and manifest["source"]["episode_subset"] == [0]
    assert manifest["stats_provenance"].get("exact_quantile_fallback_roles", []) == exact_roles
    starts = np.arange(3)[:, None]
    targets = np.minimum(starts + np.arange(50), 2)
    for role, x in (
        ("observation.state", pose[:, 0]),
        ("action", (action[targets, 0] - pose[starts, 0]).ravel()),
    ):
        if role not in exact_roles:
            rate = manifest["stats_provenance"]["rate"][role]
            x = x[np.random.default_rng([0, 0]).random(len(x)) < rate]
        np.testing.assert_array_equal(
            [manifest["norm_stats"][role][key][0] for key in ("q01", "q99")],
            np.quantile(x.astype(np.float64), [0.01, 0.99]),
        )
    stats = manifest["norm_stats"]["action"]
    delivery = {
        "identity": "a" * 64,
        "receipt_digest": "b" * 64,
        "sample_contract": RFW_FORMAT,
        "sources": [
            {
                "library": artifacts.commit_json("lib/receipt.json", receipt),
                "binding": receipt["binding"],
                "source_id": "arm",
                "weight": "1",
            }
        ],
    }
    from recipe.common.storage.config import TrainingSampleStorageProfile
    from recipe.training import rfw_prepare
    from recipe.training.driver import TrainingDriver

    delivery["sources"][0].update(
        stats=receipt["stats"], selection_digest=source["selection_digest"]
    )
    delivery_config = spec.to_dict()
    delivery_config["bindings"]["absent"] = {
        **delivery_config["bindings"]["arm"],
        "dataset_key": "absent",
    }
    delivery = artifacts.commit_receipt(
        "delivery.json",
        {
            **delivery,
            "kind": "training_samples",
            "config": delivery_config,
            "trainable": True,
            "embodiment_map": {"absent": 0, "arm": 1},
            "empty_sources": [
                {
                    "source_id": "absent",
                    "episode_count": 0,
                    "weight": "0",
                    "selection_digest": hashlib.sha256(b"").hexdigest(),
                    "govern_digest": digest("absent"),
                }
            ],
        },
    )
    ref = artifacts.commit_json("delivery.json", delivery)
    driver = TrainingDriver(
        stores=artifacts.stores,
        route=TrainingSampleStorageProfile(store="out"),
        manifest_store="out",
        source_resources={},
        checkpoint_root=tmp_path / "cp",
        checkpoint_map_size=2**20,
        resources=artifacts.resources,
        environment={},
    )
    hash_file = rfw_prepare.compute_file_identity
    checked = []

    def count_bin(path):
        if path.suffix == ".bin":
            checked.append(path)
        return hash_file(path)

    monkeypatch.setattr(rfw_prepare, "compute_file_identity", count_bin)
    for reused in (False, True):
        checked.clear()
        consumer = driver._result(delivery, ref, reused, artifacts).consumer_delivery
        assert (
            consumer["manifest_digest"]
            == json.loads(Path(consumer["manifest_path"]).read_bytes())["digest"]
        )
        assert len(checked) == 1

    output = tmp_path / "consumer"
    path = prepare_rfw(delivery, artifacts, output)
    assert prepare_rfw(delivery, artifacts, output) == path
    original = json.loads(path.read_bytes())
    assert [s["source_id"] for s in original["sources"]] == ["arm"]
    for change in ("omit", "substitute", "sources"):
        local = json.loads(path.read_bytes())
        local.pop("digest")
        name = next(k for k in local["checksums"] if k.endswith(".bin"))
        if change == "omit":
            del local["checksums"][name]
        elif change == "substitute":
            local["checksums"][name] = "f" * 64
        else:
            local["sources"] = []
        path.write_bytes(canonical_bytes({**local, "digest": digest(local)}))
        with pytest.raises(ValueError, match="committed receipt"):
            prepare_rfw(delivery, artifacts, output)
        path.write_bytes(canonical_bytes(original))
    (path.parent / name).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="content differs"):
        prepare_rfw(delivery, artifacts, output)
    assert stats["count"] == 150 and stats["min"][3] == stats["max"][3] == 1
    assert stats["min"][0] == 10 and stats["max"][0] == 12
    assert manifest["norm_stats"]["observation.state"]["count"] == 3


def test_trace_binds_native_ordinals_with_widened_float32_times(tmp_path):
    from tests.unit.training.test_trace import FakeTraceBackend

    from recipe.training.trace_runtime import encode_trace_episode

    root = tmp_path / "dataset"
    write_sample_dataset(root, count=1, frames=5)
    data = root / "data/chunk-000/episode_000000.parquet"
    video = root / f"videos/chunk-000/{VIEW}/episode_000000.mp4"
    store = PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)
    artifacts = TrainingArtifacts(StoreSet({"local": store}), "local", tmp_path / "tmp")
    job = {
        "rfw": {},
        "row": {"episode_uid": "ep", "dataset_id": "d", "frame_count": 5},
        "files": {"media": {VIEW: {"uri": video.as_uri()}}, "data": {"uri": data.as_uri()}},
    }
    table = pq.read_table(data)
    stamps = np.array(table["timestamp"], dtype=np.float32).astype(np.float64)
    col = table.schema.get_field_index("timestamp")
    pq.write_table(table.set_column(col, "timestamp", pa.array(stamps)), data)
    result = encode_trace_episode(
        job, VIEW, FakeTraceBackend(), artifacts, prefix="ok", shard_bytes=10**7
    )
    with artifacts.local_file(result["files"][0]) as path:
        rows = pq.read_table(path, columns=["data_frame_index", "video_frame_index"])
        assert (
            rows["video_frame_index"].to_pylist()
            == rows["data_frame_index"].to_pylist()
            == list(range(5))
        )
    stamps[1] += 0.005
    pq.write_table(table.set_column(col, "timestamp", pa.array(stamps)), data)
    with pytest.raises(ValueError, match="ordinal"):
        encode_trace_episode(
            job, VIEW, FakeTraceBackend(), artifacts, prefix="misaligned", shard_bytes=10**7
        )


@pytest.mark.parametrize("role", ["state", "action"])
def test_rfw_pose_semantics_from_descriptor_and_feature(role):
    names = ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]
    columns = [
        dict(name=name, unit=unit)
        for name, unit in zip(names, ["m"] * 3 + ["unitless"] * 4 + ["ratio"], strict=True)
    ]
    dataset = {
        "fields": {role: {"components": columns}},
        "info": {"features": {role: {"names": names}}},
    }
    validate_pose_field(dataset, role)
    columns[0]["unit"] = "mm"
    with pytest.raises(ValueError, match="mm"):
        validate_pose_field(dataset, role)
    columns[0]["unit"] = "unspecified"
    dataset["info"]["features"][role]["names"] = None
    columns[3]["name"], columns[6]["name"] = columns[6]["name"], columns[3]["name"]
    with pytest.raises(ValueError, match="qw"):
        validate_pose_field(dataset, role)
