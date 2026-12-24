from __future__ import annotations

import base64
import io
import json
import pickle
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from PIL import Image
from tests.lerobot_test_data import write_lerobot_dataset
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.object import ObjectArtifactStore
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.schema import Recipe
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_consume import draw_samples
from recipe.training.sample_encoding import INDEX_FIELDS, encode_episode

VIEW = "observation.images.front"


def write_sample_dataset(root, count=2, frames=3):
    write_lerobot_dataset(root, episode_count=count, frames_per_episode=frames, video_key=VIEW)
    for episode_index, path in enumerate(sorted((root / "data").glob("**/*.parquet"))):
        table = pq.read_table(path)
        table = table.append_column("episode_index", pa.array([episode_index] * frames))
        table = table.append_column("frame_index", pa.array(list(range(frames))))
        table = table.append_column(
            "index", pa.array(list(range(episode_index * frames, (episode_index + 1) * frames)))
        )
        table = table.append_column("timestamp", pa.array([i / 30 for i in range(frames)]))
        table = table.append_column("task_index", pa.array([0] * (frames - 1) + [1]))
        pq.write_table(table, path)
    (root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "first"})
        + "\n"
        + json.dumps({"task_index": 1, "task": "last"})
        + "\n"
    )
    episodes = [json.loads(x) for x in (root / "meta/episodes.jsonl").read_text().splitlines()]
    for ep in episodes:
        ep["tasks"] = ["first", "last"]
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in episodes))
    info = json.loads((root / "meta/info.json").read_text())
    info["total_tasks"] = 2
    info["features"].update(
        timestamp={"dtype": "float64", "shape": [1]},
        task_index={"dtype": "int64", "shape": [1]},
        episode_index={"dtype": "int64", "shape": [1]},
        frame_index={"dtype": "int64", "shape": [1]},
        index={"dtype": "int64", "shape": [1]},
    )
    (root / "meta/info.json").write_text(json.dumps(info))


def sample_spec():
    return {
        "use": "full",
        "format": "evo1_pickle_v1",
        "image_size": 8,
        "action_horizon": 5,
        "jpeg_quality": 95,
        "bindings": {
            "source": {
                "state": "observation.state",
                "action": "action",
                "views": [VIEW],
            }
        },
    }


@pytest.mark.parametrize("backend", ["posix", "oss"])
@pytest.mark.parametrize("frames", [1, 3, 7])
@pytest.mark.parametrize("delta", [None, "same_frame_state", "window_start_state"])
@pytest.mark.parametrize("horizon", [1, 5, 50])
def test_evo_record_tail_prompt_jpeg_and_sharding(tmp_path, backend, frames, delta, horizon):
    root = tmp_path / "input"
    write_sample_dataset(root, count=1, frames=frames)
    if delta:
        path = root / "data/chunk-000/episode_000000.parquet"
        table = pq.read_table(path)
        table = table.set_column(
            table.column_names.index("action"),
            "action",
            pa.array([[100 + i, 2 * i + 3, 30 + i] for i in range(frames)]),
        )
        table = table.set_column(
            table.column_names.index("observation.state"),
            "observation.state",
            pa.array([[i, 10 + 3 * i] for i in range(frames)]),
        )
        pq.write_table(table, path)
    output = (
        PosixArtifactStore(tmp_path / "output", create=True, scope=StorageScope.CLUSTER_SHARED)
        if backend == "posix"
        else ObjectArtifactStore("oss://test/sample", transport=FakeOssTransport())
    )
    stores = StoreSet(
        {"inputs": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED), "output": output}
    )
    artifacts = TrainingArtifacts(stores, "output", tmp_path / "scratch")
    media = root / f"videos/chunk-000/{VIEW}/episode_000000.mp4"
    job = {
        "ordinal": 0,
        "row": {
            "source_id": "source",
            "episode_uid": "episode-0",
            "dataset_id": "dataset-0",
            "frame_count": frames,
        },
        "dataset": {
            "metadata": [{"uri": (root / "meta/tasks.jsonl").as_uri()}],
            "fields": {
                "action": {"components": [{}] * (3 if delta else 1)},
                "observation.state": {"components": [{}] * (2 if delta else 1)},
            },
        },
        "files": {
            "data": {"uri": (root / "data/chunk-000/episode_000000.parquet").as_uri()},
            "media": {VIEW: {"uri": media.as_uri()}},
        },
    }
    raw = sample_spec()
    raw["action_horizon"] = horizon
    if delta:
        raw["bindings"]["source"]["action_delta"] = {
            "reference": delta,
            "action_indices": [2, 1],
            "state_indices": [0, 1],
        }
    spec = TrainingSampleSpec.from_dict(raw)
    result = encode_episode(job, spec, artifacts, prefix="library", shard_bytes=1)
    assert result["sample_count"] == frames + 1

    def expected_action(t, k):
        if not delta:
            return [k]
        reference = t if delta == "window_start_state" else k
        return [100 + k, 2 * k + 3 - (10 + 3 * reference), 30 + k - reference]

    population = (
        [expected_action(t, t + j) for t in range(frames) for j in range(min(horizon, frames - t))]
        if delta == "window_start_state"
        else [expected_action(t, t) for t in range(frames)]
    )
    assert result["statistics"]["moments"]["action"]["count"] == [len(population)] * (
        3 if delta else 1
    )
    np.testing.assert_allclose(
        result["statistics"]["moments"]["action"]["mean"], np.mean(population, axis=0)
    )
    assert len(result["files"]) == frames + 1
    index = np.frombuffer(base64.b64decode(result["index_b64"]), dtype=INDEX_FIELDS)
    decoded = []
    for row in index:
        with artifacts.local_file(result["files"][row["file_id"]]) as path:
            blob = path.read_bytes()[row["offset"] : row["offset"] + row["size"]]
            record = pickle.loads(blob)
            assert set(record) == {
                "dataset_key",
                "prompt",
                "state",
                "action",
                "view_order",
                "image_bytes",
            }
            decoded.append(record)
    for t, record in enumerate(decoded):
        anchor = min(t, frames - 1)
        assert record["state"] == ([anchor, 10 + 3 * anchor] if delta else [anchor])
        assert record["action"] == [
            expected_action(anchor, min(t + j, frames - 1)) for j in range(horizon)
        ]
        assert record["prompt"] == ("last" if t >= frames - 1 else "first")
        assert isinstance(record["image_bytes"], dict)
    assert decoded[-1] == decoded[-2]
    with av.open(str(media)) as container:
        frame = next(container.decode(video=0))
        expected = io.BytesIO()
        frame.to_image().resize((8, 8), Image.Resampling.BICUBIC).save(
            expected, format="JPEG", quality=95
        )
        assert decoded[0]["image_bytes"][VIEW] == expected.getvalue()
    with pytest.raises(ValueError, match="sample payload frame count differs"):
        job["row"]["frame_count"] += 1
        encode_episode(job, spec, artifacts, prefix="bad", shard_bytes=1000)


def make_full_recipe(tmp_path):
    components = [{"name": "joint", "unit": "test_only"}]
    recipe = {
        "recipe": {"name": "sample_test", "schema_version": "1.0"},
        "govern": {},
        "mixes": {"full": {"sources": []}},
        "training": {"train": sample_spec()},
    }
    for source in ("arms", "mobile"):
        root = tmp_path / "inputs" / source
        write_sample_dataset(root)
        recipe["govern"][source] = {
            "reader": {"type": "lerobot", "paths": [str(root)]},
            "pipeline": [
                {
                    "action_transform": {
                        "fields": {
                            role: {
                                "inputs": [{"field": field, "indices": [0]}],
                                "components": components,
                            }
                            for role, field in (
                                ("action", "action"),
                                ("state", "observation.state"),
                            )
                        }
                    }
                }
            ],
            "materialization": {"source_passthrough": "all"},
            "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
        }
        recipe["mixes"]["full"]["sources"].append(
            {"use": source, "weight": 0.7 if source == "arms" else 0.3}
        )
    recipe["training"]["train"]["bindings"] = {
        s: {
            "state": "roboflywheel.state",
            "action": "roboflywheel.action",
            "views": [VIEW],
        }
        for s in recipe["govern"]
    }
    from tests.deployment_fixtures import deployment_document

    deployment = deployment_document(tmp_path / "runs", source=str(tmp_path / "inputs"))
    deployment["storage"]["training"] = {"shard_size_mib": 1}
    deployment["runtime"]["evidence"] = {"enabled": False}
    recipe_path, deployment_path = tmp_path / "recipe.yaml", tmp_path / "deployment.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe))
    deployment_path.write_text(yaml.safe_dump(deployment))
    return recipe_path, deployment_path, recipe


def test_samples_static_contract_and_selectors(tmp_path):
    _, _, raw = make_full_recipe(tmp_path)
    recipe = Recipe.from_dict(raw)
    assert Recipe.from_dict(recipe.to_dict()) == recipe
    assert recipe.select(["training"]) == ()
    assert recipe.select_mixes(["training"]) == ()
    assert len(recipe.select_training(["training.train"])) == 1
    for retired in ("sample", "sample.train", "samples"):
        with pytest.raises(ConfigurationError, match="unknown or unsupported"):
            recipe.select([retired])
    raw["training"]["train"]["use"] = "absent"
    with pytest.raises(ConfigurationError, match="unknown Mix"):
        Recipe.from_dict(raw)
    raw["training"]["train"]["use"] = "full"
    raw["training"]["train"]["bindings"]["arms"]["normalization"] = {}
    with pytest.raises(ConfigurationError, match="unknown fields"):
        Recipe.from_dict(raw)


def test_weighted_sampling_is_per_source_and_reproducible():
    sources = [{"source_id": "a", "weight": "0.7"}, {"source_id": "b", "weight": "0.3"}]
    draws = list(draw_samples(sources, {"a": 1, "b": 100}, count=10000, seed=42))
    assert 6800 < sum(x == "a" for x, _ in draws) < 7200
    assert draws[:10] == list(draw_samples(sources, {"a": 1, "b": 100}, count=10, seed=42))


def test_scalar_gripper_is_explicit_single_component():
    from tests.unit.govern.stages.operators.test_transforms import components, episode

    from recipe.common.core.errors import EpisodeDataError
    from recipe.govern.stages.operators.action_transform import ActionTransformOperator

    item = episode([[1], [2]])
    item.fields["gripper"] = [0.25, 0.75]
    configuration = {
        "action": {
            "inputs": [{"field": "action", "indices": [0]}, {"field": "gripper", "indices": [0]}],
            "components": components(2),
        }
    }
    ActionTransformOperator(fields=configuration).process_episode(item)
    assert item.fields["roboflywheel.action"] == [[1, 0.25], [2, 0.75]]
    configuration["action"]["inputs"][1]["indices"] = [1]
    with pytest.raises(EpisodeDataError):
        ActionTransformOperator(fields=configuration).process_episode(item)


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_episode_checkpoint_recovery_and_library_corruption(tmp_path, monkeypatch, backend):
    from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
    from recipe.common.checkpoint.records import CompletionCommit, CompletionIdentity
    from recipe.common.core.contracts import canonical_bytes, digest
    from recipe.training.sample_library import finalize_library, validate_library
    from recipe.training.sample_runtime import recovered_episode

    root = tmp_path / "input"
    write_sample_dataset(root, count=1, frames=3)
    output = (
        PosixArtifactStore(tmp_path / "output", create=True, scope=StorageScope.CLUSTER_SHARED)
        if backend == "posix"
        else ObjectArtifactStore("oss://test/sample", transport=FakeOssTransport())
    )
    stores = StoreSet(
        {"inputs": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED), "output": output}
    )
    artifacts = TrainingArtifacts(stores, "output", tmp_path / "scratch")
    fields = {
        f: {"components": [{"name": "joint", "unit": "test_only"}], "transform_digest": "native"}
        for f in ("action", "observation.state")
    }
    job = {
        "ordinal": 0,
        "row": {
            "source_id": "source",
            "episode_uid": "episode-0",
            "dataset_id": "dataset-0",
            "frame_count": 3,
            "episode_key": "0",
            "dataset_ordinal": 0,
            "source_order": 0,
        },
        "dataset": {
            "metadata": [{"uri": (root / "meta/tasks.jsonl").as_uri()}],
            "info": {"total_episodes": 1, "total_frames": 3},
            "fields": fields,
        },
        "files": {
            "data": {"uri": (root / "data/chunk-000/episode_000000.parquet").as_uri()},
            "media": {
                VIEW: {"uri": (root / f"videos/chunk-000/{VIEW}/episode_000000.mp4").as_uri()}
            },
        },
    }
    spec = TrainingSampleSpec.from_dict(sample_spec())
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_bytes(canonical_bytes(job) + b"\n")
    identity = CompletionIdentity.from_hex(
        plan_fingerprint=digest("plan"), source_fingerprint=digest("source")
    )
    with LmdbCompletionStore(tmp_path / "checkpoint", run_id="test") as checkpoint:
        assert recovered_episode(checkpoint, job, identity, artifacts) is None
        with pytest.raises(ValueError, match="completion is missing"):
            finalize_library(jobs, checkpoint, identity, artifacts, spec, "source", "lib", 1, 3, {})
        result = encode_episode(job, spec, artifacts, prefix="lib", shard_bytes=100000)
        checkpoint.put_commits(
            (
                CompletionCommit(
                    episode_uid="episode-0",
                    dataset_id="dataset-0",
                    artifacts=(),
                    governance_row_digest=bytes.fromhex(digest(result)),
                    restore_payload=result,
                ),
            ),
            identity=identity,
        )
    with LmdbCompletionStore(tmp_path / "checkpoint", run_id="test") as checkpoint:
        assert recovered_episode(checkpoint, job, identity, artifacts) == result
        payload = finalize_library(
            jobs, checkpoint, identity, artifacts, spec, "source", "lib", 1, 3, {}
        )
        receipt = {"schema_version": "1", **payload}
        receipt["receipt_digest"] = digest(receipt)
        validate_library(receipt, artifacts)
        assert artifacts.load_key("lib/receipt.json") is None
        artifacts.commit_receipt("lib/receipt.json", payload)
        # Timestamp and bytes remain fixed across finalization retries.
        again = finalize_library(
            jobs, checkpoint, identity, artifacts, spec, "source", "lib", 1, 3, {}
        )
        assert again == payload
        from tests.training_fixtures import v2_sample_library

        from recipe.training.sample_republish import republish_library

        v2 = v2_sample_library(artifacts, receipt, "v2")
        validate_library(v2, artifacts)
        from recipe.training.sample_consume import SampleLibraryReader

        for version, library in ((2, v2), (3, receipt)):
            source = {
                "library": artifacts.commit_json(f"reader-v{version}/receipt.json", library),
                "stats": library["stats"],
            }
            with SampleLibraryReader(source, artifacts) as reader:
                assert reader.stats["_meta"]["schema_version"] == version
                assert reader.read_record(1)["action"] == [[1.0], [2.0], [2.0], [2.0], [2.0]]
            mismatched = artifacts.commit_receipt(
                f"mismatched-v{version}/receipt.json",
                {**library, "sample_contract": 3 if version == 2 else 2},
            )
            source["library"] = artifacts.commit_json(
                f"mismatched-v{version}/receipt.json", mismatched
            )
            with pytest.raises(ValueError, match="contract differs"):
                SampleLibraryReader(source, artifacts)
        if backend == "oss":
            return
        modern = artifacts.read_json(v2["manifest"])
        legacy = dict(modern)
        legacy["library_schema"] = 2
        legacy["fingerprint"] = legacy.pop("library_digest")
        legacy.pop("created_at")
        legacy.pop("curator_library_schema")
        legacy_payload = {
            **v2,
            "manifest": artifacts.commit_json("legacy/manifest.json", legacy),
        }
        legacy_receipt = artifacts.commit_receipt("legacy/receipt.json", legacy_payload)
        legacy_ref = artifacts.commit_json("legacy/receipt.json", legacy_receipt)
        copy_committed = output.copy_committed
        copied = 0

        def interrupted_copy(*args, **kwargs):
            nonlocal copied
            copied += 1
            if copied == 2:
                raise RuntimeError("injected publication interruption")
            return copy_committed(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(output, "copy_committed", interrupted_copy)
            with pytest.raises(RuntimeError, match="publication interruption"):
                republish_library(artifacts, legacy_ref, modern["fingerprint"])
        assert not list((tmp_path / "output/roboflywheel").rglob("receipt.json"))
        revised_ref = republish_library(artifacts, legacy_ref, modern["fingerprint"])
        assert republish_library(artifacts, legacy_ref, modern["fingerprint"]) == revised_ref
        revised = artifacts.read_json(revised_ref)
        validate_library(revised, artifacts)
        assert revised["identity"] == v2["identity"]
        for key in ("stats", "index", "episodes", "files"):
            assert revised[key]["sha256"] == v2[key]["sha256"]
        before = list(artifacts.iter_rows(receipt["file_catalog"]))
        after = list(artifacts.iter_rows(revised["file_catalog"]))
        assert [json.loads(r["ref_json"])["sha256"] for r in before] == [
            json.loads(r["ref_json"])["sha256"] for r in after
        ]
        assert artifacts.read_json(legacy_receipt["manifest"]) == legacy
        damaged_ref = artifacts.commit_json("legacy-damaged/receipt.json", legacy_receipt)
        signed_before = set((tmp_path / "output/roboflywheel").rglob("receipt.json"))

        def corrupt_copy(*args, **kwargs):
            ref = copy_committed(*args, **kwargs)
            if ref.location.uri.endswith(".bin"):
                Path(ref.location.uri.removeprefix("file://")).write_bytes(b"damaged copied bytes")
            return ref

        with monkeypatch.context() as patch:
            patch.setattr(output, "copy_committed", corrupt_copy)
            with pytest.raises(ValueError, match="identity invalid"):
                republish_library(artifacts, damaged_ref, modern["fingerprint"])
        assert set((tmp_path / "output/roboflywheel").rglob("receipt.json")) == signed_before

        # Re-sign a corrupt index so the structural checks, rather than SHA alone, reject it.
        index_path = tmp_path / "output/lib/index.npy"
        valid_index = np.load(index_path, allow_pickle=False)
        for label, field, value, message in (
            ("zero-size", "size", 0, "offset/size"),
            ("gap", "offset", 1, "offset/size"),
            ("overflow", "offset", 2**64 - 1, "offset/size"),
            ("missing-file", "file_id", 1, "shard coverage"),
        ):
            corrupt_index = valid_index.copy()
            corrupt_index[1][field] = value
            path = tmp_path / f"{label}.npy"
            np.save(path, corrupt_index)
            damaged = {**receipt, "index": artifacts.commit_file(f"damaged/{label}.npy", path)}
            damaged.pop("receipt_digest")
            damaged["receipt_digest"] = digest(damaged)
            with pytest.raises(ValueError, match=message):
                validate_library(damaged, artifacts)

        stats_path = tmp_path / "output/lib/stats.json"
        saved_stats = stats_path.read_bytes()
        stats_path.write_bytes(b"corrupt statistics")
        with pytest.raises(ValueError, match="identity invalid"):
            validate_library(receipt, artifacts)
        stats_path.write_bytes(saved_stats)
        stats_path.unlink()
        with pytest.raises(ValueError, match="identity invalid"):
            validate_library(receipt, artifacts)
        stats_path.write_bytes(saved_stats)
        old = {**receipt, "sample_contract": 1}
        old.pop("receipt_digest")
        old["receipt_digest"] = digest(old)
        with pytest.raises(ValueError, match="unsupported sample contract"):
            validate_library(old, artifacts)
        (tmp_path / "output/lib/data_00000000_000.bin").write_bytes(b"damaged")
        with pytest.raises(ValueError, match="identity invalid"):
            recovered_episode(checkpoint, job, identity, artifacts)
        with pytest.raises(ValueError, match="identity invalid"):
            validate_library(receipt, artifacts)


def test_sample_publication_claim_fences_concurrent_owner(tmp_path):
    from recipe.common.storage.artifacts import exclusive_claim

    store = PosixArtifactStore(tmp_path / "output", create=True, scope=StorageScope.CLUSTER_SHARED)
    with exclusive_claim(store, "claim.json", "same-input") as owned:
        with (
            pytest.raises(ValueError, match="already active"),
            exclusive_claim(store, "claim.json", "same-input"),
        ):
            pytest.fail("concurrent claim accepted")
        owned()
    with exclusive_claim(store, "claim.json", "same-input") as owned:
        owned()


@pytest.mark.parametrize("fault", ["missing_view", "nonfinite", "dimension", "timestamps"])
def test_invalid_sample_input_does_not_publish_success(tmp_path, fault):
    root = tmp_path / "inputs"
    write_sample_dataset(root, count=1)
    path = root / "data/chunk-000/episode_000000.parquet"
    table = pq.read_table(path)
    if fault in {"nonfinite", "dimension"}:
        values = [[float("nan")], [1.0], [2.0]] if fault == "nonfinite" else [[1.0, 2.0]] * 3
        table = table.set_column(table.schema.get_field_index("action"), "action", pa.array(values))
    if fault == "timestamps":
        table = table.set_column(
            table.schema.get_field_index("timestamp"), "timestamp", pa.array([0.1, 0.0, 0.2])
        )
    pq.write_table(table, path)
    output = tmp_path / "output"
    artifacts = TrainingArtifacts(
        StoreSet(
            {
                "inputs": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED),
                "output": PosixArtifactStore(
                    output, create=True, scope=StorageScope.CLUSTER_SHARED
                ),
            }
        ),
        "output",
        tmp_path / "scratch",
    )
    job = {
        "ordinal": 0,
        "row": {
            "source_id": "source",
            "episode_uid": "bad-episode",
            "dataset_id": "dataset",
            "frame_count": 3,
        },
        "dataset": {
            "metadata": [{"uri": (root / "meta/tasks.jsonl").as_uri()}],
            "fields": {f: {"components": [{}]} for f in ("action", "observation.state")},
        },
        "files": {
            "data": {"uri": path.as_uri()},
            "media": {}
            if fault == "missing_view"
            else {VIEW: {"uri": (root / f"videos/chunk-000/{VIEW}/episode_000000.mp4").as_uri()}},
        },
    }
    with pytest.raises(
        ValueError, match="required view missing|invalid action|invalid sample timestamps"
    ):
        encode_episode(
            job,
            TrainingSampleSpec.from_dict(sample_spec()),
            artifacts,
            prefix="bad",
            shard_bytes=4096,
        )
    assert not list(output.rglob("*.bin"))
    assert not list(output.rglob("receipt.json"))
