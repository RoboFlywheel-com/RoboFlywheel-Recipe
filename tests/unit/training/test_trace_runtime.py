from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from tests.unit.training.test_trace import FakeTraceBackend, fake_runtime, make_trace_delivery

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import ArtifactRef
from recipe.deployment.worker import WorkerOperatorResources
from recipe.govern.govern_artifacts import index_schema
from recipe.mix.selection import episode_key, manifest_schema
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_library import freeze_jobs, freeze_mix_jobs
from recipe.training.trace_runtime import build_trace_library


@pytest.fixture
def cleanup_case(tmp_path, monkeypatch, request):
    import recipe.training.trace_backend as backend
    import recipe.training.trace_runtime as runtime

    _, delivery, artifacts = make_trace_delivery(
        tmp_path, backend=getattr(request, "param", "posix")
    )
    source = delivery["sources"][0]
    spec = TrainingSampleSpec.from_dict(delivery["config"])
    job = json.loads((tmp_path / (source["source_id"] + ".jsonl")).read_text())
    jobs = [deepcopy(job), deepcopy(job)]
    for i, item in enumerate(jobs):
        item["ordinal"] = i
        item["row"]["episode_uid"] = f"episode-{i}"

    def freeze(path, *_):
        path.write_bytes(b"".join(canonical_bytes(j) + b"\n" for j in jobs))
        return digest(jobs), len(jobs), sum(j["row"]["frame_count"] for j in jobs)

    resources = WorkerOperatorResources(
        SimpleNamespace(thaw=lambda: SimpleNamespace(track4world=fake_runtime())), None
    )
    driver = SimpleNamespace(
        source_resources={source["source_id"]: resources},
        target_identity=lambda: {"test": "cleanup"},
        stores=artifacts.stores,
        route=SimpleNamespace(store="output", shard_size_mib=1),
        checkpoint_root=tmp_path / "trace-checkpoint",
        checkpoint_map_size=2**25,
        environment={},
    )
    calls = []

    def execute(pipeline, tasks, **kwargs):
        stage = pipeline.stages[0]
        stage.setup()
        for task in tasks:
            calls.append(task.task_id)
            kwargs["commit"](stage.process(task))

    monkeypatch.setattr(runtime, "freeze_jobs", freeze)
    monkeypatch.setattr(runtime, "sample_execution_context", lambda *a: nullcontext(None))
    monkeypatch.setattr(runtime, "execute_sample_pipeline", execute)
    monkeypatch.setattr(WorkerOperatorResources, "source_stores", lambda _: artifacts.stores)
    monkeypatch.setattr(backend, "Track4WorldBackend", lambda _: FakeTraceBackend())
    yield SimpleNamespace(
        build=lambda: build_trace_library(driver, source, spec, {}, artifacts),
        artifacts=artifacts,
        calls=calls,
        driver=driver,
        library_root=tmp_path / "store/roboflywheel/training_samples/trace_libraries",
    )
    artifacts.stores.close()


@pytest.mark.parametrize("delete_before_failure", [False, True])
def test_receipt_reuse_resumes_cleanup_without_inference(
    cleanup_case, monkeypatch, delete_before_failure
):
    case = cleanup_case
    store_type = type(case.artifacts.store)
    remove = store_type.remove
    removed = []

    def interrupted(store, ref, *, reason):
        if len(removed) == 1:
            if delete_before_failure:
                remove(store, ref, reason=reason)
            raise RuntimeError("cleanup interrupted")
        remove(store, ref, reason=reason)
        removed.append(ref)

    with monkeypatch.context() as failure:
        failure.setattr(store_type, "remove", interrupted)
        with pytest.raises(RuntimeError, match="cleanup interrupted"):
            case.build()
    receipts = list(case.library_root.glob("*/receipt.json"))
    assert len(receipts) == 1
    published = receipts[0].read_bytes()
    assert len(list(case.library_root.glob("*/staging/**/*.parquet"))) == (
        0 if delete_before_failure else 1
    )
    ref, reused = case.build()
    assert reused and not list(case.library_root.glob("*/staging/**/*.parquet"))
    assert receipts[0].read_bytes() == published
    again, reused = case.build()
    assert reused and again == ref and case.calls == ["episode-0", "episode-1"]


def test_receipt_reuse_without_local_checkpoint(cleanup_case):
    case = cleanup_case
    ref, reused = case.build()
    assert not reused
    case.driver.checkpoint_root = case.driver.checkpoint_root.with_name("empty-checkpoint")
    again, reused = case.build()
    assert reused and again == ref and len(case.calls) == 2


@pytest.mark.parametrize("cleanup_case", ["oss"], indirect=True)
def test_oss_receipt_reuse_never_attempts_cleanup(cleanup_case, monkeypatch):
    case = cleanup_case

    def forbidden(*args, **kwargs):
        pytest.fail("OSS cleanup must respect the Store deletion policy")

    monkeypatch.setattr(type(case.artifacts.store), "remove", forbidden)
    ref, reused = case.build()
    assert not reused
    again, reused = case.build()
    assert reused and again == ref and len(case.calls) == 2


def test_damaged_final_shard_prevents_cleanup_resume(cleanup_case, monkeypatch):
    from recipe.common.storage import StorageError

    case = cleanup_case

    def interrupted(*args, **kwargs):
        raise RuntimeError("cleanup interrupted")

    with monkeypatch.context() as failure:
        failure.setattr(type(case.artifacts.store), "remove", interrupted)
        with pytest.raises(RuntimeError, match="cleanup interrupted"):
            case.build()
    staging = list(case.library_root.glob("*/staging/**/*.parquet"))
    assert len(staging) == 2
    final = next(case.library_root.glob("*/data/*.parquet"))
    final.write_bytes(b"damaged")
    with pytest.raises((StorageError, ValueError)):
        case.build()
    assert all(path.exists() for path in staging) and len(case.calls) == 2


@pytest.mark.parametrize("tamper", ["digest", "namespace"])
def test_cleanup_rejects_damaged_or_foreign_completion(cleanup_case, monkeypatch, tamper):
    from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore

    case = cleanup_case
    case.build()
    lookup = LmdbCompletionStore.lookup_many
    foreign = case.artifacts.commit_json("other-library/keep.json", {"keep": True})

    def altered(store, *args, **kwargs):
        found = lookup(store, *args, **kwargs)[0]
        payload = deepcopy(found.restore_payload)
        payload["files"] = [foreign]
        record = found.record
        if tamper == "namespace":
            record = replace(
                record, governance_row_digest=bytes.fromhex(digest(payload)), commit_digest=b""
            )
        return (replace(found, record=record, restore_payload=payload),)

    monkeypatch.setattr(LmdbCompletionStore, "lookup_many", altered)
    with pytest.raises(ValueError, match="damaged|outside its Episode staging namespace"):
        case.build()
    assert case.artifacts.read_json(foreign) == {"keep": True}
    assert len(case.calls) == 2


@pytest.mark.parametrize("backend_kind", ["posix", "oss"])
def test_episode_resume_independent_reuse_and_identity_invalidation(
    tmp_path, monkeypatch, backend_kind
):
    import recipe.training.trace_backend as backend
    import recipe.training.trace_runtime as runtime

    _, delivery, artifacts = make_trace_delivery(tmp_path, backend=backend_kind)
    source = delivery["sources"][0]
    spec = TrainingSampleSpec.from_dict(delivery["config"])
    job = json.loads((tmp_path / (source["source_id"] + ".jsonl")).read_text())
    jobs = [deepcopy(job), deepcopy(job)]
    for i, item in enumerate(jobs):
        item["ordinal"] = i
        item["row"]["episode_uid"] = f"episode-{i}"
    calls = []

    def freeze(path, mix, source, spec, artifacts):
        path.write_bytes(b"".join(canonical_bytes(j) + b"\n" for j in jobs))
        return digest(jobs), len(jobs), sum(j["row"]["frame_count"] for j in jobs)

    deployment = SimpleNamespace(track4world=fake_runtime())
    resources = WorkerOperatorResources(SimpleNamespace(thaw=lambda: deployment), None)
    driver = SimpleNamespace(
        source_resources={source["source_id"]: resources},
        target_identity=lambda: {"test": "fixture"},
        stores=artifacts.stores,
        route=SimpleNamespace(store="output", shard_size_mib=1),
        checkpoint_root=tmp_path / "trace-checkpoint",
        checkpoint_map_size=2**25,
        environment={},
    )
    monkeypatch.setattr(runtime, "freeze_jobs", freeze)
    monkeypatch.setattr(runtime, "sample_execution_context", lambda *a: nullcontext(None))
    monkeypatch.setattr(WorkerOperatorResources, "source_stores", lambda _: artifacts.stores)
    monkeypatch.setattr(backend, "Track4WorldBackend", lambda _: FakeTraceBackend())
    interrupt = True

    def execute(pipeline, tasks, **kwargs):
        stage = pipeline.stages[0]
        assert stage.resources.gpus == 1 and stage.fusion_barrier
        stage.setup()
        for task in tasks:
            if interrupt and task.task_id == "episode-1":
                raise RuntimeError("interrupted")
            calls.append(task.task_id)
            kwargs["commit"](stage.process(task))

    monkeypatch.setattr(runtime, "execute_sample_pipeline", execute)
    with pytest.raises(RuntimeError, match="interrupted"):
        build_trace_library(driver, source, spec, {}, artifacts)
    assert calls == ["episode-0"]
    interrupt = False
    ref, reused = build_trace_library(driver, source, spec, {}, artifacts)
    assert not reused and calls == ["episode-0", "episode-1"]
    trace = artifacts.read_json(ref)
    assert trace["frame_count"] == 6 and len(trace["shards"]) == 1
    assert all(
        "/data/" in ArtifactRef.from_dict(shard["artifact"]).location.uri
        for shard in trace["shards"]
    )
    if backend_kind == "posix":
        staging = (
            tmp_path
            / "store/roboflywheel/training_samples/trace_libraries"
            / trace["identity"]
            / "staging"
        )
        assert not list(staging.rglob("*.parquet"))
    # Receipt-first recovery also works when the Store prohibits staging cleanup.
    again, reused = build_trace_library(
        driver,
        {**source, "weight": "0.01"},
        replace(spec, image_size=128, action_horizon=10, jpeg_quality=80),
        {},
        artifacts,
    )
    assert reused and again == ref and len(calls) == 2
    deployment.track4world = replace(
        fake_runtime(), identity={**fake_runtime().identity, "weights_sha256": "2" * 64}
    )
    changed, reused = build_trace_library(driver, source, spec, {}, artifacts)
    assert not reused and changed != ref and len(calls) == 4
    jobs[0]["row"]["episode_uid"] = "new-episode"
    changed_input, reused = build_trace_library(driver, source, spec, {}, artifacts)
    assert not reused and changed_input != changed and len(calls) == 6


def test_required_view_failure_does_not_publish_completion(tmp_path):
    from recipe.training.trace_runtime import encode_trace_episode

    _, delivery, artifacts = make_trace_delivery(tmp_path)
    job = json.loads((tmp_path / (delivery["sources"][0]["source_id"] + ".jsonl")).read_text())
    with pytest.raises(ValueError, match="trace view missing"):
        encode_trace_episode(
            job, "missing", FakeTraceBackend(), artifacts, prefix="bad", shard_bytes=1
        )


def test_identical_input_under_different_sources_does_not_reuse_wrong_owner(tmp_path, monkeypatch):
    import recipe.training.trace_backend as backend
    import recipe.training.trace_runtime as runtime

    _, delivery, artifacts = make_trace_delivery(tmp_path)
    original = delivery["sources"][0]["source_id"]
    job = json.loads((tmp_path / (original + ".jsonl")).read_text())
    job["dataset"]["dataset_id"] = job["row"]["dataset_id"]
    index = artifacts.write_rows(
        "aliases/index",
        [{**job["row"], "files_json": canonical_bytes(job["files"]).decode()}],
        index_schema(),
    )
    descriptor = artifacts.commit_json(
        "aliases/data.json", {"datasets": [job["dataset"]], "index": index}
    )
    selection = hashlib.sha256(canonical_bytes(episode_key(job["row"]))).hexdigest()
    rows, sources = [], []
    for ordinal, name in enumerate(("alias_a", "alias_b")):
        rows.append(
            {
                **job["row"],
                "source_id": name,
                "source_ordinal": ordinal,
                "data_path": job["files"]["data"]["uri"],
                "read_descriptor_id": descriptor["sha256"],
            }
        )
        sources.append(
            {
                "source_id": name,
                "source_ordinal": ordinal,
                "data_descriptor": descriptor,
                "episode_count": 1,
                "frame_count": job["row"]["frame_count"],
                "selection_digest": selection,
            }
        )
    mix = {"manifest": artifacts.write_rows("aliases/manifest", rows, manifest_schema())}
    config = deepcopy(delivery["config"])
    config["bindings"] = {
        name: {**config["bindings"][original], "dataset_key": name}
        for name in ("alias_a", "alias_b")
    }
    spec = TrainingSampleSpec.from_dict(config)
    fingerprints = [
        freeze_jobs(tmp_path / (s["source_id"] + ".jsonl"), mix, s, spec, artifacts)[0]
        for s in sources
    ]
    assert fingerprints[0] == fingerprints[1]
    mix["sources"] = sources
    manifest_visits = []
    iter_rows = artifacts.iter_rows

    def count_manifest(refs):
        if refs == mix["manifest"]:
            manifest_visits.append(1)
        yield from iter_rows(refs)

    monkeypatch.setattr(artifacts, "iter_rows", count_manifest)
    plans = freeze_mix_jobs(tmp_path / "plans", mix, spec, artifacts)
    for i, (name, plan) in enumerate(plans.items()):
        assert (plan.fingerprint, plan.episodes, plan.frames) == (
            fingerprints[i],
            1,
            job["row"]["frame_count"],
        )
        assert plan.path.read_bytes() == (tmp_path / (name + ".jsonl")).read_bytes()
    resources = WorkerOperatorResources(
        SimpleNamespace(thaw=lambda: SimpleNamespace(track4world=fake_runtime())), None
    )
    driver = SimpleNamespace(
        source_resources={s["source_id"]: resources for s in sources},
        target_identity=lambda: {"test": "alias-identity"},
        stores=artifacts.stores,
        route=SimpleNamespace(store="output", shard_size_mib=1),
        checkpoint_root=tmp_path / "trace-checkpoint",
        checkpoint_map_size=2**25,
        environment={},
    )

    def execute(pipeline, tasks, **kwargs):
        stage = pipeline.stages[0]
        stage.setup()
        for task in tasks:
            kwargs["commit"](stage.process(task))

    monkeypatch.setattr(backend, "Track4WorldBackend", lambda _: FakeTraceBackend())
    monkeypatch.setattr(runtime, "execute_sample_pipeline", execute)
    monkeypatch.setattr(runtime, "sample_execution_context", lambda *a: nullcontext(None))
    monkeypatch.setattr(WorkerOperatorResources, "source_stores", lambda _: artifacts.stores)
    a, reused_a = build_trace_library(
        driver, sources[0], spec, mix, artifacts, frozen_jobs=plans["alias_a"]
    )
    b, reused_b = build_trace_library(
        driver, sources[1], spec, mix, artifacts, frozen_jobs=plans["alias_b"]
    )
    assert manifest_visits == [1]
    assert a != b and not reused_a and not reused_b
    assert artifacts.read_json(a)["source_id"] == "alias_a"
    assert artifacts.read_json(b)["source_id"] == "alias_b"
    again, reused = build_trace_library(
        driver, sources[1], replace(spec, image_size=128, action_horizon=10), mix, artifacts
    )
    assert reused and again == b
