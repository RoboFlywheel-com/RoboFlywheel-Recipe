from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import Episode, EpisodeRef, SourceRef
from recipe.govern.pipeline.multipass.episode_state import (
    capture_episode_baseline,
    capture_episode_state,
    restore_episode_state,
)
from recipe.govern.pipeline.multipass.task_state import TaskStateStore, task_state_identity


@pytest.mark.parametrize("version", ["task-state/v1", "task-state/v2"])
def test_old_task_state_is_rejected_without_rewriting(tmp_path, version):
    from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json

    store = _store(tmp_path)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    store.commit()
    path = store.root / descriptor.path
    table = pq.read_table(path)
    if version == "task-state/v1":
        table = table.drop(["source_media_json"])
        index = table.schema.get_field_index("schema_version")
        table = table.set_column(index, table.schema.field(index), pa.array(["1"]))
    metadata = dict(table.schema.metadata or {})
    identity = json.loads(metadata[b"recipe.task_state"])
    identity["schema_version"] = version
    metadata[b"recipe.task_state"] = json.dumps(identity).encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    raw = descriptor.to_dict()
    raw.update(
        schema_version=version,
        size_bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    path.with_suffix(".json").write_text(json.dumps(raw))
    manifest_path = store.root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.pop("manifest_digest")
    manifest["schema_version"] = version
    manifest["size_bytes"] = raw["size_bytes"]
    manifest["descriptors_digest"] = hashlib.sha256(canonical_json_bytes(raw) + b"\n").hexdigest()
    manifest_path.write_text(json.dumps({**manifest, "manifest_digest": digest_json(manifest)}))
    before = path.read_bytes(), path.with_suffix(".json").read_bytes(), manifest_path.read_bytes()
    with pytest.raises(DataInvariantError, match="unsupported Task state schema"):
        store.load("task")
    with pytest.raises(DataInvariantError, match="unsupported Task state schema"):
        store.validate()
    assert (
        path.read_bytes(),
        path.with_suffix(".json").read_bytes(),
        manifest_path.read_bytes(),
    ) == before


def test_legacy_uneven_rows_wait_for_measured_workspace_without_rewriting(tmp_path):
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    manager = TaskStateStorage(
        MultiPassStorageConfig(local_root=tmp_path), memory_budget_bytes=1_000_000
    )
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    states = [_state(index) for index in range(20)]
    states[0]["metadata_patch"]["set"]["blob"] = "x" * 20_000
    descriptor = store.write("task", task_digest="refs", states=states)
    path = store.root / descriptor.path
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"recipe.task_state_max_workspace_bytes", None)
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    descriptor_path = path.with_suffix(".json")
    raw = json.loads(descriptor_path.read_bytes())
    raw.update(size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    descriptor_path.write_text(json.dumps(raw))
    before = path.read_bytes(), descriptor_path.read_bytes()
    service = Stage2ExecutionService(
        executor=None,
        cluster_context=nullcontext(),
        run_id="legacy",
        budget_bytes=1_000_000,
        dataset_ids=(),
        max_episode_rows=1,
    )
    waiting = threading.Event()

    def workspace(minimum, preferred, dataset_id):
        if minimum > 200_000:
            waiting.set()
        return service.state_workspace(minimum, preferred, dataset_id)

    manager.bind_workspace(workspace)
    try:
        assert service.inbox.try_acquire(850_000)
        with ThreadPoolExecutor(max_workers=1) as pool:
            read = pool.submit(store.load, "task")
            assert waiting.wait(2)
            assert not read.done()
            service.release_workspace(850_000)
            assert read.result(timeout=2) == tuple(states)
        assert (path.read_bytes(), descriptor_path.read_bytes()) == before
        assert service.inbox.snapshot()["total_reserved_bytes"] == 0
    finally:
        service.close()


def test_measured_codec_requests_bound_small_tasks_and_reacquire_for_wide_rows(tmp_path):
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    manager = TaskStateStorage(
        MultiPassStorageConfig(local_root=tmp_path), memory_budget_bytes=1_000_000
    )
    service = Stage2ExecutionService(
        executor=None,
        cluster_context=nullcontext(),
        run_id="measured",
        budget_bytes=1_000_000,
        dataset_ids=(),
        max_episode_rows=1,
    )
    requested = []

    def workspace(minimum, preferred, dataset_id):
        requested.append((minimum, preferred))
        return service.state_workspace(minimum, preferred, dataset_id)

    manager.bind_workspace(workspace)
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    try:
        small = [_state(index) for index in range(3)]
        store.write("small", task_digest="refs", states=small)
        assert store.load("small") == tuple(small)
        assert max(preferred for _, preferred in requested) < 100_000
        requested.clear()
        uneven = [_state(index) for index in range(4)]
        uneven[2]["metadata_patch"]["set"]["wide"] = "x" * 20_000
        store.write("uneven", task_digest="refs", states=uneven)
        assert requested[0][0] < 10_000
        assert any(minimum > 200_000 for minimum, _ in requested)
        assert store.load("uneven") == tuple(uneven)
        assert all(minimum <= preferred <= 1_000_000 for minimum, preferred in requested)
        broken = [_state(0), {**_state(1), "invalid": True}]
        with pytest.raises(DataInvariantError, match="fields"):
            store.write("broken", task_digest="refs", states=broken)
        assert not (store.root / store._key("broken").with_suffix(".json")).exists()
        assert service.inbox.snapshot()["total_reserved_bytes"] == 0
    finally:
        service.close()


def test_small_codec_leases_can_overlap_under_one_run_budget(tmp_path):
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.stage2_service import Stage2ExecutionService
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    manager = TaskStateStorage(
        MultiPassStorageConfig(local_root=tmp_path), memory_budget_bytes=65536
    )
    service = Stage2ExecutionService(
        executor=None,
        cluster_context=nullcontext(),
        run_id="overlap",
        budget_bytes=65536,
        dataset_ids=(),
        max_episode_rows=1,
    )
    manager.bind_workspace(service.state_workspace)
    try:
        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            manager.workspace(4096, preferred_bytes=8192),
        ):

            def other():
                with manager.workspace(4096, preferred_bytes=8192):
                    return service.inbox.snapshot()["reserved_bytes"]

            assert pool.submit(other).result(timeout=1) == 16384
        assert service.inbox.snapshot()["total_reserved_bytes"] == 0
    finally:
        service.close()


def _ref(position: int) -> EpisodeRef:
    return EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot",
            dataset_uri="file:///dataset",
            episode_key=str(position),
            source_order=position,
            data_path=f"data/{position}.parquet",
        ),
        frame_count=10,
    )


def _state(position: int) -> dict:
    episode = Episode(_ref(position))
    baseline = capture_episode_baseline(episode)
    episode.metadata["business"] = {"name": f"episode-{position}", "nullable": None}
    episode.metadata["operator_results"] = {"model": {"value": [position, 0.5]}}
    episode.record_score("quality", 0.8, stage_name="quality")
    episode.record_attribute("label", "good", stage_name="quality")
    episode.add_tag("checked", stage_name="quality")
    episode.record_passed("quality")
    return capture_episode_state(episode, baseline, metadata_keys=("business",))


def _store(root: Path, **kwargs: str) -> TaskStateStore:
    return TaskStateStore(
        root, run_id="run", segment="pass1", plan_digest=kwargs.get("plan", "plan")
    )


def test_typed_task_state_roundtrip_binds_plan_and_original_positions(tmp_path: Path) -> None:
    store = _store(tmp_path)
    refs = tuple(_ref(index) for index in range(3))
    states = tuple(_state(index) for index in range(3))
    descriptor = store.write("task", task_digest=task_state_identity(refs), states=states)
    digest = store.commit()
    assert store.load("task", task_digest=task_state_identity(refs)) == states
    assert store.validate() == digest
    table = pq.read_table(tmp_path / descriptor.path)
    assert table.schema.field("scores").type.value_type.field("value").type == pa.float64()
    parquet = pq.ParquetFile(tmp_path / descriptor.path)
    assert b"ARROW:schema" not in parquet.metadata.metadata
    assert b"recipe.task_state" in parquet.schema_arrow.metadata
    assert b"recipe.task_state_max_workspace_bytes" in parquet.metadata.metadata
    assert all(
        not parquet.metadata.row_group(group).column(column).is_stats_set
        for group in range(parquet.num_row_groups)
        for column in range(parquet.metadata.num_columns)
    )
    assert "episode_uid" not in table.column_names
    assert "source_ref" not in table.column_names
    assert table.column("episode_position_in_task").to_pylist() == [0, 1, 2]
    restored = Episode(refs[2])
    restore_episode_state(restored, states[2])
    assert restored.metadata["business"]["name"] == "episode-2"
    assert restored.scores[0].value == 0.8
    with pytest.raises(DataInvariantError, match="frozen refs"):
        store.load("task", task_digest=task_state_identity(refs[:1]))
    with pytest.raises(DataInvariantError, match="identity"):
        _store(tmp_path, plan="different").load("task")


@pytest.mark.parametrize("nas_only", [False, True])
@pytest.mark.parametrize(
    "cases",
    [
        ("passed", "skipped", "filtered", "failed", "skip_remaining", "empty"),
        ("skipped", "skipped"),
        ("empty", "empty"),
    ],
    ids=["mixed", "all-skipped", "all-empty"],
)
def test_compact_state_restores_sparse_results_per_dataset(tmp_path, nas_only, cases):
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    local = tmp_path / "local"
    storage = TaskStateStorage(
        MultiPassStorageConfig(
            local_root=local,
            nas_root=tmp_path / "nas" if nas_only else None,
            local_max_bytes=1 if nas_only else None,
        )
    )
    task_digests = []
    for dataset in ("left", "right"):
        store = TaskStateStore(
            local / dataset,
            run_id="run",
            segment="pass1",
            plan_digest="plan",
            dataset_id=dataset,
            storage=storage,
        )
        episodes, states = [], []
        for position, case in enumerate(cases):
            ref = EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot",
                    dataset_uri=f"file:///{dataset}",
                    episode_key=str(position),
                    source_order=position,
                    data_path=f"data/{position}.parquet",
                ),
                frame_count=3,
            )
            episode = Episode(ref, metadata={"delete_me": "old", "dataset": dataset})
            baseline = capture_episode_baseline(episode)
            if case == "passed":
                episode.add_tag(dataset, stage_name="quality")
                episode.add_tag("unattributed")
                episode.record_score("small", 0.00000123456789, stage_name="quality")
                episode.record_attribute("large", 123456.789012345, stage_name="quality")
                episode.record_passed("quality", "completed")
                del episode.metadata["delete_me"]
                episode.metadata["custom"] = {"null": None, "typed": [1, 1.0, True]}
            elif case == "skipped":
                episode.record_skipped("quality", "when condition is false")
            elif case == "filtered":
                episode.mark_filtered("quality", "not eligible")
            elif case == "failed":
                episode.mark_failed("quality", "failed before outputs")
            elif case == "skip_remaining":
                episode.record_passed("first", "completed")
                episode.mark_remaining_skipped("quality", "stop remaining stages")
            states.append(
                capture_episode_state(episode, baseline, metadata_keys=("delete_me", "custom"))
            )
            episodes.append(episode)
        task_digest = task_state_identity(tuple(episode.ref for episode in episodes))
        task_digests.append(task_digest)
        descriptor = store.write("same-task-name", task_digest=task_digest, states=states)
        manifest = store.commit()
        assert store.validate() == manifest
        loaded = store.load("same-task-name", task_digest=task_digest)
        assert loaded == tuple(states)
        if nas_only:
            assert not (store.root / descriptor.path).exists()
        for original, state in zip(episodes, loaded, strict=True):
            restored = Episode(original.ref, metadata={"delete_me": "old", "dataset": dataset})
            restore_episode_state(restored, state)
            restore_episode_state(restored, state)
            for name in (
                "tags",
                "tag_records",
                "governance",
                "activity",
                "skip_remaining_stage",
            ):
                assert getattr(restored, name) == getattr(original, name)
            if original.scores:
                assert restored.scores[0].value == 0.00000123457
                assert restored.attributes[0].value == 123456.789012
                assert original.scores[0].value == 0.00000123456789
                assert original.attributes[0].value == 123456.789012345
            else:
                assert restored.scores == restored.attributes == []
            for key in ("delete_me", "custom", "dataset"):
                assert (key in restored.metadata) == (key in original.metadata)
                assert restored.metadata.get(key) == original.metadata.get(key)
    assert task_digests[0] != task_digests[1]


def test_reordered_physical_rows_keep_original_task_positions(tmp_path: Path) -> None:
    store = _store(tmp_path)
    states = tuple(_state(index) for index in range(3))
    descriptor = store.write("task", task_digest="refs", states=states)
    path = tmp_path / descriptor.path
    table = pq.read_table(path).take(pa.array([2, 0, 1]))
    pq.write_table(table, path, compression="zstd")
    payload = path.read_bytes()
    descriptor_path = path.with_suffix(".json")
    raw = json.loads(descriptor_path.read_bytes())
    raw.update(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    descriptor_path.write_text(json.dumps(raw))
    assert store.load("task") == states
    assert set(dict(store.iter_terminal_states("task"))) == {0, 1, 2}
    table = table.set_column(0, "episode_position_in_task", pa.array([0, 0, 1], type=pa.int64()))
    pq.write_table(table, path)
    payload = path.read_bytes()
    raw.update(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    descriptor_path.write_text(json.dumps(raw))
    with pytest.raises(DataInvariantError, match="position"):
        store.load("task")
    with pytest.raises(DataInvariantError, match="position"):
        tuple(store.iter_terminal_states("task"))


def test_corruption_and_missing_files_are_fatal_without_mutating_manifest(tmp_path: Path) -> None:
    store = _store(tmp_path)
    descriptor = store.write("task", task_digest="refs", states=(_state(0),))
    store.commit()
    manifest = (tmp_path / "manifest.json").read_bytes()
    path = tmp_path / descriptor.path
    payload = path.read_bytes()
    path.write_bytes(payload[:-8])
    with pytest.raises(DataInvariantError, match="content"):
        store.validate()
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    path.unlink()
    with pytest.raises(DataInvariantError, match="cannot read"):
        store.load("task")


def test_manifest_detects_extra_task_without_overwriting_completion(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.write("task", task_digest="refs", states=(_state(0),))
    store.commit()
    manifest = (tmp_path / "manifest.json").read_bytes()
    store.write("extra", task_digest="refs", states=(_state(1),))
    with pytest.raises(DataInvariantError, match="cover"):
        store.validate()
    assert (tmp_path / "manifest.json").read_bytes() == manifest


def test_unknown_state_fields_are_not_silently_discarded(tmp_path: Path) -> None:
    state = {**_state(0), "forgotten_business_result": 42}
    with pytest.raises(DataInvariantError, match="fields"):
        _store(tmp_path).write("task", task_digest="refs", states=(state,))
    assert not list(tmp_path.rglob("*.parquet"))


@pytest.mark.parametrize("nas_only", [False, True])
def test_large_task_is_one_atomic_file_with_budgeted_row_groups(
    tmp_path: Path, nas_only: bool
) -> None:
    import base64
    import random

    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    payload = base64.b64encode(random.Random(7).randbytes(6 * 1024**2)).decode()
    states = tuple(_state(index) for index in range(12))
    for state in states:
        state["metadata_patch"]["set"]["business"]["payload"] = payload
    manager = TaskStateStorage(
        MultiPassStorageConfig(
            local_root=tmp_path,
            nas_root=tmp_path / "nas" if nas_only else None,
            local_max_bytes=1 if nas_only else None,
        ),
        memory_budget_bytes=128 * 1024**2,
    )
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    descriptor = store.write("large", task_digest="refs", states=states)
    assert descriptor.size_bytes > 64 * 1024**2
    assert descriptor.row_count == 12
    path = manager.payload_path(store, descriptor)
    assert path.is_relative_to(tmp_path / "nas") is nas_only
    parquet = pq.ParquetFile(path)
    assert parquet.num_row_groups == len(states)
    assert list(store.root.glob("tasks/*/*.json")) == [
        (store.root / descriptor.path).with_suffix(".json")
    ]
    assert store.load("large") == states
    assert manager._pending_local_bytes == 0


def test_state_codec_budget_is_per_batch_and_not_a_task_limit(tmp_path: Path) -> None:
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage
    from recipe.govern.pipeline.multipass.task_state import state_workspace_bytes

    states = tuple(_state(index) for index in range(20))
    budget = max(state_workspace_bytes(len(json.dumps(state).encode())) for state in states)
    manager = TaskStateStorage(
        MultiPassStorageConfig(local_root=tmp_path), memory_budget_bytes=budget
    )
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    descriptor = store.write("task", task_digest="refs", states=states)
    assert store.load("task") == states
    assert pq.ParquetFile(store.root / descriptor.path).num_row_groups == 20


def test_invalid_late_state_does_not_commit_a_partial_task(tmp_path: Path) -> None:
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    manager = TaskStateStorage(
        MultiPassStorageConfig(local_root=tmp_path), memory_budget_bytes=16_000
    )
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    states = [_state(index) for index in range(20)]
    states[-1]["unknown"] = True
    with pytest.raises(DataInvariantError, match="fields"):
        store.write("task", task_digest="refs", states=states)
    assert not list(store.root.glob("tasks/*/*.json"))
    assert not list(store.root.glob("tasks/*/*parquet*"))
    assert manager._pending_local_bytes == 0


def test_existing_task_is_reused_when_the_codec_budget_changes(tmp_path: Path) -> None:
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

    manager = TaskStateStorage(MultiPassStorageConfig(local_root=tmp_path))
    store = TaskStateStore(
        tmp_path / "state", run_id="run", segment="pass1", plan_digest="plan", storage=manager
    )
    states = tuple(_state(index) for index in range(20))
    first = store.write("task", task_digest="refs", states=states)
    manager.memory_budget_bytes = 16_000
    assert store.write("task", task_digest="refs", states=states) == first


def test_converge_matches_reordered_state_to_original_episode_positions(tmp_path):
    from dataclasses import dataclass

    from recipe.govern.pipeline.multipass.dataset_runtime import _StateAwareConverge
    from recipe.govern.pipeline.multipass.models import DecisionOutcome, DecisionRecord
    from recipe.govern.pipeline.multipass.provider import ProviderCoverage

    store = _store(tmp_path)
    states = [_state(0), _state(1)]
    states[1]["activity"] = "filtered"
    states[1]["governance"] = [{"stage_name": "filter", "outcome": "filtered", "message": None}]
    descriptor = store.write("task", task_digest="refs", states=states)
    path = tmp_path / descriptor.path
    pq.write_table(pq.read_table(path).take(pa.array([1, 0])), path, compression="zstd")
    payload = path.read_bytes()
    control = path.with_suffix(".json")
    raw = json.loads(control.read_bytes())
    raw.update(size_bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    control.write_text(json.dumps(raw))

    @dataclass(frozen=True)
    class Shard:
        logical_shard_id: str = "dataset-0-source-task"
        record_count: int = 2

    @dataclass(frozen=True)
    class Manifest:
        shards: tuple = (Shard(),)
        coverage: ProviderCoverage = ProviderCoverage(2, 2, 0)
        manifest_digest: str = "source"

    class Provider:
        manifest = Manifest()

        def iter_records(self, shard):
            for position in range(2):
                yield {
                    "dataset_id": "dataset",
                    "source_order": position,
                    "episode_uid": f"episode-{position}",
                    "evidence": {},
                }

    class Keep:
        contract = object()

        def converge(self, provider):
            for shard in provider.manifest.shards:
                for record in provider.iter_records(shard):
                    yield DecisionRecord(
                        dataset_id=record["dataset_id"],
                        source_order=record["source_order"],
                        episode_uid=record["episode_uid"],
                        decision=DecisionOutcome.KEEP,
                        reason_code="kept",
                    )

    decisions = tuple(_StateAwareConverge(Keep(), store).converge(Provider()))
    assert [(item.episode_uid, item.decision) for item in decisions] == [
        ("episode-0", DecisionOutcome.KEEP),
        ("episode-1", DecisionOutcome.DROP),
    ]


@pytest.mark.parametrize("include_media", [False, True])
def test_terminal_projection_preserves_flags_without_decoding_business_columns(
    tmp_path, monkeypatch, include_media
):
    store = _store(tmp_path)
    states = [_state(index) for index in range(5)]
    states[1]["activity"] = "filtered"
    states[1]["governance"] = [{"stage_name": "filter", "outcome": "filtered", "message": None}]
    states[2]["activity"] = "failed"
    states[2]["governance"] = [{"stage_name": "model", "outcome": "failed", "message": "bad"}]
    states[3]["skip_remaining_stage"] = "optional"
    states[4]["governance"] = []
    descriptor = store.write("task", task_digest="refs", states=states)
    path = store.root / descriptor.path
    table = pq.read_table(path).take(pa.array([4, 2, 0, 3, 1]))
    pq.write_table(table, path, row_group_size=2, write_statistics=False)
    control = path.with_suffix(".json")
    raw = json.loads(control.read_bytes())
    raw.update(size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    control.write_text(json.dumps(raw))
    decode = store._decode_batch
    observed = []

    def checked(batch, descriptor, seen, terminal_only=False):
        assert terminal_only
        assert set(batch.schema.names) == {
            "episode_position_in_task",
            "activity",
            "skip_remaining_stage",
            "governance",
            *(["source_media_json"] if include_media else []),
        }
        observed.append(batch.num_rows)
        yield from decode(batch, descriptor, seen, terminal_only)

    monkeypatch.setattr(store, "_decode_batch", checked)
    result = dict(
        store.iter_terminal_states("task", task_digest="refs", include_source_media=include_media)
    )
    assert result == {
        index: {
            **({"source_media": state["source_media"]} if include_media else {}),
            "activity": state["activity"],
            "skip_remaining_stage": state["skip_remaining_stage"],
            "governance": [{"outcome": fact["outcome"]} for fact in state["governance"]],
        }
        for index, state in enumerate(states)
    }
    assert sum(observed) == 5
    with pytest.raises(DataInvariantError, match="frozen refs"):
        tuple(store.iter_terminal_states("task", task_digest="other"))
    with path.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(DataInvariantError):
        tuple(store.iter_terminal_states("task"))
