from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import DatasetTaskPlan, EpisodeRefTask
from recipe.common.observability.status.input_data import InputDataSummary, InputRootDataSummary
from recipe.common.storage.config import TransferStorageProfile
from recipe.deployment.plan_store import PlanStoreConfig, PlanStoreScope
from recipe.govern.checkpoint.run import compute_source_fingerprint, compute_task_source_fingerprint
from recipe.govern.pipeline.planning_capacity import run_planning_preflight
from recipe.govern.pipeline.task_plan_store import TaskPlanSource, TaskPlanStore


class _TaskInput:
    def __init__(
        self,
        manifest: DatasetManifest,
        tasks: tuple[EpisodeRefTask, ...],
        dataset_operator_results: dict[str, object] | None = None,
    ) -> None:
        self.manifests = (manifest,)
        self.source_identity = "a" * 64
        self._tasks = tasks
        self._dataset_operator_results = dataset_operator_results or {}

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        assert manifest == self.manifests[0]
        yield from self._tasks

    def dataset_operator_results(self, manifest: DatasetManifest) -> dict[str, object]:
        assert manifest == self.manifests[0]
        return self._dataset_operator_results


def _input(count: int = 4) -> _TaskInput:
    manifest = DatasetManifest(
        format_name="test",
        dataset_uri="file:///task-plan",
        episode_index_uri="file:///task-plan/episodes.jsonl",
        expected_episode_count=count,
    )
    tasks = tuple(
        EpisodeRefTask.from_refs(
            (
                EpisodeRef.from_source(
                    SourceRef(
                        format_name="test",
                        dataset_uri=manifest.dataset_uri,
                        episode_key=f"episode-{index}",
                        source_order=index,
                    )
                ),
            )
        )
        for index in range(count)
    )
    return _TaskInput(manifest, tasks)


def test_task_plan_rejects_custom_uid_before_execution(tmp_path: Path) -> None:
    source = _input(1)
    original = source._tasks[0].episode_refs[0]
    source._tasks = (EpisodeRefTask.from_refs((replace(original, episode_uid="é" * 256),)),)
    with pytest.raises(DataInvariantError, match="episode_uid differs from source identity"):
        TaskPlanStore(tmp_path / "plan").prepare(source, memory_budget_bytes=0)


def test_task_plan_logical_fingerprint_ignores_segment_size_and_storage_mode(
    tmp_path: Path,
) -> None:
    source = _input()
    memory = TaskPlanStore(tmp_path / "memory", segment_max_bytes=100_000).prepare(
        source, memory_budget_bytes=0
    )
    spill_store = TaskPlanStore(tmp_path / "spill", segment_max_bytes=1)
    spill = spill_store.prepare(source, memory_budget_bytes=1)

    assert memory.mode == "memory"
    assert spill.mode == "spill"
    assert not (tmp_path / "memory").exists()
    assert len(memory.source.collection.datasets[0].segments) == 1
    assert len(spill.source.collection.datasets[0].segments) == 4
    assert memory.source.collection.plan_fingerprint == spill.source.collection.plan_fingerprint
    assert tuple(memory.source.iter_dataset_tasks(source.manifests[0])) == source._tasks
    assert tuple(spill_store.open_source().iter_dataset_tasks(source.manifests[0])) == source._tasks
    assert compute_task_source_fingerprint(memory.source) == compute_source_fingerprint(
        (DatasetTaskPlan(source.manifests[0], source._tasks),)
    )
    assert compute_task_source_fingerprint(memory.source) == compute_task_source_fingerprint(
        spill.source
    )


def test_task_plan_stores_dataset_identity_once_in_seal(tmp_path: Path) -> None:
    source = _input()
    store = TaskPlanStore(tmp_path / "plans")
    prepared = store.prepare(source, memory_budget_bytes=1)
    segment = prepared.source.collection.datasets[0].segments[0]
    task = json.loads((store.root / segment.path).read_text().splitlines()[0])

    assert "dataset_uri" not in task["episode_refs"][0]["source_ref"]
    assert "format_name" not in task["episode_refs"][0]["source_ref"]
    assert tuple(store.open_source().iter_dataset_tasks(source.manifests[0])) == source._tasks


@pytest.mark.parametrize("budget", [1, 100_000])
def test_persisted_plan_uses_existing_cache_budget_and_survives_new_driver(tmp_path, budget):
    source = _input()
    store = TaskPlanStore(tmp_path / "plan", segment_max_bytes=1)
    prepared = store.prepare(source, memory_budget_bytes=budget, persist=True)
    assert prepared.mode == ("spill" if budget == 1 else "memory")
    assert prepared.source.persisted_root == store.root
    assert (store.root / "collection.v3.seal.json").is_file()
    reopened = TaskPlanStore(store.root).open_source()
    assert reopened.collection.plan_fingerprint == prepared.source.collection.plan_fingerprint
    assert tuple(reopened.iter_dataset_tasks(source.manifests[0])) == source._tasks


def test_dataset_views_retain_durable_collection_binding(tmp_path: Path) -> None:
    inputs = _input()
    memory = TaskPlanStore(tmp_path / "memory").prepare(inputs, memory_budget_bytes=0).source
    store = TaskPlanStore(tmp_path / "persisted")
    persisted = store.prepare(inputs, memory_budget_bytes=0, force_spill=True).source
    for source, expected_root in ((memory, None), (persisted, store.root)):
        view = source.select_dataset(inputs.manifests[0].dataset_id)
        nested = view.select_dataset(inputs.manifests[0].dataset_id)
        assert (
            source.persisted_root == view.persisted_root == nested.persisted_root == expected_root
        )
        assert source.full_plan_fingerprint == nested.full_plan_fingerprint
        assert nested.collection.plan_fingerprint != source.full_plan_fingerprint


def test_input_duration_summary_survives_spill_without_changing_plan_identity(
    tmp_path: Path,
) -> None:
    source = _input()
    memory = TaskPlanStore(tmp_path / "memory").prepare(source, memory_budget_bytes=0)
    summary = InputDataSummary((InputRootDataSummary("file:///task-plan", 1, 4, 12.5),))
    source.input_data_summary = summary
    store = TaskPlanStore(tmp_path / "spill")
    spill = store.prepare(source, memory_budget_bytes=1)
    reopened = store.open_source(validate_records=False)

    assert reopened.collection.input_data_summary == summary
    assert reopened.collection.plan_fingerprint == memory.source.collection.plan_fingerprint
    assert spill.source.collection.input_data_summary == summary
    assert tuple(reopened.iter_dataset_tasks(source.manifests[0])) == source._tasks
    assert "input_data" not in memory.source.collection.to_dict()


def test_task_plan_rejects_corrupt_segment_before_execution(tmp_path: Path) -> None:
    source = _input()
    store = TaskPlanStore(tmp_path / "plans", segment_max_bytes=1)
    prepared = store.prepare(source, memory_budget_bytes=1)
    segment = prepared.source.collection.datasets[0].segments[0]
    path = store.root / segment.path
    path.write_bytes(path.read_bytes() + b"corrupt")

    with pytest.raises(DataInvariantError, match="segment checksum"):
        store.open_source()


def test_partial_task_iteration_validates_entire_unopened_plan_first(tmp_path: Path) -> None:
    source = _input()
    store = TaskPlanStore(tmp_path / "plans", segment_max_bytes=1)
    prepared = store.prepare(source, memory_budget_bytes=1)
    last_segment = prepared.source.collection.datasets[0].segments[-1]
    path = store.root / last_segment.path
    path.write_bytes(path.read_bytes() + b"corrupt")
    unopened = TaskPlanSource(prepared.source.collection, None, store.root)

    with pytest.raises(DataInvariantError, match="segment checksum"):
        next(unopened.iter_dataset_tasks(source.manifests[0]))


def test_recovery_opens_sealed_plan_without_rebuilding_episode_objects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.pipeline import task_plan_store

    original = _input()
    store = TaskPlanStore(tmp_path / "plan", segment_max_bytes=1)
    store.prepare(original, memory_budget_bytes=1)
    real_decode = task_plan_store._task_from_dict

    def reject_decode(*args, **kwargs):
        raise AssertionError("recovery integrity check must not rebuild EpisodeRef objects")

    monkeypatch.setattr(task_plan_store, "_task_from_dict", reject_decode)
    opened = store.open_source(validate_records=False)
    locations = list(opened.iter_task_locations(original.manifests[0]))
    assert len(locations) == 4
    monkeypatch.setattr(task_plan_store, "_task_from_dict", real_decode)
    for expected, (task_id, path, offset, length, count) in zip(
        original._tasks, locations, strict=True
    ):
        assert task_id == expected.task_id and count == 1
        assert (
            opened.load_task_at(original.manifests[0], path=path, offset=offset, length=length)
            == expected
        )


def test_recovery_rejects_corrupt_plan_before_task_lookup(tmp_path: Path) -> None:
    original = _input()
    store = TaskPlanStore(tmp_path / "plan", segment_max_bytes=1)
    source = store.prepare(original, memory_budget_bytes=1).source
    segment = source.collection.datasets[0].segments[-1]
    (store.root / segment.path).write_bytes(b"corrupt")
    with pytest.raises(DataInvariantError, match="segment checksum"):
        store.open_source(validate_records=False)


def test_task_plan_rejects_old_page_seal_before_writes(tmp_path: Path) -> None:
    store = TaskPlanStore(tmp_path / "plans")
    store.root.mkdir()
    (store.root / "collection-seal.json").write_text("{}")

    with pytest.raises(DataInvariantError, match="old page PlanStore"):
        store.prepare(_input(), memory_budget_bytes=0)
    assert not (store.root / "collection.v2.seal.json").exists()


def test_task_plan_rejects_v2_collection_seal(tmp_path: Path) -> None:
    store = TaskPlanStore(tmp_path / "plans")
    store.root.mkdir()
    (store.root / "collection.v2.seal.json").write_text("{}")

    with pytest.raises(DataInvariantError, match="v2 Task plan"):
        store.prepare(_input(), memory_budget_bytes=0)


def test_empty_dataset_has_logical_seal(tmp_path: Path) -> None:
    source = _input(0)
    store = TaskPlanStore(tmp_path / "plans")
    prepared = store.prepare(source, memory_budget_bytes=1)

    assert prepared.source.collection.task_count == 0
    assert prepared.source.collection.episode_count == 0
    assert prepared.source.collection.datasets[0].manifest == source.manifests[0]
    assert tuple(prepared.source.iter_dataset_tasks(source.manifests[0])) == ()


def test_dataset_operator_results_round_trip_once_in_dataset_seal(tmp_path: Path) -> None:
    initial = _input()
    results = {"dataset_format_validation": {"success": True}}
    source = _TaskInput(initial.manifests[0], initial._tasks, results)
    store = TaskPlanStore(tmp_path / "plans", segment_max_bytes=1)

    prepared = store.prepare(source, memory_budget_bytes=1)
    reopened = store.open_source()

    assert prepared.source.collection.datasets[0].dataset_operator_results == results
    assert reopened.dataset_operator_results(source.manifests[0]) == results
    assert all(
        task.dataset_operator_results == results
        for task in reopened.iter_dataset_tasks(source.manifests[0])
    )
    assert (
        b"dataset_operator_results"
        not in next((store.root / "segments").rglob("*.jsonl")).read_bytes()
    )


def test_task_planning_preflight_samples_records_without_pages(tmp_path: Path) -> None:
    source = _input()
    report = run_planning_preflight(
        source,
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "plans", 1),
        transfer=TransferStorageProfile(),
        metadata_bytes=100,
        report_path=tmp_path / "preflight.json",
        available_disk_bytes=10**9,
    )

    assert report.status == "accepted"
    assert report.estimation_method == "bounded_task_sample"
    assert report.sample_episode_count == 4
    assert report.sampled_plan_bytes > 0


@pytest.mark.parametrize("memory_budget", [0, 1])
def test_task_plan_preserves_dataset_stage_results(tmp_path: Path, memory_budget: int) -> None:
    from dataclasses import replace

    source = _input(1)
    task = replace(
        source._tasks[0],
        dataset_operator_results={"dataset_semantic_parsing": {"action_key": "action"}},
    )
    source = _TaskInput(source.manifests[0], (task,), task.dataset_operator_results)
    store = TaskPlanStore(tmp_path / "plan")
    prepared = store.prepare(source, memory_budget_bytes=memory_budget)
    loaded = prepared.source if memory_budget == 0 else store.open_source()

    assert tuple(loaded.iter_dataset_tasks(source.manifests[0])) == (task,)


def test_task_plan_rejects_conflicting_dataset_and_task_results(tmp_path: Path) -> None:
    source = _input(1)
    task = replace(source._tasks[0], dataset_operator_results={"semantic": {"key": "action"}})
    conflicting = _TaskInput(source.manifests[0], (task,), {"semantic": {"key": "state"}})
    with pytest.raises(DataInvariantError, match="Dataset operator results differ"):
        TaskPlanStore(tmp_path / "plan").prepare(conflicting, memory_budget_bytes=0)


def test_task_indices_round_trip_and_affect_frozen_source_identity(tmp_path: Path) -> None:
    source = _input(1)
    task = source._tasks[0]
    indexed = replace(task.episode_refs[0], task_indices=(14,))
    source._tasks = (EpisodeRefTask.from_refs((indexed,)),)
    prepared = TaskPlanStore(tmp_path / "indexed", segment_max_bytes=1).prepare(
        source, memory_budget_bytes=1
    )
    restored = TaskPlanStore(tmp_path / "indexed").open_source()
    assert tuple(restored.iter_dataset_tasks(source.manifests[0]))[0].episode_refs[
        0
    ].task_indices == (14,)
    assert compute_task_source_fingerprint(prepared.source) == compute_source_fingerprint(
        (DatasetTaskPlan(source.manifests[0], source._tasks),)
    )
    changed = _input(1)
    changed._tasks = (EpisodeRefTask.from_refs((replace(indexed, task_indices=(15,)),)),)
    assert compute_source_fingerprint((DatasetTaskPlan(source.manifests[0], source._tasks),)) != (
        compute_source_fingerprint((DatasetTaskPlan(changed.manifests[0], changed._tasks),))
    )


def test_dataset_view_keeps_frozen_records_without_copying_other_datasets(tmp_path: Path) -> None:
    first = _input(2)
    second_manifest = replace(
        first.manifests[0],
        dataset_uri="file:///second",
        episode_index_uri="file:///second/episodes.jsonl",
    )
    second_tasks = tuple(
        EpisodeRefTask.from_refs(
            (
                EpisodeRef.from_source(
                    replace(
                        task.episode_refs[0].source_ref, dataset_uri=second_manifest.dataset_uri
                    )
                ),
            )
        )
        for task in first._tasks
    )

    class Inputs:
        manifests = tuple(sorted((first.manifests[0], second_manifest), key=lambda m: m.dataset_id))
        source_identity = "b" * 64

        def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
            yield from first._tasks if manifest == first.manifests[0] else second_tasks

    source = TaskPlanStore(tmp_path / "plan").prepare(Inputs(), memory_budget_bytes=1).source
    files_before = set((tmp_path / "plan").rglob("*"))
    view = source.select_dataset(second_manifest.dataset_id)
    assert view.manifests == (second_manifest,)
    assert view.collection.task_count == 2
    assert view.collection.episode_count == 2
    assert tuple(view.iter_dataset_tasks(second_manifest)) == second_tasks
    assert (
        view.collection.datasets[0]
        is source.collection.datasets[list(source.manifests).index(second_manifest)]
    )
    assert (
        view.dataset_ordinals[second_manifest.dataset_id]
        == source.dataset_ordinals[second_manifest.dataset_id]
    )
    assert set((tmp_path / "plan").rglob("*")) == files_before
    assert source.manifests == Inputs.manifests
    assert view.source_identity == view.collection.datasets[0].plan_fingerprint
    assert view.collection.plan_fingerprint != source.collection.plan_fingerprint
    with pytest.raises(DataInvariantError, match="no Dataset"):
        source.select_dataset("missing")

    selected = source.select_datasets(reversed(tuple(item.dataset_id for item in source.manifests)))
    assert selected.manifests == source.manifests
    assert selected.collection.task_count == source.collection.task_count
    assert selected.collection.episode_count == source.collection.episode_count
    assert selected.dataset_ordinals == source.dataset_ordinals
    assert selected.select_dataset(second_manifest.dataset_id).collection == view.collection
    assert selected.collection.datasets == source.collection.datasets
    empty = source.select_datasets(())
    assert empty.manifests == ()
    assert empty.collection.task_count == empty.collection.episode_count == 0
    assert empty.dataset_ordinals == source.dataset_ordinals
    empty.validate()
    assert set((tmp_path / "plan").rglob("*")) == files_before
    assert (
        empty.collection.plan_fingerprint
        == source.select_datasets(iter(())).collection.plan_fingerprint
    )
    with pytest.raises(DataInvariantError, match="no Dataset"):
        source.select_datasets((second_manifest.dataset_id, "missing"))
    with pytest.raises(ValueError, match="duplicates"):
        source.select_datasets((second_manifest.dataset_id, second_manifest.dataset_id))
    with pytest.raises(TypeError, match="iterable"):
        source.select_datasets(second_manifest.dataset_id)


def test_planning_progress_reports_counts_without_claiming_execution(tmp_path, caplog, monkeypatch):
    from recipe.govern.pipeline import task_plan_store

    ticks = iter(range(0, 1000, 31))
    monkeypatch.setattr(task_plan_store, "monotonic", lambda: next(ticks))
    with caplog.at_level("INFO", logger=task_plan_store.__name__):
        TaskPlanStore(tmp_path / "plan").prepare(_input(4), memory_budget_bytes=0)
    events = [
        record
        for record in caplog.records
        if getattr(record, "event", "").startswith("source.task_plan")
    ]
    assert events[0].event == "source.task_plan_started"
    assert events[-1].event == "source.task_plan_completed"
    assert "episodes=4" in events[-1].getMessage()
    assert sum(record.event == "source.task_plan_progress" for record in events) == 4
    assert all("dataset_uri=file:///task-plan" in record.getMessage() for record in events)
