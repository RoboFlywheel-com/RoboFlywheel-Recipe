from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import TransferStorageProfile
from recipe.govern.pipeline import PlanningCapacityError, run_planning_preflight
from recipe.govern.runtime import PlanStoreConfig, PlanStoreScope


class _Source:
    def __init__(self, manifest: DatasetManifest, tasks: tuple[EpisodeRefTask, ...]) -> None:
        self._manifest = manifest
        self._tasks = tasks
        self.source_identity = None

    @property
    def manifests(self) -> tuple[DatasetManifest, ...]:
        return (self._manifest,)

    def iter_dataset_tasks(self, manifest: DatasetManifest) -> Iterator[EpisodeRefTask]:
        assert manifest == self._manifest
        yield from self._tasks


def _source() -> _Source:
    manifest = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_index_uri="file:///dataset/meta/episodes.jsonl",
        expected_episode_count=4,
    )
    refs = tuple(
        EpisodeRef.from_source(
            SourceRef(
                format_name=manifest.format_name,
                dataset_uri=manifest.dataset_uri,
                episode_key=str(index),
                source_order=index,
                data_path=f"data/{index}.parquet",
            ),
            frame_count=1,
            task_names=("push",),
        )
        for index in range(4)
    )
    tasks = tuple(EpisodeRefTask.from_refs(refs[index * 2 : index * 2 + 2]) for index in range(2))
    return _Source(manifest, tasks)


def test_planning_preflight_records_capacity_concurrency_scope_and_sample(tmp_path: Path) -> None:
    plan_store = PlanStoreConfig(PlanStoreScope.CLUSTER_SHARED, tmp_path / "plans", 1)
    transfer = TransferStorageProfile(
        max_concurrent_requests=7,
        max_concurrent_upload_requests=3,
        multipart_upload_threshold_bytes=2048,
        multipart_upload_threads=3,
        max_transfer_workers=4,
        max_pending_transfers=4,
    )
    report_path = tmp_path / "evidence" / "planning-preflight.json"

    report = run_planning_preflight(
        _source(),
        plan_store=plan_store,
        transfer=transfer,
        metadata_bytes=100,
        report_path=report_path,
        sample_episode_limit=2,
        available_disk_bytes=1_000_000,
    )

    assert report.status == "accepted"
    assert report.dataset_count == 1
    assert report.estimated_episode_count == 4
    assert report.sample_episode_count == 2
    assert report.sampled_plan_bytes > 0
    assert report.estimated_plan_store_bytes > report.sampled_plan_bytes
    assert report.estimated_max_active_temporary_bytes == report.estimated_plan_store_bytes
    assert report.scratch_safety_reserve_bytes > 0
    assert report.required_scratch_bytes > report.estimated_plan_store_bytes
    assert report.required_scratch_bytes == (
        report.metadata_bytes
        + report.estimated_plan_store_bytes
        + report.estimated_max_active_temporary_bytes
        + report.scratch_safety_reserve_bytes
    )
    assert report.max_concurrent_requests == 7
    assert report.max_concurrent_upload_requests == 3
    assert report.max_transfer_workers == 4
    assert report.max_pending_transfers == 4
    assert not hasattr(report, "max_active_dataset_preparations")
    assert not hasattr(report, "max_active_dataset_publications")
    assert report.max_download_parts_per_object == 4
    assert report.multipart_upload_threshold_bytes == 2048
    assert report.multipart_upload_threads == 3
    assert report.plan_store_scope == "cluster_shared"
    assert json.loads(report_path.read_text(encoding="utf-8")) == report.to_dict()
    assert not plan_store.path.exists()


def test_planning_preflight_rejects_disk_before_any_plan_artifact(tmp_path: Path) -> None:
    plan_store = PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "plans", 1)
    report_path = tmp_path / "evidence" / "planning-preflight.json"

    with pytest.raises(PlanningCapacityError, match="insufficient PlanStore scratch") as caught:
        run_planning_preflight(
            _source(),
            plan_store=plan_store,
            transfer=TransferStorageProfile(),
            metadata_bytes=100,
            report_path=report_path,
            available_disk_bytes=1,
        )

    assert caught.value.report.status == "rejected"
    assert report_path.is_file()
    assert not plan_store.path.exists()
    assert not (plan_store.path / "collection-seal.json").exists()
    assert list(tmp_path.rglob("*.jsonl")) == []
    assert list(tmp_path.rglob("*.seal.json")) == []


def test_planning_preflight_checks_staging_disk_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import recipe.govern.pipeline.planning_capacity as capacity

    plan_root = tmp_path / "plans"
    staging_root = tmp_path / "staging" / ".planning"
    monkeypatch.setattr(
        capacity,
        "_filesystem_device",
        lambda path: 1 if plan_root == path else 2,
    )
    with pytest.raises(PlanningCapacityError, match="planning staging capacity") as caught:
        run_planning_preflight(
            _source(),
            plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, plan_root, 1),
            transfer=TransferStorageProfile(),
            metadata_bytes=100,
            report_path=tmp_path / "preflight.json",
            planning_scratch_path=staging_root,
            available_disk_bytes=10**9,
            disk_free_resolver=lambda _: 1,
        )
    assert not caught.value.report.shared_planning_filesystem
    assert caught.value.report.available_disk_bytes == 10**9
    assert caught.value.report.available_planning_disk_bytes == 1


def test_planning_preflight_does_not_reject_memory_mode_for_disk_capacity(
    tmp_path: Path,
) -> None:
    report = run_planning_preflight(
        _source(),
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "plans", 0),
        transfer=TransferStorageProfile(),
        metadata_bytes=0,
        report_path=tmp_path / "planning-preflight.json",
        available_disk_bytes=0,
    )

    assert report.status == "accepted"
    assert report.predicted_mode == "memory"


def test_planning_preflight_marks_runs_above_the_formal_100m_gate(
    tmp_path: Path,
) -> None:
    sample = _source()
    source = _Source(
        replace(sample.manifests[0], expected_episode_count=100_000_001),
        sample._tasks,
    )

    report = run_planning_preflight(
        source,
        plan_store=PlanStoreConfig(PlanStoreScope.NODE_LOCAL, tmp_path / "plans", 1),
        transfer=TransferStorageProfile(),
        metadata_bytes=0,
        report_path=tmp_path / "planning-preflight.json",
        available_disk_bytes=10**15,
    )

    assert report.status == "accepted"
    assert report.formal_scale_gate_episodes == 100_000_000
    assert report.above_formal_scale_gate is True
    assert report.warnings == (
        "Episode count exceeds the formally validated 100M scale gate; "
        "this run is outside the accepted production capacity envelope",
    )

    with pytest.raises(TypeError, match="above_formal_scale_gate"):
        replace(report, above_formal_scale_gate=1)
    with pytest.raises(ValueError, match="warnings"):
        replace(report, warnings=("",))
