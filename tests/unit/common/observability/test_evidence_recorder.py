from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.evidence.config import EvidenceConfig
from recipe.common.observability.evidence.models import EvidenceBundleManifest, EvidenceCompleteness
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.evidence.recorder import create_run_evidence_recorder
from recipe.common.observability.evidence.resources import ResourceSample
from recipe.common.observability.evidence.run_models import (
    DatasetIdentity,
    DeploymentIdentity,
    PlanIdentity,
    RunEvidenceManifest,
    RunEvidenceSummary,
    RuntimeCodeIdentity,
    StageIdentity,
)
from recipe.common.observability.resources import ResourceObservationSample, ResourceScope
from recipe.common.observability.resources.models import observation

DIGEST = "sha256:" + "a" * 64


def _manifest() -> RunEvidenceManifest:
    stage = StageIdentity(
        0,
        "reader",
        "reader",
        "reader",
        "lerobot",
        "recipe.reader",
        DIGEST,
        1,
        0,
        None,
        1,
        True,
        True,
        True,
        True,
        False,
    )
    return RunEvidenceManifest(
        run_id="run-1",
        started_at="2026-09-09T00:00:00Z",
        code=RuntimeCodeIdentity("0.1", None, None, DIGEST, "sha256"),
        plan=PlanIdentity(DIGEST, DIGEST, DIGEST, (stage,)),
        datasets=(DatasetIdentity("d1", "file:///data", "lerobot", DIGEST, 1, "v1"),),
        deployment=DeploymentIdentity(
            "local", DIGEST, "3.13", None, "darwin", "arm64", 8, 0, None, None
        ),
    )


def _summary() -> RunEvidenceSummary:
    return RunEvidenceSummary(
        run_id="run-1",
        outcome="succeeded",
        finished_at="2026-09-09T00:01:00Z",
        wall_time_seconds=60,
        stages=(),
    )


def test_disabled_factory_creates_no_evidence_directory(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))

    recorder = create_run_evidence_recorder(
        run_id="run-1", paths=paths, config=EvidenceConfig(enabled=False)
    )

    assert recorder is None
    assert not paths.directory.exists()


def test_storage_qualification_write_failure_marks_evidence_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1", paths=paths, config=EvidenceConfig(), use_default_resource_sampler=False
    )
    assert recorder is not None
    recorder.start(_manifest())

    def fail_qualification(path: Path, value: dict[str, object]) -> None:
        if path == paths.storage_qualification_file:
            raise OSError("qualification evidence unavailable")
        write_json_object_atomic(path, value)

    monkeypatch.setattr(
        "recipe.common.observability.evidence.recorder.write_json_object_atomic",
        fail_qualification,
    )
    recorder.record_storage_qualification({"run_id": "run-1"})
    recorder.finish(_summary())

    bundle = EvidenceBundleManifest.from_dict(
        json.loads(paths.bundle_manifest_file.read_text(encoding="utf-8"))
    )
    assert bundle.completeness is EvidenceCompleteness.PARTIAL
    assert "storage_qualification_persistence" in bundle.missing


def test_recorder_writes_manifest_samples_summary_and_completion_last(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    calls = 0

    def sample() -> ResourceSample:
        nonlocal calls
        calls += 1
        return ResourceSample.create(
            captured_at=f"2026-09-09T00:00:{calls:02d}Z",
            metrics={"rss_bytes": calls * 10},
            counters={"oom_kill": 0},
        )

    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(sample_interval_seconds=0.01),
        resource_sampler=sample,
    )
    assert recorder is not None
    recorder.start(_manifest())
    time.sleep(0.035)
    recorder.finish(_summary())

    assert paths.run_manifest_file.is_file()
    assert paths.run_summary_file.is_file()
    persisted_summary = RunEvidenceSummary.from_dict(
        json.loads(paths.run_summary_file.read_text(encoding="utf-8"))
    )
    assert persisted_summary.resource_high_watermarks
    assert len(tuple(paths.recent_directory.glob("resources-*.jsonl"))) >= 2
    raw = json.loads(paths.bundle_manifest_file.read_text(encoding="utf-8"))
    bundle = EvidenceBundleManifest.from_dict(raw)
    assert bundle.completeness is EvidenceCompleteness.COMPLETE
    assert bundle.sample_count >= 2
    assert all(item.path != "bundle-manifest.json" for item in bundle.files)


def test_sampler_failure_is_partial_and_does_not_escape(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))

    def broken() -> ResourceSample:
        raise RuntimeError("sampling unavailable")

    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(),
        resource_sampler=broken,
    )
    assert recorder is not None
    recorder.start(_manifest())
    recorder.sample_now()
    recorder.finish(_summary())

    raw = json.loads(paths.bundle_manifest_file.read_text(encoding="utf-8"))
    bundle = EvidenceBundleManifest.from_dict(raw)
    assert bundle.completeness is EvidenceCompleteness.PARTIAL
    assert "resource_sampling" in bundle.missing


def test_shared_typed_sample_preserves_resource_fact_metadata_in_evidence(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(),
        use_default_resource_sampler=False,
    )
    assert recorder is not None
    recorder.start(_manifest())
    recorder.consume_resource_sample(
        ResourceObservationSample(
            "2026-09-20T00:00:00Z",
            (
                observation(
                    "process.cpu_seconds_total",
                    observed_at="2026-09-20T00:00:00Z",
                    source="getrusage",
                    scope=ResourceScope.OBSERVER,
                    value=2.5,
                    counter_reset_id="process-lifetime",
                ),
                observation(
                    "gpu.utilization_ratio",
                    observed_at="2026-09-20T00:00:00Z",
                    source="nvml",
                    scope=ResourceScope.DEVICE,
                    unavailable_reason="missing_library",
                ),
                observation(
                    "process.rss_bytes",
                    observed_at="2026-09-20T00:00:00Z",
                    source="procfs",
                    scope=ResourceScope.PHYSICAL_GROUP,
                    value=4096,
                    physical_group="fusion[a+b]",
                ),
            ),
        )
    )
    recorder.finish(_summary())

    persisted = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(paths.recent_directory.glob("resources-*.jsonl"))
    )
    assert '"unit":"seconds"' in persisted
    assert '"scope":"observer"' in persisted
    assert '"source":"getrusage"' in persisted
    assert '"quality":"observed"' in persisted
    assert '"counter_reset_id":"process-lifetime"' in persisted
    assert '"unavailable_reason":"missing_library"' in persisted
    assert '"physical_group":"fusion[a+b]"' in persisted
    summary = RunEvidenceSummary.from_dict(
        json.loads(paths.run_summary_file.read_text(encoding="utf-8"))
    )
    assert summary.resource_high_watermarks[0].unit == "seconds"


def _incident(incident_id: str = "incident-a"):
    from recipe.common.observability.evidence.incidents.models import (
        IncidentRecord,
        IncidentSeverity,
        LoadEvidence,
        TopologyEvidence,
        build_failure_signature,
    )

    signature = build_failure_signature(
        category="cuda_oom",
        exception_type="RuntimeError",
        stage_name="embed",
        action="retry",
        message="CUDA out of memory pid=123",
    )
    return IncidentRecord(
        incident_id=incident_id,
        run_id="run-1",
        trigger="cuda_oom",
        severity=IncidentSeverity.ERROR,
        failure_signature=signature,
        first_seen_at="2026-09-09T00:00:00Z",
        last_seen_at="2026-09-09T00:00:01Z",
        occurrence_count=1,
        stage_name="embed",
        task_id="task-1",
        attempt=1,
        exception_type="RuntimeError",
        message="CUDA out of memory",
        action="retry",
        load=LoadEvidence(8, 2, 4, 1, DIGEST),
        topology=TopologyEvidence(worker_ids=("worker-1",)),
    )


def test_incident_trigger_aggregates_signature_and_respects_limit(tmp_path: Path) -> None:
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(max_incidents=1, post_event_window_seconds=0),
    )
    assert recorder is not None
    recorder.start(_manifest())

    assert recorder.trigger_incident(_incident()) == "incident-a"
    assert recorder.trigger_incident(_incident("incident-b")) == "incident-a"
    different = _incident("incident-c")
    from dataclasses import replace

    from recipe.common.observability.evidence.incidents.models import build_failure_signature

    different = replace(
        different,
        failure_signature=build_failure_signature(
            category="worker_loss",
            exception_type="WorkerCrashedError",
            stage_name="embed",
            action="retry",
            message="worker died",
        ),
    )
    assert recorder.trigger_incident(different) is None
    recorder.close_partial("test")

    incident_raw = json.loads(paths.incident("incident-a").incident_file.read_text())
    assert incident_raw["occurrence_count"] == 2
    assert not paths.incident("incident-b").directory.exists()
    assert not paths.incident("incident-c").directory.exists()


def test_enabled_factory_uses_local_resource_sampler_by_default(
    tmp_path: Path,
    monkeypatch,
) -> None:  # type: ignore[no-untyped-def]
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    sampled_directories: list[Path] = []

    def sample_local(directory: Path) -> ResourceSample:
        sampled_directories.append(directory)
        return ResourceSample.create(
            captured_at="2026-09-09T00:00:00Z",
            metrics={"process_rss_bytes": 10},
        )

    monkeypatch.setattr(
        "recipe.common.observability.evidence.recorder.sample_local_resources", sample_local
    )
    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(),
    )
    assert recorder is not None

    recorder.start(_manifest())
    recorder.finish(_summary())

    assert sampled_directories == [paths.directory]
    assert recorder.resource_aggregate.sample_count == 1


def test_repeated_incident_signature_freezes_once_and_uses_one_timer(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    paths = resolve_evidence_paths(resolve_run_control_paths("run-1", run_root=tmp_path))
    recorder = create_run_evidence_recorder(
        run_id="run-1",
        paths=paths,
        config=EvidenceConfig(post_event_window_seconds=60),
    )
    assert recorder is not None
    recorder.start(_manifest())
    frozen = []
    monkeypatch.setattr(
        recorder,
        "_freeze_incident",
        lambda record, repro_manifest: frozen.append((record, repro_manifest)),
    )

    for index in range(100):
        recorder.trigger_incident(_incident(f"incident-{index}"))

    assert len(frozen) == 1
    assert len(recorder._incident_timers) == 1
    recorder.close_partial("test")
    assert len(frozen) == 2
    assert frozen[-1][0].occurrence_count == 100
