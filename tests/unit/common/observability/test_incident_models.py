from __future__ import annotations

import pytest

from recipe.common.observability.evidence.incidents.models import (
    IncidentRecord,
    IncidentSeverity,
    LoadEvidence,
    TopologyEvidence,
    build_failure_signature,
)


def test_failure_signature_ignores_dynamic_ids_but_not_oom_category() -> None:
    first = build_failure_signature(
        category="cuda_oom",
        exception_type="RuntimeError",
        stage_name="embed",
        action="retry",
        message="worker-abcd1234 failed pid=123 at 2026-09-09T00:00:00Z",
    )
    second = build_failure_signature(
        category="cuda_oom",
        exception_type="RuntimeError",
        stage_name="embed",
        action="retry",
        message="worker-deadbeef failed pid=999 at 2026-09-09T00:01:00Z",
    )
    ray_oom = build_failure_signature(
        category="ray_memory_monitor",
        exception_type="RuntimeError",
        stage_name="embed",
        action="retry",
        message="worker-deadbeef failed pid=999 at 2026-09-09T00:01:00Z",
    )

    assert first.value == second.value
    assert first.value != ray_oom.value


def test_incident_contains_all_four_diagnostic_slices() -> None:
    signature = build_failure_signature(
        category="worker_loss",
        exception_type="WorkerCrashedError",
        stage_name="decode",
        action="retry",
        message="worker died",
    )
    incident = IncidentRecord(
        incident_id="incident-1",
        run_id="run-1",
        trigger="worker.death",
        severity=IncidentSeverity.ERROR,
        failure_signature=signature,
        first_seen_at="2026-09-09T00:00:00Z",
        last_seen_at="2026-09-09T00:00:01Z",
        occurrence_count=1,
        stage_name="decode",
        task_id="task-1",
        attempt=2,
        exception_type="WorkerCrashedError",
        message="worker died",
        action="retry",
        load=LoadEvidence(8, 4, 16, 2, "sha256:" + "a" * 64),
        topology=TopologyEvidence(node_ids=("node-a",), worker_ids=("worker-a",)),
        missing=("gpu_metrics",),
    )

    raw = incident.to_dict()
    assert raw["load"]["flow_generation"] == 2  # type: ignore[index]
    assert raw["topology"]["node_ids"] == ["node-a"]  # type: ignore[index]
    assert raw["episode_samples"] == []
    assert raw["log_pointers"] == []


def test_incident_round_trips_through_strict_parser() -> None:
    from recipe.common.observability.evidence.incidents.models import EpisodeEvidence

    signature = build_failure_signature(
        category="worker_loss",
        exception_type="WorkerCrashedError",
        stage_name="decode",
        action="retry",
        message="worker died",
    )
    incident = IncidentRecord(
        incident_id="incident-1",
        run_id="run-1",
        trigger="worker.death",
        severity=IncidentSeverity.ERROR,
        failure_signature=signature,
        first_seen_at="2026-09-09T00:00:00Z",
        last_seen_at="2026-09-09T00:00:01Z",
        occurrence_count=2,
        stage_name="decode",
        task_id="task-1",
        attempt=2,
        exception_type="WorkerCrashedError",
        message="worker died",
        action="retry",
        load=LoadEvidence(8, 4, 16, 2, "sha256:" + "a" * 64),
        topology=TopologyEvidence(node_ids=("node-a",), worker_ids=("worker-a",)),
        episode_samples=(
            EpisodeEvidence(
                episode_uid="episode-1",
                dataset_id="dataset-1",
                source_ref=(("episode_index", 1), ("path", "data/file")),
                input_bytes=32,
            ),
        ),
        missing=("gpu_metrics",),
    )

    assert IncidentRecord.from_dict(incident.to_dict()) == incident


def test_incident_parser_rejects_unknown_and_invalid_nested_fields() -> None:
    signature = build_failure_signature(
        category="worker_loss",
        exception_type="WorkerCrashedError",
        stage_name="decode",
        action="retry",
        message="worker died",
    )
    incident = IncidentRecord(
        incident_id="incident-1",
        run_id="run-1",
        trigger="worker.death",
        severity=IncidentSeverity.ERROR,
        failure_signature=signature,
        first_seen_at="2026-09-09T00:00:00Z",
        last_seen_at="2026-09-09T00:00:01Z",
        occurrence_count=1,
        stage_name="decode",
        task_id=None,
        attempt=None,
        exception_type="WorkerCrashedError",
        message="worker died",
        action="retry",
        load=LoadEvidence(None, None, None, None, None),
        topology=TopologyEvidence(),
    )
    raw = incident.to_dict()
    raw["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        IncidentRecord.from_dict(raw)

    raw = incident.to_dict()
    raw["load"] = {**raw["load"], "parallelism": True}  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="parallelism"):
        IncidentRecord.from_dict(raw)
