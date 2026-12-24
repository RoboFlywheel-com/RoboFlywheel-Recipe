from __future__ import annotations

from dataclasses import replace

import pytest
from tests.unit.common.observability.test_evidence_recorder import _manifest, _summary

from recipe.common.observability.evidence.comparison import (
    EvidenceComparisonError,
    compare_evidence,
)
from recipe.common.observability.evidence.inspection import EvidenceInspection, EvidenceState
from recipe.common.observability.evidence.run_models import ResourceHighWatermark, StageRunSummary


def _inspection(
    run_id: str,
    *,
    throughput: float,
    retry_count: int,
    rss: float,
    failures: tuple[str, ...],
) -> EvidenceInspection:
    manifest = replace(_manifest(), run_id=run_id)
    summary = replace(
        _summary(),
        run_id=run_id,
        stages=(
            StageRunSummary(
                stage_name="reader",
                input_count=10,
                output_count=10,
                processed_count=10,
                failed_count=0,
                skipped_count=0,
                retry_count=retry_count,
                wall_time_seconds=10 / throughput,
                throughput_per_second=throughput,
                effective_parallelism_high_watermark=2,
                in_flight_high_watermark=4,
            ),
        ),
        resource_high_watermarks=(ResourceHighWatermark("rss", rss, "bytes"),),
        failure_signatures=failures,
    )
    return EvidenceInspection(
        run_id=run_id,
        state=EvidenceState.COMPLETE,
        run_manifest=manifest,
        run_summary=summary,
        bundle_manifest=None,
        incident_ids=(),
        missing=(),
        checksum_failures=(),
    )


def test_compare_reports_stage_resource_and_failure_changes() -> None:
    baseline = _inspection(
        "baseline", throughput=2.0, retry_count=2, rss=100, failures=("old", "same")
    )
    candidate = _inspection(
        "candidate", throughput=4.0, retry_count=0, rss=80, failures=("new", "same")
    )

    result = compare_evidence(baseline, candidate)

    assert result.identity_compatible is True
    assert result.environment_equivalent is True
    throughput = next(
        item for item in result.stage_deltas if item.metric == "throughput_per_second"
    )
    assert throughput.delta == 2.0
    assert throughput.ratio == 2.0
    assert result.added_failure_signatures == ("new",)
    assert result.resolved_failure_signatures == ("old",)
    assert result.persistent_failure_signatures == ("same",)
    rss = next(item for item in result.resource_deltas if item.metric == "rss[bytes]")
    assert rss.delta == -20


def test_compare_marks_code_and_deployment_drift_separately() -> None:
    baseline = _inspection("baseline", throughput=2, retry_count=0, rss=100, failures=())
    candidate = _inspection("candidate", throughput=2, retry_count=0, rss=100, failures=())
    assert candidate.run_manifest is not None
    changed = replace(
        candidate.run_manifest,
        code=replace(candidate.run_manifest.code, runtime_code_digest="sha256:" + "b" * 64),
        deployment=replace(candidate.run_manifest.deployment, cpu_count=16),
    )
    candidate = replace(candidate, run_manifest=changed)

    result = compare_evidence(baseline, candidate)

    assert result.identity_compatible is False
    assert result.environment_equivalent is False
    assert {item.field for item in result.identity_drift} >= {
        "code.runtime_code_digest",
        "deployment.cpu_count",
    }


def test_compare_rejects_disabled_corrupt_or_incomplete_inputs() -> None:
    complete = _inspection("candidate", throughput=2, retry_count=0, rss=100, failures=())
    disabled = replace(
        complete,
        run_id="disabled",
        state=EvidenceState.DISABLED,
        run_manifest=None,
        run_summary=None,
    )
    corrupt = replace(complete, state=EvidenceState.CORRUPT)
    missing_summary = replace(complete, state=EvidenceState.PARTIAL, run_summary=None)

    with pytest.raises(EvidenceComparisonError, match="disabled"):
        compare_evidence(disabled, complete)
    with pytest.raises(EvidenceComparisonError, match="corrupt"):
        compare_evidence(complete, corrupt)
    with pytest.raises(EvidenceComparisonError, match="summary is unavailable"):
        compare_evidence(complete, missing_summary)
