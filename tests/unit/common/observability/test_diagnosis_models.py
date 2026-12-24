from __future__ import annotations

import pytest

from recipe.common.observability.diagnostics.models import CodePointer, CodePointerRole
from recipe.common.observability.diagnostics.report_models import (
    DIAGNOSIS_REPORT_SCHEMA_VERSION,
    MAX_DIAGNOSIS_SUMMARY_CHARS,
    DiagnosisHypothesis,
    DiagnosisReport,
    LocatedFailurePoint,
)


def _pointer(role: CodePointerRole = CodePointerRole.SYMPTOM_FRAME) -> CodePointer:
    return CodePointer(
        role=role,
        source_file="recipe/pipeline/runtime.py",
        source_function="run",
        source_line=100,
        project_code=True,
        code_identity="sha256:" + "a" * 64,
        reference_ids=("log-record:1",),
    )


def _report() -> DiagnosisReport:
    return DiagnosisReport(
        diagnosis_id="diagnosis-1",
        run_id="run-1",
        incident_id="incident-1",
        created_at="2026-09-09T12:00:00.000Z",
        diagnostic_slice_digest="sha256:" + "b" * 64,
        summary="The operator raised while processing one Episode.",
        located_failure_point=LocatedFailurePoint(
            symptom_location=_pointer(),
            candidate_origin_locations=(_pointer(CodePointerRole.FIRST_PROJECT_FRAME),),
            stage_name="quality",
            task_id="task-1",
            attempt=2,
            worker_id="worker-1",
        ),
        ranked_hypotheses=(
            DiagnosisHypothesis(
                statement="The input violated the operator's shape assumption.",
                confidence=0.75,
                evidence_refs=("log-record:1", "error:1"),
                counter_evidence_refs=("status:current",),
            ),
        ),
        missing_evidence=("resource_samples",),
        recommended_next_steps=("Re-run the selected Episode with the same operator config.",),
        agent_identity="external-agent",
        model_identity="unavailable",
        tool_version="recipe-diagnose/0.1",
        runtime_code_identity="sha256:" + "a" * 64,
    )


def test_diagnosis_report_round_trip_preserves_advisory_contract() -> None:
    report = _report()

    restored = DiagnosisReport.from_dict(report.to_dict())

    assert restored == report
    assert restored.schema_version == DIAGNOSIS_REPORT_SCHEMA_VERSION
    assert restored.authoritative is False
    assert restored.status.value == "advisory"


def test_diagnosis_report_cannot_be_authoritative() -> None:
    payload = _report().to_dict()
    payload["authoritative"] = True

    with pytest.raises(ValueError, match="must remain non-authoritative"):
        DiagnosisReport.from_dict(payload)


def test_diagnosis_hypothesis_requires_evidence_and_bounded_confidence() -> None:
    with pytest.raises(ValueError, match="requires at least one evidence_ref"):
        DiagnosisHypothesis(statement="guess", confidence=0.5, evidence_refs=())

    with pytest.raises(ValueError, match="between 0 and 1"):
        DiagnosisHypothesis(
            statement="guess",
            confidence=float("nan"),
            evidence_refs=("error:1",),
        )


def test_located_failure_point_cannot_be_empty() -> None:
    with pytest.raises(ValueError, match="identify at least one location"):
        LocatedFailurePoint(symptom_location=None)


def test_diagnosis_report_enforces_text_bounds() -> None:
    payload = _report().to_dict()
    payload["summary"] = "x" * (MAX_DIAGNOSIS_SUMMARY_CHARS + 1)

    with pytest.raises(ValueError, match="summary exceeds character limit"):
        DiagnosisReport.from_dict(payload)


def test_diagnosis_report_rejects_unknown_fields_and_schema_versions() -> None:
    payload = _report().to_dict()
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        DiagnosisReport.from_dict(payload)

    payload = _report().to_dict()
    payload["schema_version"] = "diagnosis-report/v2"
    with pytest.raises(ValueError, match="unsupported diagnosis report schema"):
        DiagnosisReport.from_dict(payload)
