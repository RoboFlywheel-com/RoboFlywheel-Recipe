from __future__ import annotations

import pytest

from recipe.common.observability.diagnostics.models import (
    DIAGNOSTIC_SLICE_SCHEMA_VERSION,
    MAX_DIAGNOSTIC_EPISODE_SAMPLES,
    CodePointer,
    CodePointerRole,
    DiagnosticCompleteness,
    DiagnosticReference,
    DiagnosticScope,
    DiagnosticSliceManifest,
    DiagnosticTimeWindow,
)
from recipe.common.observability.logging.manifest import LogAvailability, LogPointer


def _reference(reference_id: str = "error:1") -> DiagnosticReference:
    return DiagnosticReference(
        reference_id=reference_id,
        source="errors.jsonl",
        locator="errors.jsonl",
        checksum="sha256:" + "a" * 64,
        selector=(("failure_signature", "sig-1"),),
    )


def _manifest() -> DiagnosticSliceManifest:
    reference = _reference()
    return DiagnosticSliceManifest(
        run_id="run-1",
        generated_at="2026-09-09T10:02:00.000Z",
        incident_id=None,
        failure_signatures=("sig-1",),
        selection_reason="terminal error selected from errors.jsonl",
        scope=DiagnosticScope(
            stages=("quality",),
            tasks=("task-1",),
            attempts=(1,),
            nodes=("node-1",),
            workers=("worker-1",),
            episode_count=2,
            episode_uid_sample=("episode-1", "episode-2"),
        ),
        time_window=DiagnosticTimeWindow(
            start="2026-09-09T10:00:00.000Z",
            end="2026-09-09T10:01:00.000Z",
            basis="terminal_error_with_30s_adjacency",
            clock_uncertainty=0.25,
        ),
        status_refs=(),
        error_refs=(reference,),
        event_refs=(),
        evidence_refs=(),
        log_pointers=(
            LogPointer(
                source="driver",
                format="operational-jsonl/v1",
                path_or_backend="logs/driver.jsonl",
                availability=LogAvailability.AVAILABLE,
                byte_start=0,
                byte_end=1024,
            ),
        ),
        code_identity=DiagnosticReference(
            reference_id="code:runtime",
            source="runtime_code",
            locator="repository",
            identity="sha256:" + "b" * 64,
        ),
        code_pointers=(
            CodePointer(
                role=CodePointerRole.FIRST_PROJECT_FRAME,
                source_file="recipe/pipeline/runtime.py",
                source_function="run",
                source_line=100,
                project_code=True,
                code_identity="sha256:" + "b" * 64,
                reference_ids=(reference.reference_id,),
            ),
        ),
        completeness=DiagnosticCompleteness.PARTIAL,
        missing_sources=("incident", "resource_samples"),
        truncation_counts=(("log_records", 3),),
        recommended_queries=("recipe-logs --run-id run-1 --failure-signature sig-1 --tail 100",),
    )


def test_diagnostic_slice_manifest_round_trip_and_stable_digest() -> None:
    manifest = _manifest()
    payload = manifest.to_dict()

    restored = DiagnosticSliceManifest.from_dict(payload)

    assert restored == manifest
    assert payload["schema_version"] == DIAGNOSTIC_SLICE_SCHEMA_VERSION
    assert restored.content_digest() == manifest.content_digest()
    assert restored.content_digest().startswith("sha256:")


def test_diagnostic_reference_requires_verifiable_identity() -> None:
    with pytest.raises(ValueError, match="checksum or stable identity"):
        DiagnosticReference(
            reference_id="status:1",
            source="status.json",
            locator="status.json",
        )


def test_diagnostic_time_window_is_ordered_and_uncertainty_is_finite() -> None:
    with pytest.raises(ValueError, match="start must not exceed end"):
        DiagnosticTimeWindow(
            start="2026-09-09T10:01:00Z",
            end="2026-09-09T10:00:00Z",
            basis="error",
            clock_uncertainty=0,
        )

    with pytest.raises(ValueError, match="finite non-negative"):
        DiagnosticTimeWindow(
            start="2026-09-09T10:00:00Z",
            end="2026-09-09T10:01:00Z",
            basis="error",
            clock_uncertainty=float("nan"),
        )


def test_diagnostic_scope_enforces_episode_sample_bound() -> None:
    samples = tuple(f"episode-{index}" for index in range(MAX_DIAGNOSTIC_EPISODE_SAMPLES + 1))
    with pytest.raises(ValueError, match="episode_uid_sample exceeds limit"):
        DiagnosticScope(
            episode_count=len(samples),
            episode_uid_sample=samples,
        )


def test_code_pointer_references_must_resolve_within_manifest() -> None:
    payload = _manifest().to_dict()
    code_pointer = payload["code_pointers"][0]
    assert isinstance(code_pointer, dict)
    code_pointer["reference_ids"] = ["error:missing"]

    with pytest.raises(ValueError, match="unknown reference IDs"):
        DiagnosticSliceManifest.from_dict(payload)


def test_complete_slice_cannot_hide_missing_sources() -> None:
    payload = _manifest().to_dict()
    payload["completeness"] = "complete"

    with pytest.raises(ValueError, match="cannot declare missing_sources"):
        DiagnosticSliceManifest.from_dict(payload)


def test_diagnostic_slice_rejects_unknown_fields_and_schema_versions() -> None:
    payload = _manifest().to_dict()
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        DiagnosticSliceManifest.from_dict(payload)

    payload = _manifest().to_dict()
    payload["schema_version"] = "diagnostic-slice/v2"
    with pytest.raises(ValueError, match="unsupported diagnostic slice schema"):
        DiagnosticSliceManifest.from_dict(payload)
