"""Deterministic comparison of baseline and candidate Run evidence."""

from __future__ import annotations

from dataclasses import dataclass

from recipe.common.core.contracts import canonical_text
from recipe.common.core.errors import CuratorError
from recipe.common.observability.evidence.inspection import EvidenceInspection, EvidenceState
from recipe.common.observability.evidence.run_models import RunEvidenceManifest, RunEvidenceSummary

EVIDENCE_COMPARISON_SCHEMA_VERSION = "run-evidence-comparison/v1"


class EvidenceComparisonError(CuratorError):
    """Raised when two evidence bundles cannot be compared safely."""


@dataclass(frozen=True, slots=True)
class IdentityDrift:
    field: str
    baseline: str
    candidate: str

    def to_dict(self) -> dict[str, str]:
        return {
            "field": self.field,
            "baseline": self.baseline,
            "candidate": self.candidate,
        }


@dataclass(frozen=True, slots=True)
class MetricDelta:
    scope: str
    metric: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    ratio: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "scope": self.scope,
            "metric": self.metric,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "delta": self.delta,
            "ratio": self.ratio,
        }


@dataclass(frozen=True, slots=True)
class EvidenceComparison:
    baseline_run_id: str
    candidate_run_id: str
    identity_compatible: bool
    environment_equivalent: bool
    identity_drift: tuple[IdentityDrift, ...]
    stage_deltas: tuple[MetricDelta, ...]
    resource_deltas: tuple[MetricDelta, ...]
    baseline_outcome: str
    candidate_outcome: str
    added_failure_signatures: tuple[str, ...]
    resolved_failure_signatures: tuple[str, ...]
    persistent_failure_signatures: tuple[str, ...]
    missing: tuple[str, ...]
    schema_version: str = EVIDENCE_COMPARISON_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "baseline_run_id": self.baseline_run_id,
            "candidate_run_id": self.candidate_run_id,
            "identity_compatible": self.identity_compatible,
            "environment_equivalent": self.environment_equivalent,
            "identity_drift": [item.to_dict() for item in self.identity_drift],
            "stage_deltas": [item.to_dict() for item in self.stage_deltas],
            "resource_deltas": [item.to_dict() for item in self.resource_deltas],
            "baseline_outcome": self.baseline_outcome,
            "candidate_outcome": self.candidate_outcome,
            "added_failure_signatures": list(self.added_failure_signatures),
            "resolved_failure_signatures": list(self.resolved_failure_signatures),
            "persistent_failure_signatures": list(self.persistent_failure_signatures),
            "missing": list(self.missing),
        }


def compare_evidence(
    baseline: EvidenceInspection,
    candidate: EvidenceInspection,
) -> EvidenceComparison:
    """Compare identity first, then bounded Stage/resource/failure aggregates."""

    baseline_manifest, baseline_summary = _require_comparable_bundle("baseline", baseline)
    candidate_manifest, candidate_summary = _require_comparable_bundle("candidate", candidate)

    identity_drift = _identity_drift(baseline_manifest, candidate_manifest)
    identity_compatible = not any(
        item.field.startswith(("code.", "plan.", "datasets.")) for item in identity_drift
    )
    environment_equivalent = not any(
        item.field.startswith("deployment.") for item in identity_drift
    )
    baseline_failures = set(baseline_summary.failure_signatures)
    candidate_failures = set(candidate_summary.failure_signatures)
    missing = tuple(
        sorted(
            {f"baseline:{item}" for item in baseline.missing}
            | {f"candidate:{item}" for item in candidate.missing}
        )
    )
    return EvidenceComparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        identity_compatible=identity_compatible,
        environment_equivalent=environment_equivalent,
        identity_drift=identity_drift,
        stage_deltas=_stage_deltas(baseline_summary, candidate_summary),
        resource_deltas=_resource_deltas(baseline_summary, candidate_summary),
        baseline_outcome=baseline_summary.outcome,
        candidate_outcome=candidate_summary.outcome,
        added_failure_signatures=tuple(sorted(candidate_failures - baseline_failures)),
        resolved_failure_signatures=tuple(sorted(baseline_failures - candidate_failures)),
        persistent_failure_signatures=tuple(sorted(baseline_failures & candidate_failures)),
        missing=missing,
    )


def _require_comparable_bundle(
    label: str, inspection: EvidenceInspection
) -> tuple[RunEvidenceManifest, RunEvidenceSummary]:
    if inspection.state is EvidenceState.DISABLED:
        raise EvidenceComparisonError(f"{label} Run has evidence disabled")
    if inspection.state is EvidenceState.CORRUPT:
        raise EvidenceComparisonError(f"{label} Run evidence is corrupt")
    if inspection.run_manifest is None:
        raise EvidenceComparisonError(f"{label} Run manifest is unavailable")
    if inspection.run_summary is None:
        raise EvidenceComparisonError(f"{label} Run summary is unavailable")
    return inspection.run_manifest, inspection.run_summary


def _identity_drift(
    baseline: RunEvidenceManifest,
    candidate: RunEvidenceManifest,
) -> tuple[IdentityDrift, ...]:
    baseline_values = _identity_values(baseline)
    candidate_values = _identity_values(candidate)
    changes = []
    for field in sorted(set(baseline_values) | set(candidate_values)):
        before = baseline_values.get(field, "<missing>")
        after = candidate_values.get(field, "<missing>")
        if before != after:
            changes.append(IdentityDrift(field, before, after))
    return tuple(changes)


def _identity_values(manifest: RunEvidenceManifest) -> dict[str, str]:
    values = {
        f"code.{key}": canonical_text(value)
        for key, value in manifest.code.to_dict().items()
        if key != "digest_exclusions"
    }
    values.update(
        {
            f"plan.{key}": canonical_text(value)
            for key, value in manifest.plan.to_dict().items()
            if key != "stages"
        }
    )
    for stage in manifest.plan.stages:
        values[f"plan.stages.{stage.name}"] = canonical_text(stage.to_dict())
    for dataset in manifest.datasets:
        values[f"datasets.{dataset.dataset_id}"] = canonical_text(dataset.to_dict())
    values.update(
        {
            f"deployment.{key}": canonical_text(value)
            for key, value in manifest.deployment.to_dict().items()
        }
    )
    return values


def _stage_deltas(
    baseline: RunEvidenceSummary,
    candidate: RunEvidenceSummary,
) -> tuple[MetricDelta, ...]:
    baseline_stages = {stage.stage_name: stage for stage in baseline.stages}
    candidate_stages = {stage.stage_name: stage for stage in candidate.stages}
    metrics = (
        "throughput_per_second",
        "wall_time_seconds",
        "retry_count",
        "failed_count",
        "skipped_count",
        "effective_parallelism_high_watermark",
        "in_flight_high_watermark",
        "batch_count",
        "attempt_count",
        "service_duration_count",
        "service_duration_seconds",
        "batch_duration_count",
        "batch_duration_seconds",
        "retry_backoff_seconds",
    )
    deltas: list[MetricDelta] = []
    for stage_name in sorted(set(baseline_stages) | set(candidate_stages)):
        before = baseline_stages.get(stage_name)
        after = candidate_stages.get(stage_name)
        for metric in metrics:
            deltas.append(
                _metric_delta(
                    scope=f"stage:{stage_name}",
                    metric=metric,
                    baseline=None if before is None else getattr(before, metric),
                    candidate=None if after is None else getattr(after, metric),
                )
            )
    return tuple(deltas)


def _resource_deltas(
    baseline: RunEvidenceSummary,
    candidate: RunEvidenceSummary,
) -> tuple[MetricDelta, ...]:
    before = {(item.metric, item.unit): item.value for item in baseline.resource_high_watermarks}
    after = {(item.metric, item.unit): item.value for item in candidate.resource_high_watermarks}
    return tuple(
        _metric_delta(
            scope="resource_high_watermark",
            metric=f"{metric}[{unit}]",
            baseline=before.get((metric, unit)),
            candidate=after.get((metric, unit)),
        )
        for metric, unit in sorted(set(before) | set(after))
    )


def _metric_delta(
    *,
    scope: str,
    metric: str,
    baseline: int | float | None,
    candidate: int | float | None,
) -> MetricDelta:
    before = None if baseline is None else float(baseline)
    after = None if candidate is None else float(candidate)
    delta = None if before is None or after is None else after - before
    ratio = None
    if before is not None and before != 0.0 and after is not None:
        ratio = after / before
    return MetricDelta(scope, metric, before, after, delta, ratio)
