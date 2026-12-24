"""Deterministic preflight drift reporting for bounded incident reproduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from recipe.common.observability.evidence.incidents.models import LoadEvidence
from recipe.common.observability.evidence.run_models import RunEvidenceManifest
from recipe.govern.observability.reproduction.models import ReproManifest

REPRO_PREFLIGHT_SCHEMA_VERSION = "repro-preflight/v1"
_DIMENSIONS = ("code", "plan", "datasets", "deployment", "load")


@dataclass(frozen=True, slots=True)
class ReproductionDrift:
    """One recorded/current mismatch within a named identity dimension."""

    field: str
    recorded: Any
    current: Any

    def to_dict(self) -> dict[str, object]:
        return {
            "field": self.field,
            "recorded": self.recorded,
            "current": self.current,
        }


@dataclass(frozen=True, slots=True)
class ReproductionDriftDimension:
    """Comparison result for one bounded preflight identity dimension."""

    name: str
    equivalent: bool
    differences: tuple[ReproductionDrift, ...]
    unavailable: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in _DIMENSIONS:
            raise ValueError(f"unsupported reproduction drift dimension: {self.name!r}")
        if self.equivalent != (not self.differences and not self.unavailable):
            raise ValueError("equivalent must reflect differences and unavailable fields")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "equivalent": self.equivalent,
            "differences": [item.to_dict() for item in self.differences],
            "unavailable": list(self.unavailable),
        }


@dataclass(frozen=True, slots=True)
class ReproductionPreflightReport:
    """Versioned report emitted before a reproduction Runtime is started."""

    original_run_id: str
    replay_run_id: str
    incident_id: str
    content_replay_ready: bool
    load_condition_reproduced: bool
    environment_equivalent: bool
    dimensions: tuple[ReproductionDriftDimension, ...]
    schema_version: str = REPRO_PREFLIGHT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        names = tuple(item.name for item in self.dimensions)
        if names != _DIMENSIONS:
            raise ValueError(f"dimensions must be ordered as {_DIMENSIONS!r}")
        load = next(item for item in self.dimensions if item.name == "load")
        if self.load_condition_reproduced != load.equivalent:
            raise ValueError("load_condition_reproduced must reflect the load dimension")
        equivalent = self.content_replay_ready and all(item.equivalent for item in self.dimensions)
        if self.environment_equivalent != equivalent:
            raise ValueError("environment_equivalent must reflect all preflight dimensions")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "original_run_id": self.original_run_id,
            "replay_run_id": self.replay_run_id,
            "incident_id": self.incident_id,
            "content_replay_ready": self.content_replay_ready,
            "load_condition_reproduced": self.load_condition_reproduced,
            "environment_equivalent": self.environment_equivalent,
            "dimensions": [item.to_dict() for item in self.dimensions],
        }


def compare_reproduction_environment(
    *,
    manifest: ReproManifest,
    replay_run_id: str,
    current: RunEvidenceManifest,
    current_load: LoadEvidence,
    content_replay_ready: bool,
) -> ReproductionPreflightReport:
    """Compare recorded and current identities without claiming unavailable equivalence."""

    missing = _missing_by_dimension((*manifest.missing, *current.missing))
    dimensions = (
        _compare_dimension(
            "code",
            manifest.code.to_dict(),
            current.code.to_dict(),
            unavailable=missing["code"],
        ),
        _compare_dimension(
            "plan",
            manifest.plan.to_dict(),
            current.plan.to_dict(),
            unavailable=missing["plan"],
        ),
        _compare_dimension(
            "datasets",
            {item.dataset_id: item.to_dict() for item in manifest.datasets},
            {item.dataset_id: item.to_dict() for item in current.datasets},
            unavailable=missing["datasets"],
        ),
        _compare_dimension(
            "deployment",
            manifest.deployment.to_dict(),
            current.deployment.to_dict(),
            unavailable=missing["deployment"],
        ),
        _compare_dimension(
            "load",
            manifest.load.to_dict(),
            current_load.to_dict(),
            unavailable=missing["load"],
        ),
    )
    load_equivalent = dimensions[-1].equivalent
    environment_equivalent = content_replay_ready and all(item.equivalent for item in dimensions)
    return ReproductionPreflightReport(
        original_run_id=manifest.original_run_id,
        replay_run_id=replay_run_id,
        incident_id=manifest.incident_id,
        content_replay_ready=content_replay_ready,
        load_condition_reproduced=load_equivalent,
        environment_equivalent=environment_equivalent,
        dimensions=dimensions,
    )


def _compare_dimension(
    name: str,
    recorded: object,
    current: object,
    *,
    unavailable: tuple[str, ...],
) -> ReproductionDriftDimension:
    recorded_values = _flatten(recorded)
    current_values = _flatten(current)
    differences = tuple(
        ReproductionDrift(
            field=field,
            recorded=recorded_values.get(field, "<missing>"),
            current=current_values.get(field, "<missing>"),
        )
        for field in sorted(set(recorded_values) | set(current_values))
        if recorded_values.get(field, "<missing>") != current_values.get(field, "<missing>")
    )
    return ReproductionDriftDimension(
        name=name,
        equivalent=not differences and not unavailable,
        differences=differences,
        unavailable=unavailable,
    )


def _flatten(value: object, *, prefix: str = "") -> dict[str, object]:
    if isinstance(value, dict):
        flattened: dict[str, object] = {}
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(value[key], prefix=child))
        return flattened
    if isinstance(value, (list, tuple)):
        flattened = {}
        for index, item in enumerate(value):
            child = f"{prefix}[{index}]"
            flattened.update(_flatten(item, prefix=child))
        if not value:
            flattened[prefix] = []
        return flattened
    return {prefix: value}


def _missing_by_dimension(items: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, set[str]] = {name: set() for name in _DIMENSIONS}
    for item in items:
        if item.startswith("code."):
            grouped["code"].add(item)
        elif item.startswith(("plan.", "canonical_recipe")):
            grouped["plan"].add(item)
        elif item.startswith(("dataset", "episode", "source")):
            grouped["datasets"].add(item)
        elif item.startswith(("deployment.", "topology.")):
            grouped["deployment"].add(item)
        elif item.startswith("load."):
            grouped["load"].add(item)
    return {name: tuple(sorted(values)) for name, values in grouped.items()}
