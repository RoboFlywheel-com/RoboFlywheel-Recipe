"""Versioned, bounded contracts for incident reproduction manifests."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

from recipe.common.observability.evidence.incidents.models import (
    EpisodeEvidence,
    FailureSignature,
    LoadEvidence,
    TopologyEvidence,
)
from recipe.common.observability.evidence.run_models import (
    DatasetIdentity,
    DeploymentIdentity,
    PlanIdentity,
    RuntimeCodeIdentity,
)
from recipe.govern.spec import GovernSpec

REPRO_MANIFEST_SCHEMA_VERSION = "repro-manifest/v1"
MAX_REPRO_EPISODES = 64
MAX_REPRO_EXPECTATIONS = 16
MAX_REPRO_MISSING_ITEMS = 128
MAX_REPRO_TEXT_CHARS = 4096
_SHA256_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")


@dataclass(frozen=True, slots=True)
class ReproSafetyLimits:
    max_episodes: int
    max_wall_time_seconds: float
    max_parallelism: int
    allow_gpu: bool

    def __post_init__(self) -> None:
        _positive_int(self.max_episodes, "max_episodes")
        if self.max_episodes > MAX_REPRO_EPISODES:
            raise ValueError(f"max_episodes exceeds limit {MAX_REPRO_EPISODES}")
        _positive_number(self.max_wall_time_seconds, "max_wall_time_seconds")
        _positive_int(self.max_parallelism, "max_parallelism")
        if not isinstance(self.allow_gpu, bool):
            raise TypeError("allow_gpu must be a boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "max_episodes": self.max_episodes,
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "max_parallelism": self.max_parallelism,
            "allow_gpu": self.allow_gpu,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ReproSafetyLimits:
        _exact(
            raw,
            {"max_episodes", "max_wall_time_seconds", "max_parallelism", "allow_gpu"},
            "repro safety limits",
        )
        return cls(
            max_episodes=_required_int(raw, "max_episodes"),
            max_wall_time_seconds=_required_number(raw, "max_wall_time_seconds"),
            max_parallelism=_required_int(raw, "max_parallelism"),
            allow_gpu=_required_bool(raw, "allow_gpu"),
        )


@dataclass(frozen=True, slots=True)
class ReproManifest:
    original_run_id: str
    incident_id: str
    created_at: str
    failure_signature: FailureSignature
    expected_triggers: tuple[str, ...]
    expected_failure_signatures: tuple[str, ...]
    episode_allowlist: tuple[EpisodeEvidence, ...]
    code: RuntimeCodeIdentity
    plan: PlanIdentity
    datasets: tuple[DatasetIdentity, ...]
    deployment: DeploymentIdentity
    load: LoadEvidence
    topology: TopologyEvidence
    canonical_recipe: dict[str, Any] | None
    replayable: bool
    safety_limits: ReproSafetyLimits
    missing: tuple[str, ...] = ()
    schema_version: str = REPRO_MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != REPRO_MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"unsupported repro manifest schema: {self.schema_version!r}")
        _text(self.original_run_id, "original_run_id")
        _text(self.incident_id, "incident_id")
        _timestamp(self.created_at, "created_at")
        if not isinstance(self.failure_signature, FailureSignature):
            raise TypeError("failure_signature must be a FailureSignature")
        _bounded_strings(self.expected_triggers, "expected_triggers", MAX_REPRO_EXPECTATIONS)
        _bounded_strings(
            self.expected_failure_signatures,
            "expected_failure_signatures",
            MAX_REPRO_EXPECTATIONS,
        )
        if not self.expected_triggers:
            raise ValueError("expected_triggers must not be empty")
        if not self.expected_failure_signatures:
            raise ValueError("expected_failure_signatures must not be empty")
        for digest in self.expected_failure_signatures:
            _digest(digest, "expected_failure_signature")
        if len(self.episode_allowlist) > MAX_REPRO_EPISODES:
            raise ValueError(f"episode_allowlist exceeds limit {MAX_REPRO_EPISODES}")
        if any(not isinstance(item, EpisodeEvidence) for item in self.episode_allowlist):
            raise TypeError("episode_allowlist must contain EpisodeEvidence values")
        episode_ids = [item.episode_uid for item in self.episode_allowlist]
        if len(episode_ids) != len(set(episode_ids)):
            raise ValueError("episode_allowlist contains duplicate episode_uid values")
        for name, value, expected in (
            ("code", self.code, RuntimeCodeIdentity),
            ("plan", self.plan, PlanIdentity),
            ("deployment", self.deployment, DeploymentIdentity),
            ("load", self.load, LoadEvidence),
            ("topology", self.topology, TopologyEvidence),
            ("safety_limits", self.safety_limits, ReproSafetyLimits),
        ):
            if not isinstance(value, expected):
                raise TypeError(f"{name} must be a {expected.__name__}")
        if not self.datasets or any(
            not isinstance(item, DatasetIdentity) for item in self.datasets
        ):
            raise ValueError("datasets must contain DatasetIdentity values")
        recipe = _canonical_recipe(self.canonical_recipe)
        object.__setattr__(self, "canonical_recipe", recipe)
        if not isinstance(self.replayable, bool):
            raise TypeError("replayable must be a boolean")
        _bounded_strings(self.missing, "missing", MAX_REPRO_MISSING_ITEMS)
        if len(self.episode_allowlist) > self.safety_limits.max_episodes:
            raise ValueError("episode_allowlist exceeds safety_limits.max_episodes")
        can_replay = bool(self.episode_allowlist) and recipe is not None
        if self.replayable != can_replay:
            raise ValueError(
                "replayable must be true exactly when canonical_recipe and episode_allowlist exist"
            )
        if self.replayable and {"canonical_recipe", "episode_allowlist"}.intersection(self.missing):
            raise ValueError("replayable manifest cannot mark replay inputs missing")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "original_run_id": self.original_run_id,
            "incident_id": self.incident_id,
            "created_at": self.created_at,
            "failure_signature": self.failure_signature.to_dict(),
            "expected_triggers": list(self.expected_triggers),
            "expected_failure_signatures": list(self.expected_failure_signatures),
            "episode_allowlist": [item.to_dict() for item in self.episode_allowlist],
            "code": self.code.to_dict(),
            "plan": self.plan.to_dict(),
            "datasets": [item.to_dict() for item in self.datasets],
            "deployment": self.deployment.to_dict(),
            "load": self.load.to_dict(),
            "topology": self.topology.to_dict(),
            "canonical_recipe": _json_copy(self.canonical_recipe),
            "replayable": self.replayable,
            "safety_limits": self.safety_limits.to_dict(),
            "missing": list(self.missing),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ReproManifest:
        fields = {
            "schema_version",
            "original_run_id",
            "incident_id",
            "created_at",
            "failure_signature",
            "expected_triggers",
            "expected_failure_signatures",
            "episode_allowlist",
            "code",
            "plan",
            "datasets",
            "deployment",
            "load",
            "topology",
            "canonical_recipe",
            "replayable",
            "safety_limits",
            "missing",
        }
        _exact(raw, fields, "repro manifest")
        return cls(
            schema_version=_required_string(raw, "schema_version"),
            original_run_id=_required_string(raw, "original_run_id"),
            incident_id=_required_string(raw, "incident_id"),
            created_at=_required_string(raw, "created_at"),
            failure_signature=FailureSignature.from_dict(
                _mapping(raw["failure_signature"], "failure_signature")
            ),
            expected_triggers=_string_tuple(raw["expected_triggers"], "expected_triggers"),
            expected_failure_signatures=_string_tuple(
                raw["expected_failure_signatures"], "expected_failure_signatures"
            ),
            episode_allowlist=tuple(
                EpisodeEvidence.from_dict(item)
                for item in _mapping_list(raw["episode_allowlist"], "episode_allowlist")
            ),
            code=RuntimeCodeIdentity.from_dict(_mapping(raw["code"], "code")),
            plan=PlanIdentity.from_dict(_mapping(raw["plan"], "plan")),
            datasets=tuple(
                DatasetIdentity.from_dict(item)
                for item in _mapping_list(raw["datasets"], "datasets")
            ),
            deployment=DeploymentIdentity.from_dict(_mapping(raw["deployment"], "deployment")),
            load=LoadEvidence.from_dict(_mapping(raw["load"], "load")),
            topology=TopologyEvidence.from_dict(_mapping(raw["topology"], "topology")),
            canonical_recipe=_optional_mapping(raw["canonical_recipe"], "canonical_recipe"),
            replayable=_required_bool(raw, "replayable"),
            safety_limits=ReproSafetyLimits.from_dict(
                _mapping(raw["safety_limits"], "safety_limits")
            ),
            missing=_string_tuple(raw["missing"], "missing"),
        )


def _canonical_recipe(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError("canonical_recipe must be an object or null")
    copied = _json_copy(value)
    if not isinstance(copied, dict):  # pragma: no cover - JSON object asserted above
        raise TypeError("canonical_recipe must be an object")
    canonical = GovernSpec.from_dict(copied).to_dict()
    canonical = _json_copy(canonical)
    if copied != canonical:
        raise ValueError("canonical_recipe must include canonical defaults")
    return cast(dict[str, Any], canonical)


def _json_copy(value: object) -> Any:
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise TypeError("canonical_recipe must contain only JSON-compatible values") from error


def _exact(raw: Mapping[str, object], fields: set[str], name: str) -> None:
    unknown = sorted(set(raw) - fields)
    missing = sorted(fields - set(raw))
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value) > MAX_REPRO_TEXT_CHARS:
        raise ValueError(f"{name} exceeds limit {MAX_REPRO_TEXT_CHARS}")


def _timestamp(value: str, name: str) -> None:
    _text(value, name)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{name} must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")


def _digest(value: str, name: str) -> None:
    if not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a sha256 digest")


def _bounded_strings(values: tuple[str, ...], name: str, limit: int) -> None:
    if not isinstance(values, tuple) or len(values) > limit:
        raise ValueError(f"{name} must be a tuple with at most {limit} entries")
    for value in values:
        _text(value, name)


def _positive_int(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_number(value: object, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be an object")
    return cast(Mapping[str, object], value)


def _optional_mapping(value: object, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return cast(dict[str, Any], dict(_mapping(value, name)))


def _mapping_list(value: object, name: str) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return tuple(_mapping(item, name) for item in value)


def _string_tuple(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise TypeError(f"{name} must be a list of strings")
    return tuple(cast(list[str], value))


def _required_string(raw: Mapping[str, object], name: str) -> str:
    value = raw[name]
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _required_int(raw: Mapping[str, object], name: str) -> int:
    value = raw[name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _required_number(raw: Mapping[str, object], name: str) -> float:
    value = raw[name]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    return float(value)


def _required_bool(raw: Mapping[str, object], name: str) -> bool:
    value = raw[name]
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value
