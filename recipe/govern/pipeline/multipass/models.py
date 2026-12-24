"""Stable control-plane records for committed multi-pass decisions and Pass 2 plans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import EpisodeScore, GovernanceAttribute, GovernanceScalar

DECISIONS_SCHEMA_VERSION = "1"
INLINE_PASS2_PLAN_SCHEMA_VERSION = "3"
PASS2_PLAN_SCHEMA_VERSION = "4"


def canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    """Serialize one control-plane object deterministically."""

    return canonical_bytes(value)


def digest_json(value: Mapping[str, object]) -> str:
    return digest(value)


class DecisionOutcome(str, Enum):
    KEEP = "keep"
    DROP = "drop"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ConvergeOutputs:
    """Immutable scalar outputs committed with one Episode decision."""

    scores: tuple[tuple[str, float], ...] = ()
    attributes: tuple[tuple[str, GovernanceScalar], ...] = ()

    def __post_init__(self) -> None:
        for name, _ in (*self.scores, *self.attributes):
            _require_string(name, "Converge output key")
        scores = tuple(
            (name, EpisodeScore(name=name, value=value, stage_name="converge").value)
            for name, value in self.scores
        )
        attributes = tuple(
            (name, GovernanceAttribute(name=name, value=value, stage_name="converge").value)
            for name, value in self.attributes
        )
        for kind, values in (("scores", scores), ("attributes", attributes)):
            names = [name for name, _ in values]
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate Converge {kind} key")
        object.__setattr__(self, "scores", tuple(sorted(scores)))
        object.__setattr__(self, "attributes", tuple(sorted(attributes)))

    @property
    def is_empty(self) -> bool:
        return not self.scores and not self.attributes

    def to_dict(self) -> dict[str, object]:
        return {"scores": dict(self.scores), "attributes": dict(self.attributes)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ConvergeOutputs:
        _require_exact_fields(raw, {"scores", "attributes"}, "Converge outputs")
        scores, attributes = raw["scores"], raw["attributes"]
        if not isinstance(scores, dict) or not isinstance(attributes, dict):
            raise ValueError("Converge scores and attributes must be objects")
        return cls(scores=tuple(scores.items()), attributes=tuple(attributes.items()))


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One canonical Converge decision keyed by frozen Episode identity."""

    dataset_id: str
    source_order: int
    episode_uid: str
    decision: DecisionOutcome
    reason_code: str
    group_id: str | None = None
    representative_uid: str | None = None
    outputs: ConvergeOutputs = field(default_factory=ConvergeOutputs)

    def __post_init__(self) -> None:
        _require_string(self.dataset_id, "dataset_id")
        _require_non_negative_integer(self.source_order, "source_order")
        _require_string(self.episode_uid, "episode_uid")
        _require_string(self.reason_code, "reason_code")
        if self.group_id is not None:
            _require_string(self.group_id, "group_id")
        if self.representative_uid is not None:
            _require_string(self.representative_uid, "representative_uid")
        if not isinstance(self.outputs, ConvergeOutputs):
            raise TypeError("decision outputs must be ConvergeOutputs")

    @property
    def key(self) -> tuple[str, int, str]:
        return self.dataset_id, self.source_order, self.episode_uid

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "decision": self.decision.value,
            "episode_uid": self.episode_uid,
            "group_id": self.group_id,
            "reason_code": self.reason_code,
            "representative_uid": self.representative_uid,
            "source_order": self.source_order,
            **({"outputs": self.outputs.to_dict()} if not self.outputs.is_empty else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DecisionRecord:
        _require_exact_fields(
            raw,
            {
                "dataset_id",
                "decision",
                "episode_uid",
                "group_id",
                "reason_code",
                "representative_uid",
                "source_order",
            }.union({"outputs"} if "outputs" in raw else set()),
            "decision record",
        )
        try:
            return cls(
                dataset_id=cast(str, raw["dataset_id"]),
                source_order=cast(int, raw["source_order"]),
                episode_uid=cast(str, raw["episode_uid"]),
                decision=DecisionOutcome(raw["decision"]),
                reason_code=cast(str, raw["reason_code"]),
                group_id=cast(str | None, raw["group_id"]),
                representative_uid=cast(str | None, raw["representative_uid"]),
                outputs=(
                    _parse_converge_outputs(raw["outputs"])
                    if "outputs" in raw
                    else ConvergeOutputs()
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid decision record: {error}") from error


@dataclass(frozen=True, slots=True)
class ControlShard:
    """One immutable JSONL shard referenced by a committed manifest."""

    logical_shard_id: str
    path: str
    dataset_id: str
    row_count: int
    byte_count: int
    sha256: str
    first_source_order: int
    last_source_order: int

    def __post_init__(self) -> None:
        for name, value in (
            ("logical_shard_id", self.logical_shard_id),
            ("path", self.path),
            ("dataset_id", self.dataset_id),
            ("sha256", self.sha256),
        ):
            _require_string(value, name)
        _require_positive_integer(self.row_count, "row_count")
        _require_positive_integer(self.byte_count, "byte_count")
        _require_non_negative_integer(self.first_source_order, "first_source_order")
        _require_non_negative_integer(self.last_source_order, "last_source_order")
        if self.first_source_order > self.last_source_order:
            raise ValueError("first_source_order must not exceed last_source_order")

    def to_dict(self) -> dict[str, object]:
        return {
            "byte_count": self.byte_count,
            "dataset_id": self.dataset_id,
            "first_source_order": self.first_source_order,
            "last_source_order": self.last_source_order,
            "logical_shard_id": self.logical_shard_id,
            "path": self.path,
            "row_count": self.row_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ControlShard:
        _require_exact_fields(
            raw,
            {
                "byte_count",
                "dataset_id",
                "first_source_order",
                "last_source_order",
                "logical_shard_id",
                "path",
                "row_count",
                "sha256",
            },
            "control shard",
        )
        try:
            return cls(**cast(dict[str, Any], dict(raw)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid control shard: {error}") from error


@dataclass(frozen=True, slots=True)
class DecisionsManifest:
    """Committed identity and coverage summary for Converge decisions."""

    run_id: str
    segment: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    total_count: int
    keep_count: int
    drop_count: int
    failed_count: int
    shards: tuple[ControlShard, ...]
    schema_version: str = DECISIONS_SCHEMA_VERSION
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        _validate_manifest_common(self)
        if self.schema_version != DECISIONS_SCHEMA_VERSION:
            raise ValueError(f"unsupported decisions schema_version {self.schema_version!r}")
        if self.keep_count + self.drop_count + self.failed_count != self.total_count:
            raise ValueError("decision counts must sum to total_count")
        expected = self.compute_digest()
        if self.manifest_digest and self.manifest_digest != expected:
            raise ValueError(
                "decisions manifest_digest does not match manifest contents: "
                f"stored_manifest_digest={self.manifest_digest!r}, "
                f"computed_manifest_digest={expected!r}"
            )
        object.__setattr__(self, "manifest_digest", expected)

    def payload(self) -> dict[str, object]:
        return {
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "drop_count": self.drop_count,
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "failed_count": self.failed_count,
            "keep_count": self.keep_count,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "shards": [shard.to_dict() for shard in self.shards],
            "total_count": self.total_count,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "manifest_digest": self.manifest_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DecisionsManifest:
        required = {
            "dataset_catalog_digest",
            "drop_count",
            "episode_index_manifest_digest",
            "failed_count",
            "keep_count",
            "manifest_digest",
            "run_id",
            "schema_version",
            "segment",
            "shards",
            "total_count",
        }
        _require_exact_fields(raw, required, "decisions manifest")
        shards = raw["shards"]
        if not isinstance(shards, list) or any(not isinstance(item, Mapping) for item in shards):
            raise ValueError("decisions manifest shards must be a list of mappings")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                dataset_catalog_digest=cast(str, raw["dataset_catalog_digest"]),
                episode_index_manifest_digest=cast(str, raw["episode_index_manifest_digest"]),
                total_count=cast(int, raw["total_count"]),
                keep_count=cast(int, raw["keep_count"]),
                drop_count=cast(int, raw["drop_count"]),
                failed_count=cast(int, raw["failed_count"]),
                shards=tuple(ControlShard.from_dict(item) for item in shards),
                schema_version=cast(str, raw["schema_version"]),
                manifest_digest=cast(str, raw["manifest_digest"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid decisions manifest: {error}") from error


@dataclass(frozen=True, slots=True)
class Pass2PlanRecord:
    """Full-coverage Pass 2 disposition consumed by distributed workers."""

    dataset_id: str
    source_order: int
    episode_uid: str
    frame_count: int
    task_names: tuple[str, ...]
    source_task_id: str
    decision: DecisionOutcome
    reason_code: str
    episode_index_partition: int
    task_indices: tuple[int, ...] | None = None
    data_version: str | None = None
    data_size_bytes: int | None = None
    data_sha256: str | None = None
    source_episode_index: int | None = None
    outputs: ConvergeOutputs = field(default_factory=ConvergeOutputs)
    decision_ref: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _require_string(self.dataset_id, "dataset_id")
        _require_string(self.episode_uid, "episode_uid")
        _require_string(self.source_task_id, "source_task_id")
        _require_string(self.reason_code, "reason_code")
        if self.source_episode_index is not None:
            _require_non_negative_integer(self.source_episode_index, "source_episode_index")
        if not isinstance(self.outputs, ConvergeOutputs):
            raise TypeError("Pass2 outputs must be ConvergeOutputs")
        if self.decision_ref is not None:
            if (
                not isinstance(self.decision_ref, tuple)
                or len(self.decision_ref) != 2
                or any(type(index) is not int or index < 0 for index in self.decision_ref)
            ):
                raise ValueError("Pass2 decision_ref must contain a non-negative shard and row")
            if not self.outputs.is_empty:
                raise ValueError("Pass2 decision_ref conflicts with inline outputs")
        if self.data_version is not None:
            _require_string(self.data_version, "data_version")
        if self.data_size_bytes is not None:
            _require_non_negative_integer(self.data_size_bytes, "data_size_bytes")
        if self.data_sha256 is not None and (
            not isinstance(self.data_sha256, str)
            or len(self.data_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.data_sha256)
        ):
            raise ValueError("data_sha256 must be a lowercase SHA256 digest")
        if any(not isinstance(item, str) or not item.strip() for item in self.task_names):
            raise ValueError("task_names must contain non-empty strings")
        if len(self.task_names) != len(dict.fromkeys(self.task_names)):
            raise ValueError("task_names must not contain duplicates")
        if self.task_indices is not None and (
            not isinstance(self.task_indices, tuple)
            or any(type(index) is not int or index < 0 for index in self.task_indices)
            or len(self.task_indices) != len(set(self.task_indices))
        ):
            raise ValueError("task_indices must be unique non-negative integers")
        for name, value in (
            ("source_order", self.source_order),
            ("frame_count", self.frame_count),
            ("episode_index_partition", self.episode_index_partition),
        ):
            _require_non_negative_integer(value, name)

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision.value,
            "dataset_id": self.dataset_id,
            "episode_index_partition": self.episode_index_partition,
            "episode_uid": self.episode_uid,
            "frame_count": self.frame_count,
            "reason_code": self.reason_code,
            "source_order": self.source_order,
            **(
                {"source_episode_index": self.source_episode_index}
                if self.source_episode_index is not None
                else {}
            ),
            "source_task_id": self.source_task_id,
            "task_names": list(self.task_names),
            **({"task_indices": list(self.task_indices)} if self.task_indices is not None else {}),
            **({"data_version": self.data_version} if self.data_version is not None else {}),
            **(
                {"data_size_bytes": self.data_size_bytes}
                if self.data_size_bytes is not None
                else {}
            ),
            **({"data_sha256": self.data_sha256} if self.data_sha256 is not None else {}),
            **({"decision_ref": list(self.decision_ref)} if self.decision_ref is not None else {}),
            **({"outputs": self.outputs.to_dict()} if not self.outputs.is_empty else {}),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Pass2PlanRecord:
        expected = {
            "decision",
            "dataset_id",
            "episode_index_partition",
            "episode_uid",
            "frame_count",
            "reason_code",
            "source_order",
            "source_task_id",
        }
        if "task_names" in raw:
            expected.add("task_names")
        if "task_indices" in raw:
            expected.add("task_indices")
        expected.update(
            {
                "data_version",
                "data_size_bytes",
                "data_sha256",
                "source_episode_index",
                "outputs",
                "decision_ref",
            }.intersection(raw)
        )
        _require_exact_fields(raw, expected, "Pass2Plan record")
        task_names_raw = raw.get("task_names", [])
        if not isinstance(task_names_raw, list) or any(
            not isinstance(item, str) for item in task_names_raw
        ):
            raise ValueError("Pass2Plan task_names must be a list of strings")
        decision_ref = None
        if "decision_ref" in raw:
            location = raw["decision_ref"]
            if not isinstance(location, list) or len(location) != 2:
                raise ValueError("Pass2 decision_ref must contain a shard and row")
            decision_ref = (location[0], location[1])
        indices = raw.get("task_indices")
        if indices is not None and not isinstance(indices, list):
            raise ValueError("Pass2Plan task_indices must be a list")
        try:
            return cls(
                dataset_id=cast(str, raw["dataset_id"]),
                source_order=cast(int, raw["source_order"]),
                source_episode_index=cast(int | None, raw.get("source_episode_index")),
                episode_uid=cast(str, raw["episode_uid"]),
                frame_count=cast(int, raw["frame_count"]),
                task_names=tuple(task_names_raw),
                task_indices=None if indices is None else tuple(indices),
                data_version=cast(str | None, raw.get("data_version")),
                data_size_bytes=cast(int | None, raw.get("data_size_bytes")),
                data_sha256=cast(str | None, raw.get("data_sha256")),
                source_task_id=cast(str, raw["source_task_id"]),
                decision=DecisionOutcome(raw["decision"]),
                reason_code=cast(str, raw["reason_code"]),
                episode_index_partition=cast(int, raw["episode_index_partition"]),
                decision_ref=decision_ref,
                outputs=(
                    _parse_converge_outputs(raw["outputs"])
                    if "outputs" in raw
                    else ConvergeOutputs()
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Pass2Plan record: {error}") from error


def _parse_converge_outputs(raw: object) -> ConvergeOutputs:
    if not isinstance(raw, Mapping):
        raise ValueError("Converge outputs must be an object")
    return ConvergeOutputs.from_dict(raw)


@dataclass(frozen=True, slots=True)
class Pass2PlanManifest:
    """Committed full-coverage Pass 2 source and governance plan."""

    run_id: str
    segment: str
    decisions_manifest_digest: str
    dataset_catalog_digest: str
    episode_index_manifest_digest: str
    total_count: int
    keep_count: int
    drop_count: int
    failed_count: int
    shards: tuple[ControlShard, ...]
    partial_policy: str = "quarantine"
    schema_version: str = PASS2_PLAN_SCHEMA_VERSION
    manifest_digest: str = ""

    def __post_init__(self) -> None:
        _validate_manifest_common(self)
        _require_string(self.decisions_manifest_digest, "decisions_manifest_digest")
        if self.schema_version not in {INLINE_PASS2_PLAN_SCHEMA_VERSION, PASS2_PLAN_SCHEMA_VERSION}:
            raise ValueError(f"unsupported Pass2Plan schema_version {self.schema_version!r}")
        if self.partial_policy != "quarantine":
            raise ValueError("only partial_policy='quarantine' is supported")
        if self.keep_count + self.drop_count + self.failed_count != self.total_count:
            raise ValueError("Pass2Plan counts must cover every frozen Episode")
        if sum(shard.row_count for shard in self.shards) != self.total_count:
            raise ValueError("Pass2Plan shard rows must equal total_count")
        expected = self.compute_digest()
        if self.manifest_digest and self.manifest_digest != expected:
            raise ValueError(
                "Pass2Plan manifest_digest does not match manifest contents: "
                f"stored_manifest_digest={self.manifest_digest!r}, "
                f"computed_manifest_digest={expected!r}"
            )
        object.__setattr__(self, "manifest_digest", expected)

    def payload(self) -> dict[str, object]:
        return {
            "dataset_catalog_digest": self.dataset_catalog_digest,
            "decisions_manifest_digest": self.decisions_manifest_digest,
            "drop_count": self.drop_count,
            "episode_index_manifest_digest": self.episode_index_manifest_digest,
            "failed_count": self.failed_count,
            "keep_count": self.keep_count,
            "partial_policy": self.partial_policy,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "shards": [shard.to_dict() for shard in self.shards],
            "total_count": self.total_count,
        }

    def compute_digest(self) -> str:
        return digest_json(self.payload())

    def to_dict(self) -> dict[str, object]:
        return {**self.payload(), "manifest_digest": self.manifest_digest}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> Pass2PlanManifest:
        required = {
            "dataset_catalog_digest",
            "decisions_manifest_digest",
            "drop_count",
            "episode_index_manifest_digest",
            "failed_count",
            "keep_count",
            "manifest_digest",
            "partial_policy",
            "run_id",
            "schema_version",
            "segment",
            "shards",
            "total_count",
        }
        _require_exact_fields(raw, required, "Pass2Plan manifest")
        shards = raw["shards"]
        if not isinstance(shards, list) or any(not isinstance(item, Mapping) for item in shards):
            raise ValueError("Pass2Plan manifest shards must be a list of mappings")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                decisions_manifest_digest=cast(str, raw["decisions_manifest_digest"]),
                dataset_catalog_digest=cast(str, raw["dataset_catalog_digest"]),
                episode_index_manifest_digest=cast(str, raw["episode_index_manifest_digest"]),
                total_count=cast(int, raw["total_count"]),
                keep_count=cast(int, raw["keep_count"]),
                drop_count=cast(int, raw["drop_count"]),
                failed_count=cast(int, raw["failed_count"]),
                shards=tuple(ControlShard.from_dict(item) for item in shards),
                partial_policy=cast(str, raw["partial_policy"]),
                schema_version=cast(str, raw["schema_version"]),
                manifest_digest=cast(str, raw["manifest_digest"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid Pass2Plan manifest: {error}") from error


class Pass2PlanningError(DataInvariantError):
    """Raised after a durable Pass 2 planning diagnostic has been written."""

    def __init__(self, message: str, *, diagnostic_path: str) -> None:
        self.diagnostic_path = diagnostic_path
        super().__init__(f"{message}; diagnostic={diagnostic_path}")


def _validate_manifest_common(value: DecisionsManifest | Pass2PlanManifest) -> None:
    for name in (
        "run_id",
        "segment",
        "dataset_catalog_digest",
        "episode_index_manifest_digest",
        "schema_version",
    ):
        _require_string(cast(str, getattr(value, name)), name)
    for name in ("total_count", "keep_count", "drop_count", "failed_count"):
        _require_non_negative_integer(cast(int, getattr(value, name)), name)
    logical_ids = [shard.logical_shard_id for shard in value.shards]
    if len(logical_ids) != len(set(logical_ids)):
        raise ValueError("manifest contains duplicate logical_shard_id values")


def _require_exact_fields(raw: Mapping[str, object], expected: set[str], name: str) -> None:
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown fields: {', '.join(unknown)}")
        raise ValueError(f"invalid {name}: {'; '.join(details)}")


def _require_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_non_negative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _require_positive_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
