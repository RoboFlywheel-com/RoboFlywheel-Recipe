"""Backend-independent core models for episode-centric governance."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, TypeAlias

from recipe.common.core.contracts import canonical_text
from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.dataset_outputs import DatasetOutputFallback, DatasetOutputValue
from recipe.common.core.errors import EpisodeStateError
from recipe.common.core.fields import EpisodeFields
from recipe.common.storage.models import ArtifactIdentity, ArtifactRef

DATASET_MANIFEST_SCHEMA_VERSION = "1"


class EpisodeActivity(str, Enum):
    """Whether an episode remains eligible for subsequent processing."""

    ACTIVE = "active"
    INACTIVE = "inactive"


class GovernanceOutcome(str, Enum):
    """A stage result without imposing business categories on operators."""

    PASSED = "passed"
    FILTERED = "filtered"
    FAILED = "failed"
    SKIPPED = "skipped"


def _require_non_empty(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} must not be empty")


def _require_sha256(value: str, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be lowercase SHA-256")


def _require_relative_path(value: str, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or PurePosixPath(value).is_absolute()
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or "\\" in value
    ):
        raise ValueError(f"{field_name} must be a safe relative path")


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """Stable identity and enumeration boundary for one source dataset.

    S1a discovery establishes the URI boundary and leaves
    ``expected_episode_count`` unknown. S1b fills that count after validating
    the source index, without changing ``dataset_id``.
    """

    format_name: str
    dataset_uri: str
    episode_index_uri: str
    schema_version: str = DATASET_MANIFEST_SCHEMA_VERSION
    expected_episode_count: int | None = None
    allow_sparse_episode_indices: bool = False
    dataset_id: str = field(init=False)

    def __post_init__(self) -> None:
        _require_non_empty(self.format_name, "format_name")
        _require_non_empty(self.dataset_uri, "dataset_uri")
        _require_non_empty(self.episode_index_uri, "episode_index_uri")
        _require_non_empty(self.schema_version, "schema_version")
        if type(self.allow_sparse_episode_indices) is not bool:
            raise ValueError("allow_sparse_episode_indices must be boolean")
        if self.expected_episode_count is not None and (
            not isinstance(self.expected_episode_count, int)
            or isinstance(self.expected_episode_count, bool)
            or self.expected_episode_count < 0
        ):
            raise ValueError("expected_episode_count must be a non-negative integer or null")

        identity = canonical_digest(
            {"dataset_uri": self.dataset_uri, "format_name": self.format_name}
        )
        object.__setattr__(self, "dataset_id", f"dataset_{identity[:32]}")

    def to_dict(self) -> dict[str, str | int | None]:
        """Return the current minimal manifest as stable JSON-compatible data."""

        return {
            "dataset_id": self.dataset_id,
            "dataset_uri": self.dataset_uri,
            "episode_index_uri": self.episode_index_uri,
            "expected_episode_count": self.expected_episode_count,
            **({"allow_sparse_episode_indices": True} if self.allow_sparse_episode_indices else {}),
            "format_name": self.format_name,
            "schema_version": self.schema_version,
        }

    def to_json(self) -> str:
        """Serialize the manifest deterministically for persistence and hashing."""

        return canonical_text(self.to_dict())


@dataclass(frozen=True, slots=True)
class SourceRef:
    """Structured and deterministically serializable source lineage.

    ``episode_key`` identifies one episode within ``dataset_uri`` while
    ``source_order`` preserves the source dataset's ordering independently of
    distributed task execution order.
    """

    format_name: str
    dataset_uri: str
    episode_key: str
    source_order: int
    data_path: str | None = None
    data_version: str | None = None
    data_size_bytes: int | None = None
    data_sha256: str | None = None
    media_refs: tuple[tuple[str, str, int, str | None], ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty(self.format_name, "format_name")
        _require_non_empty(self.dataset_uri, "dataset_uri")
        _require_non_empty(self.episode_key, "episode_key")
        if self.source_order < 0:
            raise ValueError("source_order must be non-negative")
        if self.data_path is not None:
            _require_non_empty(self.data_path, "data_path")
        if self.data_version is not None:
            _require_non_empty(self.data_version, "data_version")
        if self.data_size_bytes is not None and (
            not isinstance(self.data_size_bytes, int)
            or isinstance(self.data_size_bytes, bool)
            or self.data_size_bytes < 0
        ):
            raise ValueError("data_size_bytes must be non-negative")
        if self.data_sha256 is not None:
            _require_sha256(self.data_sha256, "data_sha256")
        if len({item[0] for item in self.media_refs}) != len(self.media_refs):
            raise ValueError("media_refs must have unique relative paths")
        for path, version, size, checksum in self.media_refs:
            _require_relative_path(path, "media path")
            _require_non_empty(version, "media version")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValueError("media size must be non-negative")
            if checksum is not None:
                _require_sha256(checksum, "media sha256")

    def to_dict(self) -> dict[str, str | int | None]:
        """Return the stable public lineage contract."""

        return self.lineage_dict()

    def to_plan_dict(self) -> dict[str, object]:
        """Include frozen source identities in the internal executable plan."""

        result: dict[str, object] = dict(self.lineage_dict())
        if self.data_version is not None:
            result["data_version"] = self.data_version
        if self.data_size_bytes is not None:
            result["data_size_bytes"] = self.data_size_bytes
        if self.data_sha256 is not None:
            result["data_sha256"] = self.data_sha256
        if self.media_refs:
            result["media_refs"] = [
                {"path": path, "version": version, "size_bytes": size, "sha256": checksum}
                for path, version, size, checksum in self.media_refs
            ]
        return result

    def lineage_dict(self) -> dict[str, str | int | None]:
        """Return stable Episode lineage coordinates without cache source metadata."""

        return {
            "data_path": self.data_path,
            "dataset_uri": self.dataset_uri,
            "episode_key": self.episode_key,
            "format_name": self.format_name,
            "source_order": self.source_order,
        }

    def to_json(self) -> str:
        """Serialize with canonical ordering for hashing and persistence."""

        return canonical_text(self.to_dict())

    @property
    def source_episode_index(self) -> int:
        """Natural source index for UID and annotation joins, independent of scheduling."""
        if (
            self.format_name == "lerobot_v21"
            and self.episode_key.isascii()
            and self.episode_key.isdecimal()
        ):
            index = int(self.episode_key)
            if self.episode_key == str(index):
                return index
        return self.source_order

    @property
    def fingerprint(self) -> str:
        """Return a stable SHA-256 digest for deterministic naming."""
        identity = self.lineage_dict()
        identity["source_order"] = self.source_episode_index
        return canonical_digest(identity)


@dataclass(frozen=True, slots=True)
class EpisodeRef:
    """Lightweight reference with optional Dataset-local task indices, outside UID identity."""

    episode_uid: str
    source_ref: SourceRef
    frame_count: int | None = None
    task_names: tuple[str, ...] = ()
    task_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.episode_uid, "episode_uid")
        if self.frame_count is not None and self.frame_count < 0:
            raise ValueError("frame_count must be non-negative")
        object.__setattr__(self, "task_names", _canonical_task_names(self.task_names))
        if self.task_indices is not None:
            if not isinstance(self.task_indices, tuple) or any(
                type(index) is not int or index < 0 for index in self.task_indices
            ):
                raise ValueError("task_indices must be a tuple of non-negative integers or None")
            if len(set(self.task_indices)) != len(self.task_indices):
                raise ValueError("task_indices must not contain duplicates")

    @classmethod
    def from_source(
        cls,
        source_ref: SourceRef,
        *,
        frame_count: int | None = None,
        task_names: tuple[str, ...] = (),
        task_indices: tuple[int, ...] | None = None,
    ) -> EpisodeRef:
        """Build a deterministic episode identity from its structured lineage."""

        episode_uid = f"ep_{source_ref.fingerprint[:32]}"
        return cls(
            episode_uid=episode_uid,
            source_ref=source_ref,
            frame_count=frame_count,
            task_names=task_names,
            task_indices=task_indices,
        )


def _canonical_task_names(values: Iterable[object]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError("task_names must be a tuple of strings")
    result: list[str] = []
    observed: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise TypeError("task_names must contain strings")
        normalized = value.strip()
        if not normalized:
            raise ValueError("task_names must contain non-empty strings")
        if normalized not in observed:
            observed.add(normalized)
            result.append(normalized)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class GovernanceRecord:
    """One stage-level governance fact associated with an episode."""

    stage_name: str
    outcome: GovernanceOutcome
    message: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.stage_name, "stage_name")
        if self.message is not None:
            _require_non_empty(self.message, "message")


@dataclass(frozen=True, slots=True)
class EpisodeTag:
    """One stage-attributed boolean governance tag."""

    name: str
    stage_name: str

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "name")
        _require_non_empty(self.stage_name, "stage_name")

    @property
    def identity(self) -> tuple[str, str]:
        return self.name, self.stage_name


@dataclass(frozen=True, slots=True)
class EpisodeScore:
    """One structured numeric governance score attached to an Episode."""

    name: str
    value: float
    stage_name: str
    operator_name: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "name")
        _require_non_empty(self.stage_name, "stage_name")
        if self.operator_name is not None:
            _require_non_empty(self.operator_name, "operator_name")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise ValueError("value must be a finite number")
        normalized = float(self.value)
        if not math.isfinite(normalized):
            raise ValueError("value must be a finite number")
        object.__setattr__(self, "value", normalized)

    @property
    def identity(self) -> tuple[str, str, str]:
        """Return the stable identity used to reject ambiguous duplicates."""

        return (self.name, self.stage_name, self.operator_name or "")


GovernanceScalar: TypeAlias = str | int | float | bool


@dataclass(frozen=True, slots=True)
class GovernanceAttribute:
    """One typed scalar governance fact suitable for filtering and grouping."""

    name: str
    value: GovernanceScalar
    stage_name: str

    def __post_init__(self) -> None:
        _require_non_empty(self.name, "name")
        _require_non_empty(self.stage_name, "stage_name")
        value = self.value
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError("value must be a string, integer, finite float, or boolean")
        if isinstance(value, str):
            _require_non_empty(value, "value")
        elif (
            isinstance(value, int)
            and not isinstance(value, bool)
            and not -(1 << 63) <= value < (1 << 63)
        ):
            raise ValueError("integer value must fit int64")
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("value must be a string, integer, finite float, or boolean")

    @property
    def identity(self) -> tuple[str, str]:
        return (self.name, self.stage_name)


class MediaMaterializationTier(str, Enum):
    """Backend-neutral residency tier for a reconstructable media copy."""

    LOCAL_FILE = "local_file"
    SHARED_FILE = "shared_file"
    RAY_MEMORY = "ray_memory"


@dataclass(frozen=True, slots=True)
class MaterializedFileIdentity:
    """File size and optional source identity without rereading media bytes."""

    size_bytes: int
    sha256: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.size_bytes, bool) or self.size_bytes < 0:
            raise ValueError("materialized file size_bytes must be non-negative")
        if self.sha256 is not None and not isinstance(self.sha256, str):
            raise TypeError("materialized file sha256 must be a string or None")


@dataclass(frozen=True, slots=True)
class MaterializationRef:
    """Revalidatable runtime association to one materialized media copy."""

    tier: MediaMaterializationTier
    store_id: str
    locator: str
    identity: ArtifactIdentity | MaterializedFileIdentity
    node_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tier, MediaMaterializationTier):
            raise TypeError("tier must be a MediaMaterializationTier")
        _require_non_empty(self.store_id, "store_id")
        _require_non_empty(self.locator, "locator")
        if not isinstance(self.identity, (ArtifactIdentity, MaterializedFileIdentity)):
            raise TypeError("identity must be an ArtifactIdentity or MaterializedFileIdentity")
        if self.node_id is not None:
            _require_non_empty(self.node_id, "node_id")
        if self.tier is MediaMaterializationTier.LOCAL_FILE and self.node_id is None:
            raise ValueError("local_file materializations require node_id")
        if self.tier is not MediaMaterializationTier.LOCAL_FILE and self.node_id is not None:
            raise ValueError("only local_file materializations may declare node_id")

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the replacement key for one residency location."""

        return (self.tier.value, self.store_id, self.node_id or "")


@dataclass(frozen=True, slots=True)
class EpisodeMedia:
    """One native media entry and its reconstructable runtime copies."""

    source_ref: ArtifactRef
    materializations: tuple[MaterializationRef, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.source_ref, ArtifactRef):
            raise TypeError("source_ref must be an ArtifactRef")
        if any(not isinstance(item, MaterializationRef) for item in self.materializations):
            raise TypeError("materializations must contain MaterializationRef values")
        keys = [item.key for item in self.materializations]
        if len(keys) != len(set(keys)):
            raise ValueError("materializations contain duplicate residency keys")

    def with_materialization(self, materialization: MaterializationRef) -> EpisodeMedia:
        """Return a copy with the latest association for one residency key."""

        if not isinstance(materialization, MaterializationRef):
            raise TypeError("materialization must be a MaterializationRef")
        retained = [item for item in self.materializations if item.key != materialization.key]
        retained.append(materialization)
        return EpisodeMedia(
            source_ref=self.source_ref,
            materializations=tuple(sorted(retained, key=lambda item: item.key)),
        )


@dataclass(slots=True)
class Episode:
    """Minimum unit of governance, scheduling, retry, lineage, and snapshots."""

    ref: EpisodeRef
    fields: MutableMapping[str, Any] = field(default_factory=EpisodeFields)
    media: dict[str, EpisodeMedia] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_episode_uid: str | None = None
    activity: EpisodeActivity = EpisodeActivity.ACTIVE
    tags: set[str] = field(default_factory=set)
    tag_records: list[EpisodeTag] = field(default_factory=list)
    scores: list[EpisodeScore] = field(default_factory=list)
    attributes: list[GovernanceAttribute] = field(default_factory=list)
    governance: list[GovernanceRecord] = field(default_factory=list)
    dataset_outputs: dict[str, DatasetOutputValue] = field(default_factory=dict)
    skip_remaining_stage: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.fields, EpisodeFields):
            if not isinstance(self.fields, Mapping):
                raise TypeError("fields must be a mapping")
            self.fields = EpisodeFields(self.fields)

    @property
    def episode_uid(self) -> str:
        return self.ref.episode_uid

    @property
    def source_ref(self) -> SourceRef:
        return self.ref.source_ref

    @property
    def is_active(self) -> bool:
        return self.activity is EpisodeActivity.ACTIVE

    @property
    def terminal_outcome(self) -> GovernanceOutcome:
        """Return the episode decision without letting downstream skips overwrite it."""

        for record in reversed(self.governance):
            if record.outcome in (GovernanceOutcome.FILTERED, GovernanceOutcome.FAILED):
                return record.outcome
        if self.skip_remaining_stage is not None:
            return GovernanceOutcome.SKIPPED
        if self.is_active:
            return GovernanceOutcome.PASSED
        if self.governance:
            return self.governance[-1].outcome
        return GovernanceOutcome.PASSED

    def record_passed(self, stage_name: str, message: str | None = None) -> None:
        """Record successful processing while the episode is active."""

        self._require_active("record a passed result")
        self.governance.append(GovernanceRecord(stage_name, GovernanceOutcome.PASSED, message))

    def add_tag(self, tag: str, *, stage_name: str | None = None) -> None:
        """Attach a tag and preserve its producer Stage when supplied."""

        _require_non_empty(tag, "tag")
        self.tags.add(tag)
        if stage_name is None:
            return
        record = EpisodeTag(tag, stage_name)
        if any(existing.identity == record.identity for existing in self.tag_records):
            return
        self.tag_records.append(record)

    def record_score(
        self,
        name: str,
        value: float,
        *,
        stage_name: str,
        operator_name: str | None = None,
    ) -> None:
        """Attach one attributed score without silently replacing the same identity."""

        score = EpisodeScore(
            name=name,
            value=value,
            stage_name=stage_name,
            operator_name=operator_name,
        )
        if any(existing.identity == score.identity for existing in self.scores):
            raise ValueError(f"duplicate Episode score identity: {score.identity!r}")
        self.scores.append(score)

    def record_attribute(
        self,
        name: str,
        value: GovernanceScalar,
        *,
        stage_name: str,
    ) -> None:
        """Attach one attributed scalar without silently replacing it."""

        attribute = GovernanceAttribute(name=name, value=value, stage_name=stage_name)
        if any(existing.identity == attribute.identity for existing in self.attributes):
            raise ValueError(f"duplicate Episode attribute identity: {attribute.identity!r}")
        self.attributes.append(attribute)

    def set_dataset_output(
        self,
        key: str,
        *,
        stage_name: str,
        value: object | None = None,
        media_path: str | None = None,
        artifact_ref: ArtifactRef | None = None,
        fallback: DatasetOutputFallback | None = None,
    ) -> None:
        """Attach one Stage-produced value without exposing target layout or Store policy."""

        output = DatasetOutputValue(
            key=key,
            stage_name=stage_name,
            value=value,
            media_path=media_path,
            artifact_ref=artifact_ref,
            fallback=fallback,
        )
        if key in self.dataset_outputs:
            raise ValueError(f"duplicate Dataset output key for Episode: {key!r}")
        self.dataset_outputs[key] = output

    def mark_filtered(self, stage_name: str, reason: str) -> None:
        """Persist a business filter decision and make the episode inactive."""

        self._require_active("filter the episode")
        self.activity = EpisodeActivity.INACTIVE
        self.governance.append(GovernanceRecord(stage_name, GovernanceOutcome.FILTERED, reason))

    def mark_failed(self, stage_name: str, message: str) -> None:
        """Persist an execution/data failure separately from business filtering."""

        self._require_active("fail the episode")
        self.activity = EpisodeActivity.INACTIVE
        self.governance.append(GovernanceRecord(stage_name, GovernanceOutcome.FAILED, message))

    def record_skipped(self, stage_name: str, reason: str) -> None:
        """Record that a stage did not run for this episode."""

        self.governance.append(GovernanceRecord(stage_name, GovernanceOutcome.SKIPPED, reason))

    def mark_remaining_skipped(self, stage_name: str, reason: str) -> None:
        """Stop this Govern's computation while preserving its distinct skip decision."""
        self._require_active("skip remaining computation")
        self.skip_remaining_stage = stage_name
        self.activity = EpisodeActivity.INACTIVE
        self.record_skipped(stage_name, reason)

    def _require_active(self, action: str) -> None:
        if not self.is_active:
            raise EpisodeStateError(f"cannot {action}: episode {self.episode_uid} is inactive")
