"""Minimal, typed Episode business state across the multi-pass barrier."""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.fields import EpisodeFields
from recipe.common.core.models import (
    Episode,
    EpisodeActivity,
    EpisodeMedia,
    EpisodeRef,
    EpisodeScore,
    EpisodeTag,
    GovernanceAttribute,
    GovernanceOutcome,
    GovernanceRecord,
)
from recipe.common.storage import ArtifactRef, StorageScope
from recipe.common.utils import round_persisted_float
from recipe.govern.pipeline.multipass.models import (
    ConvergeOutputs,
    DecisionOutcome,
    canonical_json_bytes,
)

_STATE_SCHEMA_VERSION = "2"
_BASELINE_KEY = "_multipass_baseline"
_RESTORE_KEY = "_multipass_state_identity"
_DECISIONS_KEY = "_multipass_decisions"
_STATE_FIELDS = frozenset(
    {
        "schema_version",
        "activity",
        "skip_remaining_stage",
        "tags",
        "tag_records",
        "scores",
        "attributes",
        "governance",
        "metadata_patch",
        "source_media",
    }
)


class _ReadOnlyMedia(dict[str, EpisodeMedia]):
    """Pin lazy source measurements while rejecting later source replacements."""

    def __init__(
        self,
        media: Mapping[str, EpisodeMedia],
        sources: dict[str, ArtifactRef] | None = None,
    ) -> None:
        super().__init__(media)
        self.sources = (
            {key: value.source_ref for key, value in media.items()} if sources is None else sources
        )

    def __setitem__(self, key: str, value: EpisodeMedia) -> None:
        expected = self.sources.get(key)
        actual = value.source_ref
        if expected is None:
            raise DataInvariantError("Pass 1 must not modify source media references")
        if actual != expected:
            if not _is_first_media_measurement(expected, actual):
                raise DataInvariantError("Pass 1 must not modify source media references")
            self.sources[key] = actual
        super().__setitem__(key, value)

    def __reduce__(self) -> tuple[object, ...]:
        return type(self), (dict(self), self.sources)


def _is_first_media_measurement(expected: ArtifactRef, actual: ArtifactRef) -> bool:
    if expected.version is not None or expected.sha256 is not None or expected.size_bytes != 0:
        return False
    if actual.version is None and actual.sha256 is None:
        return False
    if actual.location.scope != expected.location.scope and not (
        expected.location.scope is StorageScope.NODE_LOCAL
        and actual.location.scope is StorageScope.CLUSTER_SHARED
    ):
        return False
    return (
        replace(
            actual,
            location=replace(actual.location, scope=expected.location.scope),
            size_bytes=expected.size_bytes,
            sha256=expected.sha256,
            version=expected.version,
        )
        == expected
    )


class _DigestWriter:
    def __init__(self) -> None:
        self.digest = hashlib.sha256()

    def write(self, payload: bytes) -> int:
        self.digest.update(payload)
        return len(payload)


def _field_digest(payload: object) -> str:
    # Hash only loaded fields. This is never a persisted Episode representation.
    writer = _DigestWriter()
    pickle.Pickler(writer, protocol=5).dump(payload)
    return writer.digest.hexdigest()


class _ReadOnlyFields(EpisodeFields):
    """Track native payload at first real use without eagerly loading it."""

    __slots__ = ("_source_digest",)

    def __init__(self, fields: EpisodeFields) -> None:
        super().__init__()
        super().__setstate__(fields.__getstate__())
        payload = fields.retained_payload()
        self._source_digest = None if payload is None else _field_digest(payload)
        # A loaded, unpromoted lazy container may omit payload in __getstate__.
        if payload is not None:
            self._data = dict(payload)

    def _materialize(self) -> dict[str, Any]:
        payload = super()._materialize()
        if self._source_digest is None:
            self._source_digest = _field_digest(payload)
        return payload

    def __setitem__(self, key: str, value: Any) -> None:
        raise DataInvariantError("Pass 1 must not modify source fields")

    def __delitem__(self, key: str) -> None:
        raise DataInvariantError("Pass 1 must not delete source fields")

    def validate_source(self) -> None:
        payload = self.retained_payload()
        if payload is not None and _field_digest(payload) != self._source_digest:
            raise DataInvariantError("Pass 1 modified a source field value in place")

    def __getstate__(self) -> dict[str, Any]:
        self.validate_source()
        return {**super().__getstate__(), "source_digest": self._source_digest}

    def __setstate__(self, state: Mapping[str, Any]) -> None:
        super().__setstate__(state)
        self._source_digest = state["source_digest"]


@dataclass(frozen=True, slots=True)
class EpisodeStateBaseline:
    """Transient Reader boundary; never written into a Task result file."""

    ref: EpisodeRef
    parent_episode_uid: str | None
    media_sources: Mapping[str, ArtifactRef]
    fields: _ReadOnlyFields
    metadata: Mapping[str, Any]


def _validate_json_value(value: object, *, context: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DataInvariantError(f"{context} must contain finite JSON-safe values")
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise DataInvariantError(f"{context} contains a non-string mapping key")
            _validate_json_value(nested, context=context)
        return
    if isinstance(value, (list, tuple)):
        for nested in value:
            _validate_json_value(nested, context=context)
        return
    raise DataInvariantError(f"{context} contains unsupported value {type(value).__name__}")


def _json_value(value: object, *, context: str) -> Any:
    _validate_json_value(value, context=context)
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True))
    except (TypeError, ValueError, OverflowError) as error:
        raise DataInvariantError(
            f"{context} must contain finite JSON-safe values: {error}"
        ) from error


def capture_episode_baseline(episode: Episode) -> EpisodeStateBaseline:
    """Capture Reader identity and install a lazy source-field mutation guard."""
    if not isinstance(episode.fields, EpisodeFields):
        raise DataInvariantError("Pass 1 requires EpisodeFields at its Reader boundary")
    fields = _ReadOnlyFields(episode.fields)
    episode.fields = fields
    media = _ReadOnlyMedia(episode.media)
    episode.media = media
    metadata = {key: value for key, value in episode.metadata.items() if key != _BASELINE_KEY}
    _json_value(metadata, context="Reader metadata")
    return EpisodeStateBaseline(
        ref=episode.ref,
        parent_episode_uid=episode.parent_episode_uid,
        media_sources=media.sources,
        fields=fields,
        metadata=deepcopy(metadata),
    )


def _metadata_keys(metadata_keys: Iterable[str]) -> frozenset[str]:
    if isinstance(metadata_keys, (str, bytes)):
        raise DataInvariantError("state metadata keys must be an iterable of strings")
    try:
        keys = frozenset(metadata_keys)
    except TypeError as error:
        raise DataInvariantError("state metadata keys must be strings") from error
    if any(
        not isinstance(key, str) or not key.strip() or key.startswith("_multipass_") for key in keys
    ):
        raise DataInvariantError("state metadata keys must be non-empty, non-reserved strings")
    return keys | {"operator_results"}


def _attribute_record(attribute: GovernanceAttribute) -> dict[str, object]:
    value = attribute.value
    if isinstance(value, float):
        value = round_persisted_float(value)
    kind = (
        "bool"
        if isinstance(value, bool)
        else "int"
        if isinstance(value, int)
        else "float"
        if isinstance(value, float)
        else "string"
    )
    return {
        "name": attribute.name,
        "stage_name": attribute.stage_name,
        "value_type": kind,
        **{
            f"value_{name}": value if name == kind else None
            for name in ("string", "int", "float", "bool")
        },
    }


def _round_metadata_floats(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _round_metadata_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_metadata_floats(item) for item in value]
    if isinstance(value, float):
        return round_persisted_float(value)
    return value


def capture_episode_state(
    episode: Episode,
    baseline: EpisodeStateBaseline,
    *,
    metadata_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Capture business changes and governance without copying source payloads."""
    allowed = _metadata_keys(metadata_keys)
    if episode.ref != baseline.ref or episode.parent_episode_uid != baseline.parent_episode_uid:
        raise DataInvariantError("Pass 1 must not replace Episode identity or lineage")
    if {key: value.source_ref for key, value in episode.media.items()} != baseline.media_sources:
        raise DataInvariantError("Pass 1 must not modify source media references")
    if episode.fields is not baseline.fields:
        raise DataInvariantError("Pass 1 must not replace source fields")
    baseline.fields.validate_source()
    if episode.dataset_outputs:
        raise DataInvariantError("Pass 1 dataset_outputs must be empty; produce outputs in Pass 2")
    metadata = {key: value for key, value in episode.metadata.items() if key != _BASELINE_KEY}
    before = _json_value(baseline.metadata, context="Reader metadata")
    after = _json_value(metadata, context="Pass 1 metadata")
    changed = {
        key
        for key in before.keys() | after.keys()
        if key not in before
        or key not in after
        or canonical_json_bytes({key: before[key]}) != canonical_json_bytes({key: after[key]})
    }
    undeclared = changed - allowed
    if undeclared:
        raise DataInvariantError(
            "Pass 1 changed undeclared business metadata keys: " + ", ".join(sorted(undeclared))
        )
    state = {
        "schema_version": _STATE_SCHEMA_VERSION,
        "source_media": {
            key: value.to_dict() for key, value in sorted(baseline.media_sources.items())
        },
        "activity": episode.activity.value,
        "skip_remaining_stage": episode.skip_remaining_stage,
        "tags": sorted(episode.tags),
        "tag_records": [
            {"name": item.name, "stage_name": item.stage_name} for item in episode.tag_records
        ],
        "scores": [
            {
                "name": item.name,
                "stage_name": item.stage_name,
                "value": round_persisted_float(item.value),
                "operator_name": item.operator_name,
            }
            for item in episode.scores
        ],
        "attributes": [_attribute_record(item) for item in episode.attributes],
        "governance": [
            {"stage_name": item.stage_name, "outcome": item.outcome.value, "message": item.message}
            for item in episode.governance
        ],
        "metadata_patch": {
            "set": {
                key: _round_metadata_floats(after[key]) for key in sorted(changed) if key in after
            },
            "delete": sorted(changed - after.keys()),
        },
    }
    return cast(dict[str, Any], _json_value(state, context="Pass 1 state"))


def _string(value: object, name: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DataInvariantError(f"invalid Pass 1 state {name}")
    return value


def _records(value: object, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, dict) for item in value):
        raise DataInvariantError(f"Pass 1 state {name} must be a list of records")
    return list(value)


def _copy_state_metadata(value: Any) -> Any:
    """Detach business containers while retaining JSON's tuple-to-list semantics."""
    if isinstance(value, dict):
        return {key: _copy_state_metadata(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_copy_state_metadata(item) for item in value]
    if type(value) in (str, bool, int, float) or value is None:
        return value
    # Preserve the existing normalization of uncommon JSON-safe scalar subclasses.
    return json.loads(json.dumps(value, allow_nan=False))


def _unique_merge(previous: Iterable[Any], saved: Iterable[Any]) -> list[Any]:
    merged = list(previous)
    for item in saved:
        if item not in merged:
            merged.append(item)
    return merged


def restore_episode_state(episode: Episode, state: Mapping[str, Any]) -> None:
    """Restore one validated state once, retaining Reader facts without duplicates."""
    if not isinstance(state, Mapping):
        raise DataInvariantError("stored Pass 1 state must be a mapping")
    _validate_json_value(state, context="stored Pass 1 state")
    normalized = state
    legacy = normalized.get("schema_version") == "1"
    expected_fields = _STATE_FIELDS - {"source_media"} if legacy else _STATE_FIELDS
    if set(normalized) != expected_fields or normalized["schema_version"] not in {
        "1",
        _STATE_SCHEMA_VERSION,
    }:
        raise DataInvariantError("invalid Pass 1 state fields or schema version")
    restored_media = dict(episode.media)
    if legacy:
        if any(
            media.source_ref.version is None and media.source_ref.sha256 is None
            for media in episode.media.values()
        ):
            raise DataInvariantError(
                "legacy Pass 1 state lacks frozen media identity; use a new multi-pass Run"
            )
    else:
        saved_media = normalized["source_media"]
        if not isinstance(saved_media, dict) or saved_media.keys() != episode.media.keys():
            raise DataInvariantError("Pass 1 source media keys differ from Reader")
        for key, raw in saved_media.items():
            try:
                if not isinstance(raw, dict):
                    raise ValueError("source media reference must be a mapping")
                saved_source = ArtifactRef.from_dict(raw)
            except (TypeError, ValueError) as error:
                raise DataInvariantError(
                    f"invalid Pass 1 source media reference: {error}"
                ) from error
            current_media = episode.media[key]
            if current_media.source_ref != saved_source and not _is_first_media_measurement(
                current_media.source_ref, saved_source
            ):
                raise DataInvariantError("Pass 1 source media identity differs from Reader")
            restored_media[key] = replace(current_media, source_ref=saved_source)
    try:
        identity = hashlib.sha256(
            json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    except (TypeError, ValueError, OverflowError) as error:
        raise DataInvariantError(
            f"stored Pass 1 state must contain JSON-safe values: {error}"
        ) from error
    previous = episode.metadata.get(_RESTORE_KEY)
    if previous is not None:
        if previous != identity:
            raise DataInvariantError("Episode already restored from a different Pass 1 state")
        return
    try:
        activity = EpisodeActivity(normalized["activity"])
        skip_remaining = _string(
            normalized["skip_remaining_stage"], "skip_remaining_stage", nullable=True
        )
        if skip_remaining is not None and activity is EpisodeActivity.ACTIVE:
            raise DataInvariantError("Pass 1 skip_remaining requires inactive activity")
        tags = normalized["tags"]
        if not isinstance(tags, (list, tuple)) or any(
            not isinstance(tag, str) or not tag.strip() for tag in tags
        ):
            raise DataInvariantError("invalid Pass 1 tags")
        tag_records = [
            EpisodeTag(
                cast(str, _string(row.get("name"), "tag name")),
                cast(str, _string(row.get("stage_name"), "tag stage")),
            )
            for row in _records(normalized["tag_records"], "tag_records")
        ]
        scores = [
            EpisodeScore(
                name=cast(str, _string(row.get("name"), "score name")),
                value=row["value"],
                stage_name=cast(str, _string(row.get("stage_name"), "score stage")),
                operator_name=_string(row.get("operator_name"), "operator name", nullable=True),
            )
            for row in _records(normalized["scores"], "scores")
        ]
        attributes = []
        for row in _records(normalized["attributes"], "attributes"):
            kind = row.get("value_type")
            if kind not in ("string", "int", "float", "bool"):
                raise DataInvariantError("invalid Pass 1 attribute type")
            value = row[f"value_{kind}"]
            if any(
                row.get(f"value_{other}") is not None
                for other in ("string", "int", "float", "bool")
                if other != kind
            ):
                raise DataInvariantError("Pass 1 attribute contains conflicting typed values")
            if (
                (kind == "bool" and not isinstance(value, bool))
                or (kind == "int" and (not isinstance(value, int) or isinstance(value, bool)))
                or (kind == "float" and not isinstance(value, float))
                or (kind == "string" and not isinstance(value, str))
            ):
                raise DataInvariantError("Pass 1 attribute type does not match its value")
            attributes.append(
                GovernanceAttribute(
                    name=cast(str, _string(row.get("name"), "attribute name")),
                    value=value,
                    stage_name=cast(str, _string(row.get("stage_name"), "attribute stage")),
                )
            )
        governance = [
            GovernanceRecord(
                stage_name=cast(str, _string(row.get("stage_name"), "governance stage")),
                outcome=GovernanceOutcome(row["outcome"]),
                message=_string(row.get("message"), "governance message", nullable=True),
            )
            for row in _records(normalized["governance"], "governance")
        ]
        patch = normalized["metadata_patch"]
        if (
            not isinstance(patch, dict)
            or set(patch) != {"set", "delete"}
            or not isinstance(patch["set"], dict)
            or not isinstance(patch["delete"], (list, tuple))
        ):
            raise DataInvariantError("invalid Pass 1 metadata patch")
        _metadata_keys([*patch["set"], *patch["delete"]])
        if set(patch["set"]) & set(patch["delete"]):
            raise DataInvariantError("Pass 1 metadata patch sets and deletes the same key")
        for records in (tag_records, scores, attributes):
            identities = [record.identity for record in records]
            if len(identities) != len(set(identities)):
                raise DataInvariantError("duplicate Pass 1 governance value identity")
    except (KeyError, TypeError, ValueError) as error:
        raise DataInvariantError(f"invalid Pass 1 state: {error}") from error
    reader_scores = [
        replace(item, value=round_persisted_float(item.value)) for item in episode.scores
    ]
    reader_attributes = [
        replace(item, value=round_persisted_float(item.value))
        if isinstance(item.value, float)
        else item
        for item in episode.attributes
    ]
    for current, saved in (
        (episode.tag_records, tag_records),
        (reader_scores, scores),
        (reader_attributes, attributes),
    ):
        existing = {record.identity: record for record in current}
        if any(
            record.identity in existing and record != existing[record.identity] for record in saved
        ):
            raise DataInvariantError(
                "restored Pass 1 governance value conflicts with Reader baseline"
            )
    episode.media = restored_media
    episode.metadata.update(_copy_state_metadata(patch["set"]))
    for key in patch["delete"]:
        episode.metadata.pop(key, None)
    episode.tags.update(tags)
    episode.tag_records = _unique_merge(episode.tag_records, tag_records)
    episode.scores = _unique_merge(reader_scores, scores)
    episode.attributes = _unique_merge(reader_attributes, attributes)
    episode.governance = _unique_merge(episode.governance, governance)
    episode.activity = activity
    episode.skip_remaining_stage = skip_remaining
    episode.metadata[_RESTORE_KEY] = identity


def apply_converge_outputs(episode: Episode, *, stage_name: str, outputs: ConvergeOutputs) -> None:
    """Restore committed scalar evidence for active and terminal Episodes alike."""
    _string(stage_name, "output stage")
    scores = [
        EpisodeScore(name=name, value=value, stage_name=stage_name)
        for name, value in outputs.scores
    ]
    attributes = [
        GovernanceAttribute(name=name, value=value, stage_name=stage_name)
        for name, value in outputs.attributes
    ]
    for existing, incoming in ((episode.scores, scores), (episode.attributes, attributes)):
        by_identity = {item.identity: item for item in existing}
        if any(
            item.identity in by_identity and item != by_identity[item.identity] for item in incoming
        ):
            raise DataInvariantError("committed Converge output conflicts with Episode value")
    episode.scores = _unique_merge(episode.scores, scores)
    episode.attributes = _unique_merge(episode.attributes, attributes)


def apply_converge_decision(
    episode: Episode,
    *,
    stage_name: str,
    decision: DecisionOutcome | str,
    reason_code: str,
) -> None:
    """Record a decision without resurrecting or replacing prior terminal facts."""
    _string(stage_name, "decision stage")
    _string(reason_code, "decision reason")
    try:
        decision = DecisionOutcome(decision)
    except ValueError as error:
        raise DataInvariantError("invalid Converge decision") from error
    decisions = episode.metadata.setdefault(_DECISIONS_KEY, {})
    if not isinstance(decisions, dict):
        raise DataInvariantError("invalid existing Converge diagnostics")
    record = {"decision": decision.value, "reason_code": reason_code}
    existing = decisions.get(stage_name)
    if existing is not None:
        if existing != record:
            raise DataInvariantError("Converge stage already applied a different decision")
        return
    if episode.is_active and episode.skip_remaining_stage is None:
        if decision is DecisionOutcome.KEEP:
            episode.record_passed(stage_name, reason_code)
        elif decision is DecisionOutcome.DROP:
            episode.mark_filtered(stage_name, reason_code)
        else:
            episode.mark_failed(stage_name, reason_code)
    else:
        episode.record_skipped(
            stage_name,
            f"Converge decision={decision.value}; reason={reason_code}; prior terminal preserved",
        )
    decisions[stage_name] = record
