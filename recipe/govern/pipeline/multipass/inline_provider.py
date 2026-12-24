"""Manifest-last local implementation of the inline-evidence provider protocol."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ProducerIdentity,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.common.utils.filesystem import fsync_directory
from recipe.govern.pipeline.multipass.models import canonical_json_bytes
from recipe.govern.pipeline.multipass.provider import (
    ProviderCoverage,
    ProviderKind,
    ProviderManifest,
    ProviderShard,
)
from recipe.govern.pipeline.task_plan_store import TaskPlanInput

INLINE_EVIDENCE_SCHEMA_VERSION = "1"
_ATTEMPT_FILENAME = "attempt.json"
_MANIFEST_FILENAME = "manifest.json"
_COMPLETION_FILENAME = "completion.json"
_DIAGNOSTIC_FILENAME = "diagnostics/provider-commit.json"
_DIAGNOSTIC_SAMPLE_LIMIT = 20


@dataclass(frozen=True, slots=True)
class InlineEvidenceRecord:
    """One lightweight evidence row keyed by a frozen Episode identity."""

    dataset_id: str
    source_order: int
    episode_uid: str
    evidence: Mapping[str, object]

    def __post_init__(self) -> None:
        _require_string(self.dataset_id, "dataset_id")
        _require_non_negative_integer(self.source_order, "source_order")
        _require_string(self.episode_uid, "episode_uid")
        if not isinstance(self.evidence, Mapping) or any(
            not isinstance(key, str) or not key.strip() for key in self.evidence
        ):
            raise ValueError("evidence must be a mapping with non-empty string keys")
        normalized = dict(self.evidence)
        try:
            canonical_json_bytes(normalized)
        except (TypeError, ValueError) as error:
            raise ValueError(f"evidence must contain finite JSON values: {error}") from error
        object.__setattr__(self, "evidence", normalized)

    @property
    def key(self) -> tuple[str, int, str]:
        return self.dataset_id, self.source_order, self.episode_uid

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "episode_uid": self.episode_uid,
            "evidence": dict(self.evidence),
            "source_order": self.source_order,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InlineEvidenceRecord:
        expected = {"dataset_id", "episode_uid", "evidence", "source_order"}
        if set(raw) != expected:
            raise ValueError("invalid inline evidence record fields")
        evidence = raw["evidence"]
        if not isinstance(evidence, Mapping):
            raise ValueError("inline evidence must be a mapping")
        try:
            return cls(
                dataset_id=cast(str, raw["dataset_id"]),
                source_order=cast(int, raw["source_order"]),
                episode_uid=cast(str, raw["episode_uid"]),
                evidence=cast(Mapping[str, object], evidence),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid inline evidence record: {error}") from error


@dataclass(frozen=True, slots=True)
class InlineEvidenceAttempt:
    """One durable worker attempt eligible for Driver-side manifest publication."""

    run_id: str
    segment: str
    logical_shard_id: str
    attempt_id: str
    shard: ProviderShard
    schema_version: str = INLINE_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("run_id", "segment", "logical_shard_id", "attempt_id"):
            _require_string(cast(str, getattr(self, name)), name)
        if self.schema_version != INLINE_EVIDENCE_SCHEMA_VERSION:
            raise ValueError(f"unsupported inline evidence schema {self.schema_version!r}")
        if self.shard.logical_shard_id != self.logical_shard_id:
            raise ValueError(
                "attempt logical_shard_id does not match its shard descriptor: "
                f"attempt_logical_shard_id={self.logical_shard_id!r}, "
                f"shard_logical_shard_id={self.shard.logical_shard_id!r}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "attempt_id": self.attempt_id,
            "logical_shard_id": self.logical_shard_id,
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "segment": self.segment,
            "shard": self.shard.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> InlineEvidenceAttempt:
        expected = {
            "attempt_id",
            "logical_shard_id",
            "run_id",
            "schema_version",
            "segment",
            "shard",
        }
        if set(raw) != expected:
            raise ValueError("invalid inline evidence attempt fields")
        shard = raw["shard"]
        if not isinstance(shard, Mapping):
            raise ValueError("inline evidence attempt shard must be a mapping")
        try:
            return cls(
                run_id=cast(str, raw["run_id"]),
                segment=cast(str, raw["segment"]),
                logical_shard_id=cast(str, raw["logical_shard_id"]),
                attempt_id=cast(str, raw["attempt_id"]),
                shard=ProviderShard.from_dict(shard),
                schema_version=cast(str, raw["schema_version"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid inline evidence attempt: {error}") from error


@dataclass(frozen=True, slots=True)
class InlineEvidenceCoverageReport:
    """Bounded diagnostics from merging selected evidence with a frozen plan."""

    coverage: ProviderCoverage
    observed_record_count: int
    samples: Mapping[str, tuple[Mapping[str, object], ...]]

    def __post_init__(self) -> None:
        _require_non_negative_integer(self.observed_record_count, "observed_record_count")
        normalized: dict[str, tuple[Mapping[str, object], ...]] = {}
        for name, values in self.samples.items():
            _require_string(name, "coverage sample name")
            normalized_values: list[Mapping[str, object]] = []
            for value in values:
                if not isinstance(value, Mapping):
                    raise TypeError("coverage samples must contain mappings")
                normalized_values.append(
                    cast(dict[str, object], json.loads(canonical_json_bytes(value)))
                )
            normalized[name] = tuple(normalized_values)
        object.__setattr__(self, "samples", dict(sorted(normalized.items())))

    def to_dict(self) -> dict[str, object]:
        return {
            "coverage": self.coverage.to_dict(),
            "observed_record_count": self.observed_record_count,
            "samples": {
                name: [dict(sample) for sample in values] for name, values in self.samples.items()
            },
        }


@dataclass(frozen=True, slots=True)
class _FrozenEpisodeIdentity:
    dataset_id: str
    dataset_ordinal: int
    source_order: int
    episode_uid: str

    @property
    def position(self) -> tuple[int, int]:
        return self.dataset_ordinal, self.source_order

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "episode_uid": self.episode_uid,
            "source_order": self.source_order,
        }


@dataclass(frozen=True, slots=True)
class _ObservedEvidence:
    record: InlineEvidenceRecord
    logical_shard_id: str
    attempt_id: str

    def to_dict(self) -> dict[str, object]:
        return {
            "attempt_id": self.attempt_id,
            "dataset_id": self.record.dataset_id,
            "episode_uid": self.record.episode_uid,
            "logical_shard_id": self.logical_shard_id,
            "source_order": self.record.source_order,
        }


class ProviderCommitError(DataInvariantError):
    """Raised after a durable provider commit diagnostic has been published."""

    def __init__(self, message: str, *, diagnostic_path: str) -> None:
        self.diagnostic_path = diagnostic_path
        super().__init__(f"{message}; diagnostic={diagnostic_path}")


class InlineEvidenceStore:
    """Stage immutable attempts and publish a strict committed provider manifest."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    @property
    def is_committed(self) -> bool:
        return (self.root / _COMPLETION_FILENAME).is_file()

    def stage_attempt(
        self,
        *,
        run_id: str,
        segment: str,
        logical_shard_id: str,
        attempt_id: str,
        records: Iterable[InlineEvidenceRecord],
    ) -> InlineEvidenceAttempt:
        """Write one attempt without allowing retry attempts to overwrite each other."""

        for name, value in (
            ("run_id", run_id),
            ("segment", segment),
            ("logical_shard_id", logical_shard_id),
            ("attempt_id", attempt_id),
        ):
            _require_string(value, name)
        relative = _attempt_payload_key(logical_shard_id, attempt_id)
        payload_path = self.root / relative
        attempt_path = payload_path.parent / _ATTEMPT_FILENAME
        payload, row_count = _encode_records(records)
        digest = hashlib.sha256(payload).hexdigest()
        artifact = ArtifactRef(
            location=StorageLocation(
                uri=payload_path.resolve(strict=False).as_uri(),
                backend=StorageBackend.POSIX,
                scope=StorageScope.CLUSTER_SHARED,
                role=StorageRole.ARTIFACT,
            ),
            kind="inline-evidence-jsonl",
            size_bytes=len(payload),
            state=ArtifactState.COMMITTED,
            sha256=digest,
            version=digest,
            producer=ProducerIdentity(
                run_id=run_id,
                stage_name=segment,
                task_id=logical_shard_id,
                attempt_id=attempt_id,
            ),
        )
        attempt = InlineEvidenceAttempt(
            run_id=run_id,
            segment=segment,
            logical_shard_id=logical_shard_id,
            attempt_id=attempt_id,
            shard=ProviderShard(
                logical_shard_id=logical_shard_id,
                artifact=artifact,
                record_count=row_count,
            ),
        )
        if attempt_path.is_file():
            existing = self.load_attempt(logical_shard_id, attempt_id)
            if existing != attempt:
                raise DataInvariantError(
                    "inline evidence attempt identity already exists with different content: "
                    f"logical_shard_id={logical_shard_id!r}, attempt_id={attempt_id!r}, "
                    f"existing_artifact=(size_bytes={existing.shard.artifact.size_bytes}, "
                    f"sha256={existing.shard.artifact.sha256!r}), "
                    f"current_artifact=(size_bytes={artifact.size_bytes}, "
                    f"sha256={artifact.sha256!r}). Use a new attempt_id for different output."
                )
            _validate_artifact(existing.shard.artifact)
            return existing
        if payload_path.is_file():
            _validate_payload_identity(payload_path, size_bytes=len(payload), sha256=digest)
        else:
            _write_bytes_atomically(payload_path, payload)
        _write_json_atomically(attempt_path, attempt.to_dict())
        return attempt

    def load_attempt(self, logical_shard_id: str, attempt_id: str) -> InlineEvidenceAttempt:
        path = self.root / _attempt_payload_key(logical_shard_id, attempt_id).parent
        raw = _load_json_object(path / _ATTEMPT_FILENAME, name="inline evidence attempt")
        try:
            attempt = InlineEvidenceAttempt.from_dict(raw)
        except ValueError as error:
            raise DataInvariantError(f"invalid inline evidence attempt: {error}") from error
        expected_uri = (path / "records.jsonl").resolve(strict=False).as_uri()
        if attempt.shard.artifact.location.uri != expected_uri:
            raise DataInvariantError(
                "inline evidence attempt artifact path is not canonical: "
                f"descriptor_uri={attempt.shard.artifact.location.uri!r}, "
                f"expected_uri={expected_uri!r}"
            )
        _validate_artifact(attempt.shard.artifact)
        return attempt

    def commit(
        self,
        *,
        run_id: str,
        segment: str,
        source_fingerprint: str,
        dataset_catalog_digest: str,
        episode_index_manifest_digest: str,
        payload_schema_name: str,
        payload_schema_version: str,
        attempts: Iterable[InlineEvidenceAttempt],
        coverage: ProviderCoverage | None = None,
        frozen_plan: TaskPlanInput | None = None,
        diagnostics: Iterable[ArtifactRef] = (),
        require_complete_coverage: bool = True,
    ) -> ProviderManifest:
        """Select idempotent attempts and write completion only after strict validation."""

        if (coverage is None) == (frozen_plan is None):
            raise ValueError("provide exactly one of coverage or frozen_plan")
        validated_attempts = tuple(attempts)
        for attempt in validated_attempts:
            self._validate_attempt_identity(attempt)
        selected, conflicts = select_inline_evidence_attempts(
            validated_attempts,
            run_id=run_id,
            segment=segment,
        )
        coverage_report = (
            reconcile_inline_evidence_coverage(selected, frozen_plan=frozen_plan)
            if frozen_plan is not None
            else None
        )
        effective_coverage = (
            coverage_report.coverage
            if coverage_report is not None
            else cast(ProviderCoverage, coverage)
        )
        diagnostic_refs = tuple(diagnostics)
        issues: dict[str, object] = {}
        if conflicts:
            issues["conflicting_logical_shards"] = {
                "count": len(conflicts),
                "samples": list(conflicts[:_DIAGNOSTIC_SAMPLE_LIMIT]),
            }
        if require_complete_coverage and not effective_coverage.is_complete:
            issues["coverage"] = (
                coverage_report.to_dict()
                if coverage_report is not None
                else effective_coverage.to_dict()
            )
        record_count = sum(attempt.shard.record_count for attempt in selected)
        if (
            effective_coverage.is_complete
            and record_count != effective_coverage.expected_episode_count
        ):
            issues["record_count_mismatch"] = {
                "expected_episode_count": effective_coverage.expected_episode_count,
                "record_count": record_count,
            }
        if issues:
            path = self._write_commit_diagnostic(
                run_id=run_id,
                segment=segment,
                issues=issues,
                selected=selected,
            )
            raise ProviderCommitError(
                "inline evidence provider commit failed",
                diagnostic_path=str(path),
            )

        manifest = ProviderManifest(
            run_id=run_id,
            segment=segment,
            provider_kind=ProviderKind.INLINE_EVIDENCE,
            provider_name="inline-jsonl",
            provider_version=INLINE_EVIDENCE_SCHEMA_VERSION,
            source_fingerprint=source_fingerprint,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
            payload_schema_name=payload_schema_name,
            payload_schema_version=payload_schema_version,
            coverage=effective_coverage,
            shards=tuple(attempt.shard for attempt in selected),
            diagnostics=diagnostic_refs,
        )
        if self.is_committed:
            existing = self.load_manifest(validate_shards=True)
            if existing == manifest:
                return existing
            raise DataInvariantError(
                "committed provider store contains a different manifest: "
                f"root={self.root}, "
                f"existing_manifest_digest={existing.manifest_digest!r}, "
                f"requested_manifest_digest={manifest.manifest_digest!r}. Use the original "
                "Provider identity or a new empty Provider root."
            )

        manifest_path = self.root / _MANIFEST_FILENAME
        if manifest_path.is_file():
            raw = _load_json_object(manifest_path, name="provider manifest")
            try:
                staged = ProviderManifest.from_dict(raw)
            except ValueError as error:
                raise DataInvariantError(f"invalid staged provider manifest: {error}") from error
            if staged != manifest:
                raise DataInvariantError(
                    "uncommitted provider manifest differs from the current commit request: "
                    f"path={manifest_path}, "
                    f"staged_manifest_digest={staged.manifest_digest!r}, "
                    f"requested_manifest_digest={manifest.manifest_digest!r}. Restore the "
                    "matching inputs or use a new empty Provider root."
                )
        else:
            _write_json_atomically(manifest_path, manifest.to_dict())
        self._write_completion(manifest)
        return manifest

    def load_manifest(self, *, validate_shards: bool = False) -> ProviderManifest:
        manifest_raw = _load_json_object(self.root / _MANIFEST_FILENAME, name="provider manifest")
        completion_raw = _load_json_object(
            self.root / _COMPLETION_FILENAME, name="provider completion"
        )
        try:
            manifest = ProviderManifest.from_dict(manifest_raw)
        except ValueError as error:
            raise DataInvariantError(f"invalid provider manifest: {error}") from error
        expected_completion = {
            "manifest_digest": manifest.manifest_digest,
            "schema_version": INLINE_EVIDENCE_SCHEMA_VERSION,
            "status": "committed",
        }
        if completion_raw != expected_completion:
            raise DataInvariantError(
                "provider completion does not match its manifest: "
                f"completion_path={self.root / _COMPLETION_FILENAME}, "
                f"manifest_path={self.root / _MANIFEST_FILENAME}, "
                f"stored_completion={completion_raw!r}, "
                f"expected_completion={expected_completion!r}"
            )
        if manifest.provider_kind is not ProviderKind.INLINE_EVIDENCE:
            raise DataInvariantError(
                "provider manifest kind is incompatible with InlineEvidenceProvider: "
                f"manifest_path={self.root / _MANIFEST_FILENAME}, "
                f"manifest_provider_kind={manifest.provider_kind.value!r}, "
                f"expected_provider_kind={ProviderKind.INLINE_EVIDENCE.value!r}"
            )
        if validate_shards:
            for shard in manifest.shards:
                _validate_artifact(shard.artifact, expected_rows=shard.record_count)
        return manifest

    def _validate_attempt_identity(self, attempt: InlineEvidenceAttempt) -> None:
        expected_path = (
            self.root / _attempt_payload_key(attempt.logical_shard_id, attempt.attempt_id)
        ).resolve(strict=False)
        try:
            expected_path.relative_to(self.root)
        except ValueError as error:
            raise DataInvariantError(
                "inline evidence attempt canonical path escapes the provider store root: "
                f"provider_root={self.root}, computed_path={expected_path}, "
                f"logical_shard_id={attempt.logical_shard_id!r}, "
                f"attempt_id={attempt.attempt_id!r}"
            ) from error
        artifact = attempt.shard.artifact
        actual_path = _artifact_path(artifact)
        if actual_path != expected_path:
            raise DataInvariantError(
                "inline evidence attempt artifact is not at the canonical store path: "
                f"logical_shard_id={attempt.logical_shard_id!r}, "
                f"attempt_id={attempt.attempt_id!r}, actual_path={actual_path}, "
                f"expected_path={expected_path}, provider_root={self.root}. Recovery: use the "
                "attempt descriptor from this Provider store; do not reuse artifacts from a "
                "different root."
            )
        expected_producer = ProducerIdentity(
            run_id=attempt.run_id,
            stage_name=attempt.segment,
            task_id=attempt.logical_shard_id,
            attempt_id=attempt.attempt_id,
        )
        if artifact.producer != expected_producer:
            raise DataInvariantError(
                "inline evidence attempt producer identity does not match its descriptor: "
                f"logical_shard_id={attempt.logical_shard_id!r}, "
                f"attempt_id={attempt.attempt_id!r}, "
                f"artifact_producer={artifact.producer!r}, "
                f"expected_producer={expected_producer!r}"
            )

    def _write_commit_diagnostic(
        self,
        *,
        run_id: str,
        segment: str,
        issues: Mapping[str, object],
        selected: tuple[InlineEvidenceAttempt, ...],
    ) -> Path:
        path = self.root / _DIAGNOSTIC_FILENAME
        _write_json_atomically(
            path,
            {
                "issues": dict(issues),
                "run_id": run_id,
                "schema_version": INLINE_EVIDENCE_SCHEMA_VERSION,
                "segment": segment,
                "selected_attempt_count": len(selected),
                "selected_attempt_samples": [
                    attempt.to_dict() for attempt in selected[:_DIAGNOSTIC_SAMPLE_LIMIT]
                ],
            },
        )
        return path

    def _write_completion(self, manifest: ProviderManifest) -> None:
        _write_json_atomically(
            self.root / _COMPLETION_FILENAME,
            {
                "manifest_digest": manifest.manifest_digest,
                "schema_version": INLINE_EVIDENCE_SCHEMA_VERSION,
                "status": "committed",
            },
        )


class InlineEvidenceProvider:
    """ConvergeInputProvider that validates and streams committed JSONL attempts."""

    def __init__(self, store: InlineEvidenceStore) -> None:
        self.store = store
        self._manifest = store.load_manifest()

    @property
    def manifest(self) -> ProviderManifest:
        return self._manifest

    def iter_records(self, shard: ProviderShard) -> Iterator[Mapping[str, object]]:
        if shard not in self._manifest.shards:
            raise DataInvariantError(
                f"provider shard is not referenced by manifest: {shard.logical_shard_id}"
            )
        path = _artifact_path(shard.artifact)
        for record in _iter_validated_evidence(path, shard):
            yield record.to_dict()

    def iter_evidence(self, shard: ProviderShard) -> Iterator[InlineEvidenceRecord]:
        if shard not in self._manifest.shards:
            raise DataInvariantError(
                f"provider shard is not referenced by manifest: {shard.logical_shard_id}"
            )
        yield from _iter_validated_evidence(_artifact_path(shard.artifact), shard)


def select_inline_evidence_attempts(
    attempts: Iterable[InlineEvidenceAttempt],
    *,
    run_id: str,
    segment: str,
) -> tuple[tuple[InlineEvidenceAttempt, ...], list[dict[str, object]]]:
    grouped: dict[str, list[InlineEvidenceAttempt]] = defaultdict(list)
    for attempt in attempts:
        if attempt.run_id != run_id or attempt.segment != segment:
            raise DataInvariantError(
                "inline evidence attempt run/segment mismatch: "
                f"logical_shard_id={attempt.logical_shard_id!r}, "
                f"attempt_run_id={attempt.run_id!r}, requested_run_id={run_id!r}, "
                f"attempt_segment={attempt.segment!r}, requested_segment={segment!r}. "
                "Recovery: commit only attempts produced for the requested run and segment."
            )
        _validate_artifact(attempt.shard.artifact, expected_rows=attempt.shard.record_count)
        grouped[attempt.logical_shard_id].append(attempt)

    selected: list[InlineEvidenceAttempt] = []
    conflicts: list[dict[str, object]] = []
    for logical_id in sorted(grouped):
        candidates = sorted(grouped[logical_id], key=lambda item: item.attempt_id)
        identities = {
            (candidate.shard.artifact.size_bytes, candidate.shard.artifact.sha256)
            for candidate in candidates
        }
        if len(identities) != 1:
            conflicts.append(
                {
                    "attempts": [
                        {
                            "attempt_id": candidate.attempt_id,
                            "sha256": candidate.shard.artifact.sha256,
                            "size_bytes": candidate.shard.artifact.size_bytes,
                        }
                        for candidate in candidates
                    ],
                    "logical_shard_id": logical_id,
                }
            )
            continue
        selected.append(candidates[0])
    return tuple(selected), conflicts


def reconcile_inline_evidence_coverage(
    attempts: Iterable[InlineEvidenceAttempt],
    *,
    frozen_plan: TaskPlanInput,
) -> InlineEvidenceCoverageReport:
    """Stream selected attempts against the replayable frozen Episode identity."""

    selected_attempts = tuple(attempts)
    manifests = frozen_plan.manifests
    if not manifests:
        raise DataInvariantError("frozen plan must contain at least one dataset manifest")
    dataset_ordinals: dict[str, int] = {}
    declared_expected_count = 0
    for ordinal, manifest in enumerate(manifests):
        if manifest.dataset_id in dataset_ordinals:
            raise DataInvariantError(
                "frozen plan manifests contain a duplicate dataset_id: "
                f"dataset_id={manifest.dataset_id}"
            )
        dataset_ordinals[manifest.dataset_id] = ordinal
        if manifest.expected_episode_count is None:
            raise DataInvariantError("frozen plan manifests must contain expected_episode_count")
        declared_expected_count += manifest.expected_episode_count

    counters: defaultdict[str, int] = defaultdict(int)
    samples: dict[str, list[Mapping[str, object]]] = {}

    def add_issue(name: str, value: Mapping[str, object]) -> None:
        counters[name] += 1
        bucket = samples.setdefault(name, [])
        if len(bucket) < _DIAGNOSTIC_SAMPLE_LIMIT:
            bucket.append(dict(value))

    expected = iter(_iter_frozen_episode_identities(frozen_plan, dataset_ordinals))
    observed = iter(_iter_observed_evidence(selected_attempts, dataset_ordinals, add_issue))
    current_expected = next(expected, None)
    current_observed = next(observed, None)
    expected_count = 0
    covered_count = 0
    observed_count = sum(attempt.shard.record_count for attempt in selected_attempts)
    last_resolved: _FrozenEpisodeIdentity | None = None

    while current_expected is not None or current_observed is not None:
        if current_expected is None:
            assert current_observed is not None
            add_issue("unknown", current_observed.to_dict())
            current_observed = next(observed, None)
            continue
        if current_observed is None:
            expected_count += 1
            add_issue("missing", current_expected.to_dict())
            current_expected = next(expected, None)
            continue

        expected_position = current_expected.position
        observed_position = (
            dataset_ordinals.get(current_observed.record.dataset_id, len(dataset_ordinals)),
            current_observed.record.source_order,
        )
        if observed_position < expected_position:
            if last_resolved is not None and observed_position == last_resolved.position:
                issue = (
                    "duplicate"
                    if current_observed.record.episode_uid == last_resolved.episode_uid
                    else "invalid"
                )
                add_issue(issue, current_observed.to_dict())
            else:
                add_issue("unknown", current_observed.to_dict())
            current_observed = next(observed, None)
            continue
        if expected_position < observed_position:
            expected_count += 1
            add_issue("missing", current_expected.to_dict())
            last_resolved = current_expected
            current_expected = next(expected, None)
            continue

        if current_observed.record.episode_uid == current_expected.episode_uid:
            expected_count += 1
            covered_count += 1
            last_resolved = current_expected
            current_expected = next(expected, None)
        else:
            add_issue(
                "invalid",
                {
                    "expected": current_expected.to_dict(),
                    "observed": current_observed.to_dict(),
                },
            )
        current_observed = next(observed, None)

    if expected_count != declared_expected_count:
        raise DataInvariantError(
            "frozen Task plan coverage does not match manifest expected_episode_count: "
            f"declared={declared_expected_count}, observed={expected_count}"
        )

    return InlineEvidenceCoverageReport(
        coverage=ProviderCoverage(
            expected_episode_count=expected_count,
            covered_episode_count=covered_count,
            missing_episode_count=expected_count - covered_count,
            duplicate_record_count=counters["duplicate"],
            unknown_record_count=counters["unknown"],
            invalid_record_count=counters["invalid"],
        ),
        observed_record_count=observed_count,
        samples={name: tuple(values) for name, values in samples.items()},
    )


def _iter_frozen_episode_identities(
    frozen_plan: TaskPlanInput,
    dataset_ordinals: Mapping[str, int],
) -> Iterator[_FrozenEpisodeIdentity]:
    previous_position: tuple[int, int] | None = None
    for manifest in frozen_plan.manifests:
        dataset_ordinal = dataset_ordinals.get(manifest.dataset_id)
        if dataset_ordinal is None:
            raise DataInvariantError(
                "frozen plan references a manifest outside its Dataset catalog: "
                f"dataset_id={manifest.dataset_id}"
            )
        for task in frozen_plan.iter_dataset_tasks(manifest):
            for ref in task.episode_refs:
                identity = _FrozenEpisodeIdentity(
                    dataset_id=manifest.dataset_id,
                    dataset_ordinal=dataset_ordinal,
                    source_order=ref.source_ref.source_order,
                    episode_uid=ref.episode_uid,
                )
                if previous_position is not None and identity.position <= previous_position:
                    raise DataInvariantError(
                        "frozen plan Episode positions must be strictly ascending"
                    )
                previous_position = identity.position
                yield identity


def _iter_observed_evidence(
    attempts: Iterable[InlineEvidenceAttempt],
    dataset_ordinals: Mapping[str, int],
    add_issue: Callable[[str, Mapping[str, object]], None],
) -> Iterator[_ObservedEvidence]:
    previous_position: tuple[int, int] | None = None
    previous_identity: tuple[str, int, str] | None = None
    for attempt in attempts:
        path = _artifact_path(attempt.shard.artifact)
        for record in _iter_validated_evidence(path, attempt.shard):
            observed = _ObservedEvidence(record, attempt.logical_shard_id, attempt.attempt_id)
            dataset_ordinal = dataset_ordinals.get(record.dataset_id)
            if dataset_ordinal is None:
                add_issue("unknown", observed.to_dict())
                continue
            position = (dataset_ordinal, record.source_order)
            identity = record.key
            if previous_position is not None and position < previous_position:
                add_issue(
                    "invalid",
                    {
                        **observed.to_dict(),
                        "reason": "record_order_mismatch",
                    },
                )
                continue
            if previous_identity == identity:
                add_issue("duplicate", observed.to_dict())
                continue
            previous_position = position
            previous_identity = identity
            yield observed


def _encode_records(records: Iterable[InlineEvidenceRecord]) -> tuple[bytes, int]:
    payload = bytearray()
    previous_key: tuple[str, int, str] | None = None
    row_count = 0
    for record in records:
        if previous_key is not None and record.key <= previous_key:
            raise DataInvariantError(
                "inline evidence records must be strictly ordered by "
                "(dataset_id, source_order, episode_uid)"
            )
        payload.extend(canonical_json_bytes(record.to_dict()))
        payload.extend(b"\n")
        previous_key = record.key
        row_count += 1
    return bytes(payload), row_count


def _iter_validated_evidence(
    path: Path,
    shard: ProviderShard,
) -> Iterator[InlineEvidenceRecord]:
    digest = hashlib.sha256()
    size_bytes = 0
    row_count = 0
    previous_key: tuple[str, int, str] | None = None
    try:
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                digest.update(line)
                size_bytes += len(line)
                row_count += 1
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise ValueError("record must be a JSON object")
                    record = InlineEvidenceRecord.from_dict(raw)
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
                    raise DataInvariantError(
                        f"invalid inline evidence record {path}:{line_number}: {error}"
                    ) from error
                if previous_key is not None and record.key <= previous_key:
                    raise DataInvariantError(
                        f"inline evidence records are not strictly ordered: {path}"
                    )
                previous_key = record.key
                yield record
    except OSError as error:
        raise DataInvariantError(f"failed to read inline evidence shard {path}: {error}") from error
    _validate_observed_identity(
        path,
        shard.artifact,
        expected_rows=shard.record_count,
        size_bytes=size_bytes,
        sha256=digest.hexdigest(),
        row_count=row_count,
    )


def _validate_artifact(artifact: ArtifactRef, *, expected_rows: int | None = None) -> None:
    path = _artifact_path(artifact)
    digest = hashlib.sha256()
    size_bytes = 0
    row_count = 0
    try:
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                size_bytes += len(line)
                row_count += 1
    except OSError as error:
        raise DataInvariantError(
            f"failed to read inline evidence artifact {path}: {error}"
        ) from error
    _validate_observed_identity(
        path,
        artifact,
        expected_rows=expected_rows,
        size_bytes=size_bytes,
        sha256=digest.hexdigest(),
        row_count=row_count,
    )


def _validate_observed_identity(
    path: Path,
    artifact: ArtifactRef,
    *,
    expected_rows: int | None,
    size_bytes: int,
    sha256: str,
    row_count: int,
) -> None:
    if size_bytes != artifact.size_bytes:
        raise DataInvariantError(
            "inline evidence artifact size mismatch: "
            f"path={path}, expected_size_bytes={artifact.size_bytes}, "
            f"actual_size_bytes={size_bytes}"
        )
    if sha256 != artifact.sha256:
        raise DataInvariantError(
            "inline evidence artifact digest mismatch: "
            f"path={path}, expected_sha256={artifact.sha256!r}, actual_sha256={sha256!r}"
        )
    if expected_rows is not None and row_count != expected_rows:
        raise DataInvariantError(
            "inline evidence artifact row count mismatch: "
            f"path={path}, expected_row_count={expected_rows}, actual_row_count={row_count}"
        )


def _validate_payload_identity(path: Path, *, size_bytes: int, sha256: str) -> None:
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise DataInvariantError(
            f"failed to read inline evidence payload {path}: {error}"
        ) from error
    actual_size_bytes = len(payload)
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_size_bytes != size_bytes or actual_sha256 != sha256:
        raise DataInvariantError(
            "inline evidence payload already exists with different content: "
            f"path={path}, expected=(size_bytes={size_bytes}, sha256={sha256!r}), "
            f"actual=(size_bytes={actual_size_bytes}, sha256={actual_sha256!r})"
        )


def _artifact_path(artifact: ArtifactRef) -> Path:
    location = artifact.location
    if location.backend is not StorageBackend.POSIX:
        raise DataInvariantError("InlineEvidenceProvider currently requires a POSIX artifact")
    from urllib.parse import unquote, urlsplit

    return Path(unquote(urlsplit(location.uri).path)).resolve(strict=False)


def _attempt_payload_key(logical_shard_id: str, attempt_id: str) -> Path:
    logical = _safe_path_component(logical_shard_id, "logical_shard_id")
    attempt = _safe_path_component(attempt_id, "attempt_id")
    return Path("attempts") / logical / attempt / "records.jsonl"


def _safe_path_component(value: str, name: str) -> str:
    _require_string(value, name)
    path = PurePosixPath(value)
    if len(path.parts) != 1 or path.name != value or value in {".", ".."} or "\\" in value:
        raise ValueError(f"{name} must be one safe path component")
    return value


def _load_json_object(path: Path, *, name: str) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DataInvariantError(f"{name} is missing: {path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"failed to load {name}: {error}") from error
    if not isinstance(raw, dict):
        raise DataInvariantError(f"{name} must be a JSON object")
    return cast(dict[str, object], raw)


def _write_json_atomically(path: Path, payload: Mapping[str, object]) -> None:
    _write_bytes_atomically(path, canonical_json_bytes(payload) + b"\n")


def _write_bytes_atomically(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        fsync_directory(path.parent, ignore_open_errors=True)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _require_string(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_non_negative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
