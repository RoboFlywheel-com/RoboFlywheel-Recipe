"""External, immutable candidate-pair Provider for Driver-side Converge."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urlsplit

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import StorageBackend
from recipe.govern.pipeline.multipass._diagnostics import (
    collect_field_mismatches,
    format_field_mismatches,
)
from recipe.govern.pipeline.multipass.models import digest_json
from recipe.govern.pipeline.multipass.provider import ProviderKind, ProviderManifest, ProviderShard

CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME = "recipe.candidate_pairs"
CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION = "1"
CANDIDATE_GRAPH_ARTIFACT_KIND = "candidate-pairs-jsonl"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class CandidateGraphReference:
    """Recipe-level strong reference to one external Provider manifest.

    The MVP accepts a local/POSIX manifest path. Candidate payload shards remain at
    their external ArtifactRef locations and are never copied into ``EC_RUN_DIR``.
    """

    manifest_path: str
    manifest_digest: str
    payload_schema_name: str = CANDIDATE_GRAPH_PAYLOAD_SCHEMA_NAME
    payload_schema_version: str = CANDIDATE_GRAPH_PAYLOAD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.manifest_path, str) or not self.manifest_path.strip():
            raise ValueError("candidate graph manifest_path must be a non-empty string")
        if "://" in self.manifest_path and not self.manifest_path.startswith("file://"):
            raise ValueError("candidate graph manifest_path currently supports only POSIX/file")
        path = _local_path(self.manifest_path)
        object.__setattr__(self, "manifest_path", str(path))
        if not isinstance(self.manifest_digest, str) or not _SHA256_RE.fullmatch(
            self.manifest_digest
        ):
            raise ValueError("candidate graph manifest_digest must be a lowercase sha256")
        for name in ("payload_schema_name", "payload_schema_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"candidate graph {name} must be a non-empty string")

    @property
    def provider_kind(self) -> ProviderKind:
        return ProviderKind.CANDIDATE_GRAPH

    @property
    def fingerprint(self) -> str:
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest_digest": self.manifest_digest,
            "manifest_path": self.manifest_path,
            "payload_schema_name": self.payload_schema_name,
            "payload_schema_version": self.payload_schema_version,
            "type": self.provider_kind.value,
        }


@dataclass(frozen=True, order=True, slots=True)
class CandidateEpisodeIdentity:
    """One frozen Episode identity used by a candidate edge."""

    dataset_id: str
    source_order: int
    episode_uid: str

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise ValueError("candidate dataset_id must be a non-empty string")
        if (
            not isinstance(self.source_order, int)
            or isinstance(self.source_order, bool)
            or self.source_order < 0
        ):
            raise ValueError("candidate source_order must be a non-negative integer")
        if not isinstance(self.episode_uid, str) or not self.episode_uid.strip():
            raise ValueError("candidate episode_uid must be a non-empty string")

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "episode_uid": self.episode_uid,
            "source_order": self.source_order,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CandidateEpisodeIdentity:
        if set(raw) != {"dataset_id", "episode_uid", "source_order"}:
            raise ValueError("invalid candidate Episode identity fields")
        try:
            return cls(
                dataset_id=cast(str, raw["dataset_id"]),
                source_order=cast(int, raw["source_order"]),
                episode_uid=cast(str, raw["episode_uid"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid candidate Episode identity: {error}") from error


@dataclass(frozen=True, slots=True)
class CandidatePairRecord:
    """One canonical undirected candidate edge with a finite similarity score."""

    left: CandidateEpisodeIdentity
    right: CandidateEpisodeIdentity
    score: float

    def __post_init__(self) -> None:
        if self.left >= self.right:
            raise ValueError(
                "candidate pair endpoints must be in canonical ascending order and differ"
            )
        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
        ):
            raise ValueError("candidate pair score must be a finite number")
        object.__setattr__(self, "score", float(self.score))

    @property
    def key(self) -> tuple[str, int, str, str, int, str]:
        return (*self.left_key, *self.right_key)

    @property
    def left_key(self) -> tuple[str, int, str]:
        return self.left.dataset_id, self.left.source_order, self.left.episode_uid

    @property
    def right_key(self) -> tuple[str, int, str]:
        return self.right.dataset_id, self.right.source_order, self.right.episode_uid

    def to_dict(self) -> dict[str, object]:
        return {
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "score": self.score,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CandidatePairRecord:
        if set(raw) != {"left", "right", "score"}:
            raise ValueError("invalid candidate pair fields")
        left = raw["left"]
        right = raw["right"]
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            raise ValueError("candidate pair endpoints must be objects")
        try:
            return cls(
                left=CandidateEpisodeIdentity.from_dict(left),
                right=CandidateEpisodeIdentity.from_dict(right),
                score=cast(float, raw["score"]),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid candidate pair: {error}") from error


class CandidateGraphProvider:
    """Validate one external manifest and stream its candidate-pair shards once."""

    def __init__(self, reference: CandidateGraphReference) -> None:
        if not isinstance(reference, CandidateGraphReference):
            raise TypeError("reference must be a CandidateGraphReference")
        self.reference = reference
        self._manifest = load_candidate_graph_manifest(reference)

    @property
    def manifest(self) -> ProviderManifest:
        return self._manifest

    def iter_records(self, shard: ProviderShard) -> Iterator[Mapping[str, object]]:
        for record in self.iter_pairs(shard):
            yield record.to_dict()

    def iter_pairs(self, shard: ProviderShard) -> Iterator[CandidatePairRecord]:
        if shard not in self._manifest.shards:
            raise DataInvariantError(
                f"candidate graph shard is not referenced by manifest: {shard.logical_shard_id}"
            )
        if shard.artifact.kind != CANDIDATE_GRAPH_ARTIFACT_KIND:
            raise DataInvariantError(
                "candidate graph shard artifact kind mismatch: "
                f"logical_shard_id={shard.logical_shard_id!r}, "
                f"manifest={shard.artifact.kind!r}, "
                f"expected={CANDIDATE_GRAPH_ARTIFACT_KIND!r}"
            )
        yield from _iter_validated_pairs(_artifact_path(shard), shard)


def load_candidate_graph_manifest(reference: CandidateGraphReference) -> ProviderManifest:
    """Load and validate only the external manifest; payload I/O stays lazy."""

    path = Path(reference.manifest_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise DataInvariantError(f"candidate graph manifest is missing: {path}") from error
    except (OSError, json.JSONDecodeError) as error:
        raise DataInvariantError(
            f"failed to load candidate graph manifest {path}: {error}"
        ) from error
    if not isinstance(raw, Mapping):
        raise DataInvariantError(f"candidate graph manifest must be a JSON object: {path}")
    try:
        manifest = ProviderManifest.from_dict(raw)
    except (TypeError, ValueError) as error:
        raise DataInvariantError(f"invalid candidate graph manifest {path}: {error}") from error

    persisted = {
        "manifest_digest": manifest.manifest_digest,
        "provider_kind": manifest.provider_kind.value,
        "payload_schema_name": manifest.payload_schema_name,
        "payload_schema_version": manifest.payload_schema_version,
    }
    current = {
        "manifest_digest": reference.manifest_digest,
        "provider_kind": reference.provider_kind.value,
        "payload_schema_name": reference.payload_schema_name,
        "payload_schema_version": reference.payload_schema_version,
    }
    mismatches = list(collect_field_mismatches(persisted, current))
    logical_ids = [shard.logical_shard_id for shard in manifest.shards]
    if logical_ids != sorted(logical_ids):
        first_bad_index = next(
            index
            for index in range(1, len(logical_ids))
            if logical_ids[index] <= logical_ids[index - 1]
        )
        mismatches.append(
            (
                "shard_order",
                {
                    "count": len(logical_ids),
                    "first_bad_index": first_bad_index,
                    "previous": logical_ids[first_bad_index - 1],
                    "current": logical_ids[first_bad_index],
                },
                "strictly ascending logical_shard_id order",
            )
        )
    if mismatches:
        raise DataInvariantError(
            "candidate graph reference does not match the external manifest; "
            f"manifest_path={path}; "
            + format_field_mismatches(
                mismatches,
                persisted_label="manifest",
                current_label="reference",
            )
            + ". Recovery: use a reference generated for this exact manifest, or restore "
            "the referenced manifest."
        )
    return manifest


def parse_candidate_graph_reference(
    raw: Mapping[str, object], *, section: str
) -> CandidateGraphReference:
    """Parse the candidate graph branch of a Recipe Provider declaration."""

    expected = {
        "manifest_digest",
        "manifest_path",
        "payload_schema_name",
        "payload_schema_version",
        "type",
    }
    unknown = sorted(set(raw) - expected)
    missing = sorted(expected - set(raw))
    if missing or unknown:
        details = []
        if missing:
            details.append("missing fields: " + ", ".join(missing))
        if unknown:
            details.append("unknown fields: " + ", ".join(unknown))
        raise ConfigurationError(f"invalid {section}: {'; '.join(details)}")
    try:
        return CandidateGraphReference(
            manifest_path=cast(str, raw["manifest_path"]),
            manifest_digest=cast(str, raw["manifest_digest"]),
            payload_schema_name=cast(str, raw["payload_schema_name"]),
            payload_schema_version=cast(str, raw["payload_schema_version"]),
        )
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"invalid {section}: {error}") from error


def _iter_validated_pairs(path: Path, shard: ProviderShard) -> Iterator[CandidatePairRecord]:
    digest = hashlib.sha256()
    size_bytes = 0
    row_count = 0
    previous_key: tuple[str, int, str, str, int, str] | None = None
    try:
        with path.open("rb") as stream:
            for line_number, line in enumerate(stream, start=1):
                digest.update(line)
                size_bytes += len(line)
                row_count += 1
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, Mapping):
                        raise ValueError("record must be a JSON object")
                    record = CandidatePairRecord.from_dict(raw)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as error:
                    raise DataInvariantError(
                        f"invalid candidate pair record {path}:{line_number}: {error}"
                    ) from error
                if previous_key is not None and record.key <= previous_key:
                    raise DataInvariantError(
                        f"candidate pair records are not strictly ordered: {path}"
                    )
                previous_key = record.key
                yield record
    except OSError as error:
        raise DataInvariantError(f"failed to read candidate graph shard {path}: {error}") from error

    artifact = shard.artifact
    actual_sha256 = digest.hexdigest()
    if size_bytes != artifact.size_bytes:
        raise DataInvariantError(
            "candidate graph artifact size mismatch: "
            f"path={path}, expected_size_bytes={artifact.size_bytes}, "
            f"actual_size_bytes={size_bytes}"
        )
    if actual_sha256 != artifact.sha256:
        raise DataInvariantError(
            "candidate graph artifact digest mismatch: "
            f"path={path}, expected_sha256={artifact.sha256!r}, "
            f"actual_sha256={actual_sha256!r}"
        )
    if row_count != shard.record_count:
        raise DataInvariantError(
            "candidate graph artifact row count mismatch: "
            f"path={path}, expected_row_count={shard.record_count}, "
            f"actual_row_count={row_count}"
        )


def _artifact_path(shard: ProviderShard) -> Path:
    location = shard.artifact.location
    if location.backend is not StorageBackend.POSIX:
        raise DataInvariantError("CandidateGraphProvider currently requires POSIX artifacts")
    return Path(unquote(urlsplit(location.uri).path)).resolve(strict=False)


def _local_path(value: str) -> Path:
    if value.startswith("file://"):
        return Path(unquote(urlsplit(value).path)).expanduser().resolve(strict=False)
    return Path(value).expanduser().resolve(strict=False)
