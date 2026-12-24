"""Manifest-last persistence for bounded Incident evidence windows."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from recipe.common.observability.common.storage import write_json_object_atomic
from recipe.common.observability.evidence.incidents.models import (
    INCIDENT_SCHEMA_VERSION,
    IncidentRecord,
)
from recipe.common.observability.evidence.models import (
    EVIDENCE_BUNDLE_SCHEMA_VERSION,
    EvidenceArtifact,
    EvidenceBundleManifest,
    EvidenceCompleteness,
)
from recipe.common.observability.evidence.paths import EvidencePaths, IncidentEvidencePaths
from recipe.common.observability.evidence.ring import AtomicEvidenceRing
from recipe.common.utils.filesystem import sha256_file

INCIDENT_LOG_INDEX_SCHEMA_VERSION = "incident-log-index/v1"


def freeze_incident_bundle(
    *,
    record: IncidentRecord,
    paths: IncidentEvidencePaths,
    ring: AtomicEvidenceRing,
    repro_manifest: Mapping[str, object] | None = None,
    max_window_bytes: int,
) -> EvidenceBundleManifest:
    """Freeze current pre-event slots and publish the incident manifest last."""

    if not isinstance(max_window_bytes, int) or isinstance(max_window_bytes, bool):
        raise TypeError("max_window_bytes must be an integer")
    if max_window_bytes <= 0:
        raise ValueError("max_window_bytes must be positive")
    paths.bundle_manifest_file.unlink(missing_ok=True)
    paths.directory.mkdir(parents=True, exist_ok=True)
    write_json_object_atomic(paths.incident_file, record.to_dict())
    event_truncated = _copy_window(
        ring.ordered_files("events"), paths.event_window_file, max_window_bytes
    )
    resource_truncated = _copy_window(
        ring.ordered_files("resources"), paths.resource_window_file, max_window_bytes
    )
    write_json_object_atomic(
        paths.log_index_file,
        {
            "schema_version": INCIDENT_LOG_INDEX_SCHEMA_VERSION,
            "run_id": record.run_id,
            "incident_id": record.incident_id,
            "log_pointers": [pointer.to_dict() for pointer in record.log_pointers],
        },
    )
    missing = set(record.missing)
    if event_truncated:
        missing.add("event_window_truncated")
    if resource_truncated:
        missing.add("resource_window_truncated")
    if repro_manifest is None:
        missing.add("repro_manifest")
    else:
        write_json_object_atomic(paths.repro_manifest_file, repro_manifest)
    files = tuple(
        _artifact(path, paths.directory)
        for path in sorted(paths.directory.iterdir())
        if path.is_file() and path != paths.bundle_manifest_file
    )
    manifest = EvidenceBundleManifest(
        run_id=record.run_id,
        created_at=_utc_now(),
        completeness=(EvidenceCompleteness.PARTIAL if missing else EvidenceCompleteness.COMPLETE),
        files=files,
        last_trusted_at=record.last_seen_at,
        sample_count=_count_lines(paths.event_window_file)
        + _count_lines(paths.resource_window_file),
        truncated_fields=int(event_truncated) + int(resource_truncated),
        missing=tuple(sorted(missing)),
    )
    write_json_object_atomic(paths.bundle_manifest_file, manifest.to_dict())
    return manifest


def attach_repro_manifest(
    *,
    paths: IncidentEvidencePaths,
    manifest: Mapping[str, object],
) -> EvidenceBundleManifest:
    """Attach a validated repro manifest without trusting or rewriting evidence windows."""

    try:
        raw = json.loads(paths.bundle_manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read incident bundle manifest: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError("incident bundle manifest must be a JSON object")
    current = EvidenceBundleManifest.from_dict(raw)
    _verify_declared_artifacts(paths, current)

    write_json_object_atomic(paths.repro_manifest_file, manifest)
    files = tuple(
        _artifact(path, paths.directory)
        for path in sorted(paths.directory.iterdir())
        if path.is_file() and path != paths.bundle_manifest_file
    )
    missing = tuple(item for item in current.missing if item != "repro_manifest")
    updated = EvidenceBundleManifest(
        run_id=current.run_id,
        created_at=_utc_now(),
        completeness=(EvidenceCompleteness.PARTIAL if missing else EvidenceCompleteness.COMPLETE),
        files=files,
        last_trusted_at=current.last_trusted_at,
        sample_count=current.sample_count,
        dropped_records=current.dropped_records,
        truncated_fields=current.truncated_fields,
        missing=missing,
    )
    write_json_object_atomic(paths.bundle_manifest_file, updated.to_dict())
    return updated


def index_incident_in_run_bundle(
    *,
    run_paths: EvidencePaths,
    incident_paths: IncidentEvidencePaths,
    incident_manifest: EvidenceBundleManifest,
) -> EvidenceBundleManifest | None:
    """Add one complete Incident publication to an existing Run-level manifest."""

    if not run_paths.bundle_manifest_file.is_file():
        return None
    try:
        raw = json.loads(run_paths.bundle_manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read Run bundle manifest: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError("Run bundle manifest must be a JSON object")
    current = EvidenceBundleManifest.from_dict(raw)
    if current.run_id != incident_manifest.run_id:
        raise ValueError(
            "Incident run_id does not match Run bundle manifest: "
            f"{incident_manifest.run_id!r} != {current.run_id!r}"
        )
    _verify_run_artifacts(run_paths, current)
    _verify_declared_artifacts(incident_paths, incident_manifest)

    additions = {
        artifact.path: artifact
        for artifact in _incident_run_artifacts(
            run_paths=run_paths,
            incident_paths=incident_paths,
            incident_manifest=incident_manifest,
        )
    }
    merged = {artifact.path: artifact for artifact in current.files}
    merged.update(additions)
    updated = EvidenceBundleManifest(
        run_id=current.run_id,
        created_at=_utc_now(),
        completeness=current.completeness,
        files=tuple(merged[path] for path in sorted(merged)),
        last_trusted_at=_latest_timestamp(
            current.last_trusted_at, incident_manifest.last_trusted_at
        ),
        sample_count=current.sample_count,
        dropped_records=current.dropped_records,
        truncated_fields=current.truncated_fields,
        missing=current.missing,
    )
    write_json_object_atomic(run_paths.bundle_manifest_file, updated.to_dict())
    return updated


def _incident_run_artifacts(
    *,
    run_paths: EvidencePaths,
    incident_paths: IncidentEvidencePaths,
    incident_manifest: EvidenceBundleManifest,
) -> tuple[EvidenceArtifact, ...]:
    prefix = incident_paths.directory.relative_to(run_paths.directory)
    artifacts = [
        EvidenceArtifact(
            path=(prefix / artifact.path).as_posix(),
            size_bytes=artifact.size_bytes,
            checksum=artifact.checksum,
            schema_version=artifact.schema_version,
        )
        for artifact in incident_manifest.files
    ]
    artifacts.append(
        EvidenceArtifact(
            path=incident_paths.bundle_manifest_file.relative_to(run_paths.directory).as_posix(),
            size_bytes=incident_paths.bundle_manifest_file.stat().st_size,
            checksum="sha256:" + sha256_file(incident_paths.bundle_manifest_file),
            schema_version=EVIDENCE_BUNDLE_SCHEMA_VERSION,
        )
    )
    return tuple(artifacts)


def _verify_run_artifacts(paths: EvidencePaths, manifest: EvidenceBundleManifest) -> None:
    for artifact in manifest.files:
        target = paths.directory / artifact.path
        if not target.is_file():
            raise ValueError(f"Run evidence artifact is missing: {artifact.path}")
        payload = target.read_bytes()
        checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
        if len(payload) != artifact.size_bytes or checksum != artifact.checksum:
            raise ValueError(f"Run evidence artifact checksum mismatch: {artifact.path}")


def _latest_timestamp(first: str | None, second: str | None) -> str | None:
    if first is None:
        return second
    if second is None:
        return first
    return max(first, second)


def _verify_declared_artifacts(
    paths: IncidentEvidencePaths, manifest: EvidenceBundleManifest
) -> None:
    for artifact in manifest.files:
        target = paths.directory / artifact.path
        if not target.is_file():
            raise ValueError(f"incident artifact is missing: {artifact.path}")
        payload = target.read_bytes()
        checksum = "sha256:" + hashlib.sha256(payload).hexdigest()
        if len(payload) != artifact.size_bytes or checksum != artifact.checksum:
            raise ValueError(f"incident artifact checksum mismatch: {artifact.path}")


def _copy_window(sources: tuple[Path, ...], target: Path, max_bytes: int) -> bool:
    payload = bytearray()
    truncated = False
    for source in sources:
        data = source.read_bytes()
        remaining = max_bytes - len(payload)
        if remaining <= 0:
            truncated = True
            break
        if len(data) > remaining:
            payload.extend(data[:remaining])
            truncated = True
            break
        payload.extend(data)
    _write_atomic_bytes(target, bytes(payload))
    return truncated


def _write_atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _artifact(path: Path, root: Path) -> EvidenceArtifact:
    return EvidenceArtifact(
        path=path.relative_to(root).as_posix(),
        size_bytes=path.stat().st_size,
        checksum="sha256:" + sha256_file(path),
        schema_version=_schema_for(path),
    )


def _schema_for(path: Path) -> str:
    if path.name == "incident.json":
        return INCIDENT_SCHEMA_VERSION
    if path.name == "log-index.json":
        return INCIDENT_LOG_INDEX_SCHEMA_VERSION
    if path.name == "repro-manifest.json":
        return str(_load_schema_version(path))
    return "evidence-ring-record/v1"


def _load_schema_version(path: Path) -> str:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "unknown"
    if isinstance(raw, Mapping):
        schema_version = raw.get("schema_version")
        if isinstance(schema_version, str):
            return schema_version
    return "unknown"


def _count_lines(path: Path) -> int:
    with path.open("rb") as stream:
        return sum(1 for line in stream if line.strip())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
