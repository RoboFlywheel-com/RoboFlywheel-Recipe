"""Deterministic bounded selection of diagnostics for one Run."""

from __future__ import annotations

import hashlib
import json
import math
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import cast

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.observability.common.paths import RunControlPaths
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.observability.common.storage import load_error_records, load_status_snapshot
from recipe.common.observability.diagnostics.models import (
    MAX_DIAGNOSTIC_SCOPE_VALUES,
    CodePointer,
    CodePointerRole,
    DiagnosticCompleteness,
    DiagnosticReference,
    DiagnosticScope,
    DiagnosticSliceManifest,
    DiagnosticTimeWindow,
)
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.evidence.paths import resolve_evidence_paths
from recipe.common.observability.logging.index import load_log_manifest
from recipe.common.observability.logging.manifest import LogAvailability, LogManifest, LogPointer
from recipe.common.observability.logging.reader import (
    iter_json_lines,
    resolve_local_driver_log_files,
)
from recipe.common.observability.status.models import RunErrorRecord, RunStatusSnapshot
from recipe.common.utils.filesystem import sha256_file

_DEFAULT_PRE_SECONDS = 30.0
_DEFAULT_POST_SECONDS = 30.0
_DEFAULT_MAX_LOG_BYTES = 4 * 1024 * 1024
_DEFAULT_MAX_LOG_RECORDS = 200
_DEFAULT_MAX_LOG_SOURCES = 8
_DEFAULT_MAX_ERROR_RECORDS = 16
_DEFAULT_MAX_EVENT_REFS = 24
_AGENT_CONTEXT_TEXT_LIMIT = 512
_AGENT_CONTEXT_PATH_LIMIT = 1024


@dataclass(frozen=True, slots=True)
class DiagnosticLocateLimits:
    pre_seconds: float = _DEFAULT_PRE_SECONDS
    post_seconds: float = _DEFAULT_POST_SECONDS
    max_log_bytes: int = _DEFAULT_MAX_LOG_BYTES
    max_log_records: int = _DEFAULT_MAX_LOG_RECORDS
    max_log_sources: int = _DEFAULT_MAX_LOG_SOURCES
    max_error_records: int = _DEFAULT_MAX_ERROR_RECORDS

    def __post_init__(self) -> None:
        for field_name, value in (
            ("pre_seconds", self.pre_seconds),
            ("post_seconds", self.post_seconds),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{field_name} must be a non-negative number")
        for field_name, value in (
            ("max_log_bytes", self.max_log_bytes),
            ("max_log_records", self.max_log_records),
            ("max_log_sources", self.max_log_sources),
            ("max_error_records", self.max_error_records),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


def locate_diagnostic_slice(
    *,
    run_id: str,
    paths: RunControlPaths,
    incident_id: str | None = None,
    limits: DiagnosticLocateLimits | None = None,
    clock: Callable[[], datetime] | None = None,
) -> DiagnosticSliceManifest:
    """Build a deterministic slice without model calls or unbounded scans."""

    effective_limits = limits or DiagnosticLocateLimits()
    now = clock() if clock is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("clock must return a timezone-aware datetime")

    missing: list[str] = []
    truncation: dict[str, int] = {}
    status = _load_optional_status(paths.status_file, run_id=run_id, missing=missing)
    incident = _load_optional_incident(
        paths,
        run_id=run_id,
        incident_id=incident_id,
        missing=missing,
    )
    errors = _load_and_validate_errors(paths.errors_file, run_id=run_id)
    selected_errors = _select_errors(errors, maximum=effective_limits.max_error_records)
    if len(selected_errors) < len(errors):
        truncation["error_records"] = len(errors) - len(selected_errors)
    if not errors:
        missing.append("error_records")

    window, selection_reason = _select_time_window(
        selected_errors,
        incident=incident,
        status=status,
        now=now,
        pre_seconds=effective_limits.pre_seconds,
        post_seconds=effective_limits.post_seconds,
    )
    if incident_id is not None and incident is None:
        selection_reason = f"incident {incident_id!r} was unavailable; " + selection_reason
    raw_failure_signatures = _unique(
        value
        for value in (
            None if incident is None else incident.failure_signature.value,
            *(error.failure_signature for error in selected_errors),
        )
        if value is not None
    )
    raw_stage_names = _unique(
        value
        for value in (
            None if incident is None else incident.stage_name,
            *(error.stage_name for error in selected_errors),
        )
        if value is not None
    )
    raw_task_ids = _unique(
        value
        for value in (
            None if incident is None else incident.task_id,
            *(error.task_id for error in selected_errors),
        )
        if value is not None
    )

    manifest = _load_optional_log_manifest(paths, run_id=run_id, missing=missing)
    files = resolve_local_driver_log_files(
        paths,
        paths.log_manifest_file,
        expected_run_id=run_id,
        allow_missing=True,
    )
    if not files:
        missing.append("driver_logs")
    log_pointers, log_records, log_truncation = _select_log_material(
        files,
        paths=paths,
        run_id=run_id,
        window=window,
        stage_names=raw_stage_names,
        task_ids=raw_task_ids,
        failure_signatures=raw_failure_signatures,
        limits=effective_limits,
    )
    _merge_counts(truncation, log_truncation)
    if incident is not None:
        log_pointers = _merge_log_pointers(
            incident.log_pointers,
            log_pointers,
            maximum=effective_limits.max_log_sources,
            truncation=truncation,
        )
        missing.extend(f"incident:{incident.incident_id}:{item}" for item in incident.missing)
    if manifest is not None:
        log_pointers = _merge_log_pointers(
            log_pointers,
            tuple(
                pointer
                for pointer in manifest.sources
                if pointer.source != "driver" and pointer.availability is LogAvailability.AVAILABLE
            ),
            maximum=effective_limits.max_log_sources,
            truncation=truncation,
        )
    _record_unavailable_manifest_sources(manifest, missing)
    failure_signatures = tuple(_agent_context_text(value) for value in raw_failure_signatures)

    status_refs = (
        (_file_reference("status:current", "run_status", paths.status_file, paths),)
        if status is not None
        else ()
    )
    error_refs = _error_references(selected_errors, paths)
    event_refs, code_pointers, event_ref_omitted = _code_evidence(log_records)
    if event_ref_omitted:
        truncation["event_refs"] = event_ref_omitted

    runtime_code_digest = _first_string(log_records, "runtime_code_digest")
    code_identity = (
        DiagnosticReference(
            reference_id="code:runtime",
            source="runtime_code",
            locator="repository",
            identity=runtime_code_digest,
        )
        if runtime_code_digest is not None
        else None
    )
    if code_identity is None:
        missing.append("runtime_code_identity")

    scope, scope_truncation = _build_scope(
        selected_errors,
        log_records,
        incident=incident,
        status=status,
    )
    _merge_counts(truncation, scope_truncation)
    if (
        incident is None
        and not selected_errors
        and not any(record.get("failure_signature") for record in log_records)
    ):
        completeness = DiagnosticCompleteness.INSUFFICIENT
    elif missing or truncation:
        completeness = DiagnosticCompleteness.PARTIAL
    else:
        completeness = DiagnosticCompleteness.COMPLETE

    if status is None and incident is None and not errors and not files:
        raise ValueError(f"no diagnostic inputs are available under {paths.directory}")

    return DiagnosticSliceManifest(
        run_id=run_id,
        generated_at=_format_timestamp(now),
        incident_id=incident_id,
        failure_signatures=failure_signatures,
        selection_reason=selection_reason,
        scope=scope,
        time_window=window,
        status_refs=status_refs,
        error_refs=error_refs,
        event_refs=event_refs,
        evidence_refs=((_incident_reference(incident, paths),) if incident is not None else ()),
        log_pointers=log_pointers,
        code_identity=code_identity,
        code_pointers=code_pointers,
        completeness=completeness,
        missing_sources=_unique(missing),
        truncation_counts=tuple(sorted(truncation.items())),
        recommended_queries=_recommended_queries(
            run_id=run_id,
            failure_signatures=failure_signatures,
            stages=scope.stages,
            tasks=scope.tasks,
        ),
    )


def _load_optional_incident(
    paths: RunControlPaths,
    *,
    run_id: str,
    incident_id: str | None,
    missing: list[str],
) -> IncidentRecord | None:
    if incident_id is None:
        return None
    incident_path = resolve_evidence_paths(paths).incident(incident_id).incident_file
    if not incident_path.is_file():
        missing.append(f"incident:{incident_id}")
        return None
    try:
        raw = json.loads(incident_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read incident {incident_id!r}: {error}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"incident {incident_id!r} must contain one JSON object")
    incident = IncidentRecord.from_dict(cast(Mapping[str, object], raw))
    if incident.run_id != run_id:
        raise ValueError(
            f"incident run_id mismatch: expected {run_id!r}, found {incident.run_id!r}"
        )
    if incident.incident_id != incident_id:
        raise ValueError(
            f"incident_id mismatch: expected {incident_id!r}, found {incident.incident_id!r}"
        )
    return incident


def _incident_reference(
    incident: IncidentRecord,
    paths: RunControlPaths,
) -> DiagnosticReference:
    path = resolve_evidence_paths(paths).incident(incident.incident_id).incident_file
    return DiagnosticReference(
        reference_id=f"incident:{incident.incident_id}",
        source="incident",
        locator=path.relative_to(paths.directory).as_posix(),
        checksum=_checksum(path),
        identity=_object_digest(incident.to_dict()),
        selector=(("failure_signature", _agent_context_text(incident.failure_signature.value)),),
    )


def _merge_log_pointers(
    primary: Sequence[LogPointer],
    secondary: Sequence[LogPointer],
    *,
    maximum: int,
    truncation: dict[str, int],
) -> tuple[LogPointer, ...]:
    merged: list[LogPointer] = []
    seen: set[tuple[str, str, int | None, int | None]] = set()
    for pointer in (*primary, *secondary):
        identity = (
            pointer.source,
            pointer.path_or_backend,
            pointer.byte_start,
            pointer.byte_end,
        )
        if identity in seen:
            continue
        seen.add(identity)
        merged.append(pointer)
    if len(merged) > maximum:
        truncation["log_sources"] = truncation.get("log_sources", 0) + len(merged) - maximum
    return tuple(merged[:maximum])


def _load_optional_status(
    path: Path,
    *,
    run_id: str,
    missing: list[str],
) -> RunStatusSnapshot | None:
    if not path.is_file():
        missing.append("run_status")
        return None
    status = load_status_snapshot(path)
    if status.run_id != run_id:
        raise ValueError(f"status run_id mismatch: expected {run_id!r}, found {status.run_id!r}")
    return status


def _load_and_validate_errors(path: Path, *, run_id: str) -> tuple[RunErrorRecord, ...]:
    records = load_error_records(path)
    mismatches = sorted({record.run_id for record in records if record.run_id != run_id})
    if mismatches:
        raise ValueError(
            f"errors run_id mismatch: expected {run_id!r}, found {', '.join(mismatches)!r}"
        )
    return records


def _select_errors(
    records: Sequence[RunErrorRecord],
    *,
    maximum: int,
) -> tuple[RunErrorRecord, ...]:
    if not records:
        return ()
    ordered = sorted(records, key=lambda record: _parse_timestamp(record.occurred_at))
    terminal = [record for record in ordered if record.action == "terminate"]
    anchor = terminal[-1] if terminal else ordered[-1]
    related = [record for record in ordered if record.failure_signature == anchor.failure_signature]
    return tuple(related[-maximum:])


def _select_time_window(
    errors: Sequence[RunErrorRecord],
    *,
    incident: IncidentRecord | None,
    status: RunStatusSnapshot | None,
    now: datetime,
    pre_seconds: float,
    post_seconds: float,
) -> tuple[DiagnosticTimeWindow, str]:
    if incident is not None:
        start = _parse_timestamp(incident.first_seen_at)
        end = _parse_timestamp(incident.last_seen_at)
        basis = "incident_event_window"
        reason = f"selected incident {incident.incident_id!r} trigger and event window"
    elif errors:
        start = min(_parse_timestamp(record.first_occurred_at) for record in errors)
        end = max(_parse_timestamp(record.occurred_at) for record in errors)
        basis = "representative_failure_with_adjacency"
        reason = (
            "selected the latest terminal failure signature"
            if any(record.action == "terminate" for record in errors)
            else "selected the latest recorded failure signature"
        )
    elif status is not None:
        start = _parse_timestamp(status.last_progress_at)
        end = _parse_timestamp(status.updated_at)
        basis = "last_progress_and_status_update"
        reason = "no error record was available; selected the last observed progress window"
    else:
        start = now
        end = now
        basis = "locator_invocation"
        reason = "only operational logs were available"
    start -= timedelta(seconds=pre_seconds)
    end += timedelta(seconds=post_seconds)
    return (
        DiagnosticTimeWindow(
            start=_format_timestamp(start),
            end=_format_timestamp(end),
            basis=basis,
            clock_uncertainty=0.0,
        ),
        reason,
    )


def _load_optional_log_manifest(
    paths: RunControlPaths,
    *,
    run_id: str,
    missing: list[str],
) -> LogManifest | None:
    if not paths.log_manifest_file.is_file():
        missing.append("log_manifest")
        return None
    manifest = load_log_manifest(paths.log_manifest_file)
    if manifest.run_id != run_id:
        raise ValueError(
            f"log manifest run_id mismatch: expected {run_id!r}, found {manifest.run_id!r}"
        )
    return manifest


def _select_log_material(
    files: Sequence[Path],
    *,
    paths: RunControlPaths,
    run_id: str,
    window: DiagnosticTimeWindow,
    stage_names: tuple[str, ...],
    task_ids: tuple[str, ...],
    failure_signatures: tuple[str, ...],
    limits: DiagnosticLocateLimits,
) -> tuple[
    tuple[LogPointer, ...],
    tuple[Mapping[str, object], ...],
    dict[str, int],
]:
    remaining = limits.max_log_bytes
    selected: list[tuple[LogPointer, tuple[Mapping[str, object], ...]]] = []
    truncation: dict[str, int] = {}
    source_candidates = list(reversed(files))
    if len(source_candidates) > limits.max_log_sources:
        truncation["log_sources"] = len(source_candidates) - limits.max_log_sources
        source_candidates = source_candidates[: limits.max_log_sources]
    start_time = _parse_timestamp(window.start)
    end_time = _parse_timestamp(window.end)
    query = _log_query(
        run_id=run_id,
        stage_names=stage_names,
        task_ids=task_ids,
        failure_signatures=failure_signatures,
    )
    for path in source_candidates:
        if remaining <= 0:
            truncation["log_bytes"] = truncation.get("log_bytes", 0) + path.stat().st_size
            continue
        payload, byte_start, bytes_read, cut = _read_log_suffix(path, remaining)
        remaining -= bytes_read
        if cut:
            truncation["log_bytes"] = truncation.get("log_bytes", 0) + byte_start
        records = tuple(
            record
            for record in iter_json_lines(payload)
            if record.get("run_id") == run_id
            and _record_in_window(record, start=start_time, end=end_time)
        )
        pointer = _log_pointer(
            path,
            paths=paths,
            payload=payload,
            byte_start=byte_start,
            records=records,
            query=query,
            truncated=cut,
        )
        selected.append((pointer, records))
    selected.reverse()
    records = tuple(record for _, values in selected for record in values)
    if len(records) > limits.max_log_records:
        truncation["log_records"] = len(records) - limits.max_log_records
        records = _rank_log_records(
            records,
            failure_signatures=failure_signatures,
            stages=stage_names,
            tasks=task_ids,
            maximum=limits.max_log_records,
        )
    return tuple(pointer for pointer, _ in selected), records, truncation


def _read_log_suffix(path: Path, maximum: int) -> tuple[bytes, int, int, bool]:
    size = path.stat().st_size
    if size <= maximum:
        payload = path.read_bytes()
        return payload, 0, len(payload), False
    start = size - maximum
    with path.open("rb") as stream:
        stream.seek(start - 1)
        preceding = stream.read(1)
        payload = stream.read(maximum)
    discarded = 0
    if preceding != b"\n":
        prefix, separator, remainder = payload.partition(b"\n")
        discarded = len(prefix) + len(separator)
        payload = remainder
    return payload, start + discarded, maximum, True


def _log_pointer(
    path: Path,
    *,
    paths: RunControlPaths,
    payload: bytes,
    byte_start: int,
    records: Sequence[Mapping[str, object]],
    query: tuple[tuple[str, str], ...],
    truncated: bool,
) -> LogPointer:
    sequences = [
        cast(int, record["sequence"])
        for record in records
        if isinstance(record.get("sequence"), int)
        and not isinstance(record.get("sequence"), bool)
        and cast(int, record["sequence"]) >= 0
    ]
    timestamps = [
        cast(str, record["observed_at"])
        for record in records
        if isinstance(record.get("observed_at"), str)
    ]
    relative = path.resolve().relative_to(paths.directory.resolve()).as_posix()
    return LogPointer(
        source="driver",
        format="operational-jsonl/v1",
        path_or_backend=relative,
        availability=LogAvailability.AVAILABLE,
        timestamp_start=min(timestamps) if timestamps else None,
        timestamp_end=max(timestamps) if timestamps else None,
        sequence_start=min(sequences) if sequences else None,
        sequence_end=max(sequences) if sequences else None,
        byte_start=byte_start,
        byte_end=byte_start + len(payload),
        checksum=f"sha256:{hashlib.sha256(payload).hexdigest()}",
        query=query,
        truncated=truncated,
        rotation_index=_rotation_index(path, paths.driver_log_file),
    )


def _record_in_window(
    record: Mapping[str, object],
    *,
    start: datetime,
    end: datetime,
) -> bool:
    observed_at = record.get("observed_at")
    if not isinstance(observed_at, str):
        return False
    try:
        observed = _parse_timestamp(observed_at)
    except ValueError:
        return False
    return start <= observed <= end


def _rank_log_records(
    records: Sequence[Mapping[str, object]],
    *,
    failure_signatures: tuple[str, ...],
    stages: tuple[str, ...],
    tasks: tuple[str, ...],
    maximum: int,
) -> tuple[Mapping[str, object], ...]:
    signatures = set(failure_signatures)
    stage_set = set(stages)
    task_set = set(tasks)

    def score(record: Mapping[str, object]) -> tuple[int, str, int]:
        relevance = 0
        if record.get("failure_signature") in signatures:
            relevance += 4
        if record.get("task_id") in task_set:
            relevance += 2
        if record.get("stage_name") in stage_set:
            relevance += 1
        timestamp = record.get("observed_at")
        sequence = record.get("sequence")
        return (
            relevance,
            timestamp if isinstance(timestamp, str) else "",
            sequence if isinstance(sequence, int) and not isinstance(sequence, bool) else 0,
        )

    chosen_ids = {id(record) for record in sorted(records, key=score, reverse=True)[:maximum]}
    return tuple(record for record in records if id(record) in chosen_ids)


def _build_scope(
    errors: Sequence[RunErrorRecord],
    log_records: Sequence[Mapping[str, object]],
    *,
    incident: IncidentRecord | None,
    status: RunStatusSnapshot | None,
) -> tuple[DiagnosticScope, dict[str, int]]:
    stages = [_agent_context_text(record.stage_name) for record in errors]
    if incident is not None and incident.stage_name is not None:
        stages.insert(0, _agent_context_text(incident.stage_name))
    if status is not None and status.current_stage is not None:
        stages.append(_agent_context_text(status.current_stage))
    stages.extend(_strings(log_records, "stage_name"))
    tasks = [_agent_context_text(record.task_id) for record in errors if record.task_id is not None]
    if incident is not None and incident.task_id is not None:
        tasks.insert(0, _agent_context_text(incident.task_id))
    tasks.extend(_strings(log_records, "task_id"))
    nodes = [_agent_context_text(record.node_id) for record in errors if record.node_id is not None]
    if incident is not None:
        nodes[0:0] = [_agent_context_text(value) for value in incident.topology.node_ids]
    nodes.extend(_strings(log_records, "node_id"))
    workers = (
        []
        if incident is None
        else [_agent_context_text(value) for value in incident.topology.worker_ids]
    )
    workers.extend(_strings(log_records, "worker_id"))
    attempts = [] if incident is None or incident.attempt is None else [incident.attempt]
    attempts.extend(_integers(log_records, "attempt"))
    episode_uids = [_agent_context_text(uid) for record in errors for uid in record.episode_uids]
    if incident is not None:
        episode_uids[0:0] = [
            _agent_context_text(item.episode_uid) for item in incident.episode_samples
        ]
    for record in log_records:
        samples = record.get("episode_uid_sample")
        if isinstance(samples, list):
            episode_uids.extend(
                _agent_context_text(item) for item in samples if isinstance(item, str) and item
            )
    episode_count = max(
        [record.episode_count for record in errors]
        + [
            cast(int, record["episode_count"])
            for record in log_records
            if isinstance(record.get("episode_count"), int)
            and not isinstance(record.get("episode_count"), bool)
        ]
        + [len(set(episode_uids))]
    )
    truncation: dict[str, int] = {}
    bounded_stages = _bounded_unique(stages, "scope_stages", truncation)
    bounded_tasks = _bounded_unique(tasks, "scope_tasks", truncation)
    bounded_attempts = _bounded_unique_integers(attempts, "scope_attempts", truncation)
    bounded_nodes = _bounded_unique(nodes, "scope_nodes", truncation)
    bounded_workers = _bounded_unique(workers, "scope_workers", truncation)
    unique_episode_uids = _unique(episode_uids)
    if len(unique_episode_uids) > 16:
        truncation["scope_episode_uid_sample"] = len(unique_episode_uids) - 16
    return DiagnosticScope(
        stages=bounded_stages,
        tasks=bounded_tasks,
        attempts=bounded_attempts,
        nodes=bounded_nodes,
        workers=bounded_workers,
        episode_count=episode_count,
        episode_uid_sample=unique_episode_uids[:16],
    ), truncation


def _error_references(
    errors: Sequence[RunErrorRecord],
    paths: RunControlPaths,
) -> tuple[DiagnosticReference, ...]:
    if not errors:
        return ()
    file_checksum = _checksum(paths.errors_file)
    locator = paths.errors_file.relative_to(paths.directory).as_posix()
    return tuple(
        DiagnosticReference(
            reference_id=f"error:{index}",
            source="run_error",
            locator=locator,
            checksum=file_checksum,
            identity=_object_digest(error.to_dict()),
            selector=(
                ("failure_signature", _agent_context_text(error.failure_signature)),
                ("occurred_at", _agent_context_text(error.occurred_at)),
            ),
        )
        for index, error in enumerate(errors, start=1)
    )


def _code_evidence(
    records: Sequence[Mapping[str, object]],
) -> tuple[
    tuple[DiagnosticReference, ...],
    tuple[CodePointer, ...],
    int,
]:
    candidates = [record for record in records if _has_code_location(record)]
    omitted = max(0, len(candidates) - _DEFAULT_MAX_EVENT_REFS)
    candidates = candidates[-_DEFAULT_MAX_EVENT_REFS:]
    references: list[DiagnosticReference] = []
    pointers: list[CodePointer] = []
    seen_pointers: set[tuple[object, ...]] = set()
    for index, record in enumerate(candidates, start=1):
        reference_id = f"log-record:{index}"
        references.append(
            DiagnosticReference(
                reference_id=reference_id,
                source="operational_log",
                locator="logs/manifest.json",
                identity=_object_digest(record),
                selector=_record_selector(record),
            )
        )
        frames = _stack_frames(record)
        if frames:
            symptom = frames[-1]
            _append_code_pointer(
                pointers,
                seen_pointers,
                symptom,
                role=CodePointerRole.SYMPTOM_FRAME,
                code_identity=_optional_record_string(record, "runtime_code_digest"),
                reference_id=reference_id,
            )
            first_project = next(
                (frame for frame in frames if frame.get("project_code") is True),
                None,
            )
            if first_project is not None:
                _append_code_pointer(
                    pointers,
                    seen_pointers,
                    first_project,
                    role=CodePointerRole.FIRST_PROJECT_FRAME,
                    code_identity=_optional_record_string(record, "runtime_code_digest"),
                    reference_id=reference_id,
                )
            for frame in frames:
                if frame is symptom or frame is first_project:
                    continue
                _append_code_pointer(
                    pointers,
                    seen_pointers,
                    frame,
                    role=CodePointerRole.EXCEPTION_CHAIN_FRAME,
                    code_identity=_optional_record_string(record, "runtime_code_digest"),
                    reference_id=reference_id,
                )
        _append_event_owner(pointers, seen_pointers, record, reference_id=reference_id)
    return tuple(references), tuple(pointers[:64]), omitted + max(0, len(pointers) - 64)


def _append_event_owner(
    pointers: list[CodePointer],
    seen: set[tuple[object, ...]],
    record: Mapping[str, object],
    *,
    reference_id: str,
) -> None:
    frame = {
        "source_file": record.get("source_file"),
        "source_function": record.get("source_function"),
        "source_line": record.get("source_line"),
        "project_code": str(record.get("source_file", "")).startswith("recipe/"),
    }
    _append_code_pointer(
        pointers,
        seen,
        frame,
        role=CodePointerRole.EVENT_OWNER,
        code_identity=_optional_record_string(record, "runtime_code_digest"),
        reference_id=reference_id,
    )


def _append_code_pointer(
    pointers: list[CodePointer],
    seen: set[tuple[object, ...]],
    frame: Mapping[str, object],
    *,
    role: CodePointerRole,
    code_identity: str | None,
    reference_id: str,
) -> None:
    raw_source_file = frame.get("source_file")
    raw_source_function = frame.get("source_function")
    source_line = frame.get("source_line")
    project_code = frame.get("project_code")
    if (
        not isinstance(raw_source_file, str)
        or not isinstance(raw_source_function, str)
        or not isinstance(source_line, int)
        or isinstance(source_line, bool)
        or source_line <= 0
        or not isinstance(project_code, bool)
    ):
        return
    source_file = _safe_repository_path(raw_source_file)
    source_function = _agent_context_text(raw_source_function)
    if source_file is None or not source_function.strip():
        return
    key = (role, source_file, source_function, source_line, code_identity)
    if key in seen:
        return
    seen.add(key)
    pointers.append(
        CodePointer(
            role=role,
            source_file=source_file,
            source_function=source_function,
            source_line=source_line,
            project_code=project_code,
            code_identity=code_identity,
            reference_ids=(reference_id,),
        )
    )


def _file_reference(
    reference_id: str,
    source: str,
    path: Path,
    paths: RunControlPaths,
) -> DiagnosticReference:
    return DiagnosticReference(
        reference_id=reference_id,
        source=source,
        locator=path.relative_to(paths.directory).as_posix(),
        checksum=_checksum(path),
    )


def _record_unavailable_manifest_sources(
    manifest: LogManifest | None,
    missing: list[str],
) -> None:
    if manifest is None:
        return
    for pointer in manifest.sources:
        if pointer.availability is LogAvailability.UNAVAILABLE:
            missing.append(f"log:{pointer.source}:{pointer.unavailable_reason}")
        elif pointer.source != "driver":
            missing.append(f"external_log_content_not_collected:{pointer.source}")


def _recommended_queries(
    *,
    run_id: str,
    failure_signatures: tuple[str, ...],
    stages: tuple[str, ...],
    tasks: tuple[str, ...],
) -> tuple[str, ...]:
    command = ["recipe-logs", "--run-id", _agent_context_text(run_id)]
    if failure_signatures:
        command.extend(("--failure-signature", _agent_context_text(failure_signatures[0])))
    elif tasks:
        command.extend(("--task-id", _agent_context_text(tasks[0])))
    elif stages:
        command.extend(("--stage", _agent_context_text(stages[0])))
    command.extend(("--tail", "100"))
    return (shlex.join(command),)


def _record_selector(record: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for field_name in ("sequence", "observed_at", "failure_signature"):
        value = record.get(field_name)
        if isinstance(value, str) and value.strip():
            pairs.append((field_name, _agent_context_text(value)))
        elif isinstance(value, int) and not isinstance(value, bool):
            pairs.append((field_name, str(value)))
    return tuple(pairs)


def _stack_frames(record: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    raw = record.get("stack_frames")
    if not isinstance(raw, list):
        return ()
    return tuple(cast(Mapping[str, object], item) for item in raw if isinstance(item, Mapping))


def _has_code_location(record: Mapping[str, object]) -> bool:
    return bool(_stack_frames(record)) or (
        isinstance(record.get("source_file"), str)
        and isinstance(record.get("source_function"), str)
        and isinstance(record.get("source_line"), int)
        and not isinstance(record.get("source_line"), bool)
    )


def _log_query(
    *,
    run_id: str,
    stage_names: tuple[str, ...],
    task_ids: tuple[str, ...],
    failure_signatures: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    pairs = [("run_id", _agent_context_text(run_id))]
    if stage_names:
        pairs.append(("stage_name", _agent_context_text(stage_names[0])))
    if task_ids:
        pairs.append(("task_id", _agent_context_text(task_ids[0])))
    if failure_signatures:
        pairs.append(("failure_signature", _agent_context_text(failure_signatures[0])))
    return tuple(pairs)


def _rotation_index(path: Path, driver_log_file: Path) -> int:
    if path == driver_log_file:
        return 0
    suffix = path.name.removeprefix(f"{driver_log_file.name}.")
    return int(suffix) if suffix.isdigit() else 0


def _strings(records: Sequence[Mapping[str, object]], field_name: str) -> list[str]:
    return [
        _agent_context_text(cast(str, record[field_name]))
        for record in records
        if isinstance(record.get(field_name), str) and cast(str, record[field_name]).strip()
    ]


def _integers(records: Sequence[Mapping[str, object]], field_name: str) -> list[int]:
    return [
        cast(int, record[field_name])
        for record in records
        if isinstance(record.get(field_name), int)
        and not isinstance(record.get(field_name), bool)
        and cast(int, record[field_name]) >= 0
    ]


def _first_string(records: Sequence[Mapping[str, object]], field_name: str) -> str | None:
    return next(
        (
            _agent_context_text(cast(str, record[field_name]))
            for record in records
            if isinstance(record.get(field_name), str) and cast(str, record[field_name]).strip()
        ),
        None,
    )


def _optional_record_string(record: Mapping[str, object], field_name: str) -> str | None:
    value = record.get(field_name)
    return _agent_context_text(value) if isinstance(value, str) and value.strip() else None


def _agent_context_text(value: str, *, limit: int = _AGENT_CONTEXT_TEXT_LIMIT) -> str:
    return sanitize_text(value, limit=limit)


def _safe_repository_path(value: str) -> str | None:
    sanitized = _agent_context_text(value, limit=_AGENT_CONTEXT_PATH_LIMIT)
    if "\\" in sanitized:
        return None
    path = PurePosixPath(sanitized)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    return sanitized


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return tuple(ordered)


def _bounded_unique(
    values: Iterable[str],
    field_name: str,
    truncation: dict[str, int],
) -> tuple[str, ...]:
    unique = _unique(values)
    if len(unique) > MAX_DIAGNOSTIC_SCOPE_VALUES:
        truncation[field_name] = len(unique) - MAX_DIAGNOSTIC_SCOPE_VALUES
    return unique[:MAX_DIAGNOSTIC_SCOPE_VALUES]


def _bounded_unique_integers(
    values: Iterable[int],
    field_name: str,
    truncation: dict[str, int],
) -> tuple[int, ...]:
    unique = tuple(sorted(set(values)))
    if len(unique) > MAX_DIAGNOSTIC_SCOPE_VALUES:
        truncation[field_name] = len(unique) - MAX_DIAGNOSTIC_SCOPE_VALUES
    return unique[:MAX_DIAGNOSTIC_SCOPE_VALUES]


def _merge_counts(target: dict[str, int], source: Mapping[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + value


def _checksum(path: Path) -> str:
    return f"sha256:{sha256_file(path)}"


def _object_digest(value: Mapping[str, object]) -> str:
    return f"sha256:{canonical_digest(value)}"


def _parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return parsed


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
