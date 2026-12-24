"""Atomic fixed-slot ring storage for pre-event evidence windows."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from recipe.common.observability.common.redaction import sanitize_text

EVIDENCE_RING_RECORD_SCHEMA_VERSION = "evidence-ring-record/v1"
_ALLOWED_STREAMS = frozenset({"events", "resources"})
_MAX_RECORD_FIELDS = 64
_MAX_FIELD_NAME_CHARS = 128
_MAX_TEXT_CHARS = 4096
_MAX_COLLECTION_ITEMS = 128


@dataclass(frozen=True, slots=True)
class RingWriteResult:
    stream: str
    sequence: int
    slot: int
    path: Path
    written_records: int
    dropped_records: int
    truncated_fields: int
    last_trusted_at: str


class AtomicEvidenceRing:
    """Persist each flush as one atomic slot file and cyclically replace old slots."""

    def __init__(self, directory: str | Path, *, slots: int, slot_bytes: int) -> None:
        if not isinstance(slots, int) or isinstance(slots, bool) or slots <= 0:
            raise ValueError("slots must be a positive integer")
        if not isinstance(slot_bytes, int) or isinstance(slot_bytes, bool) or slot_bytes <= 0:
            raise ValueError("slot_bytes must be a positive integer")
        self.directory = Path(directory)
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.directory.mkdir(parents=True, exist_ok=True)
        self._next_sequence = {
            stream: self._discover_next_sequence(stream) for stream in _ALLOWED_STREAMS
        }

    def write(
        self,
        stream: str,
        records: Sequence[Mapping[str, object]],
        *,
        captured_at: str | None = None,
    ) -> RingWriteResult:
        if stream not in _ALLOWED_STREAMS:
            raise ValueError(f"unsupported evidence stream: {stream!r}")
        timestamp = captured_at or _utc_now()
        _parse_timestamp(timestamp)
        sequence = self._next_sequence[stream]
        slot = sequence % self.slots
        path = self.directory / f"{stream}-{slot:03d}.jsonl"
        encoded: list[bytes] = []
        dropped = 0
        truncated = 0
        for raw in records:
            sanitized, record_truncated = _sanitize_mapping(raw)
            envelope = {
                "schema_version": EVIDENCE_RING_RECORD_SCHEMA_VERSION,
                "stream": stream,
                "sequence": sequence,
                "captured_at": timestamp,
                "record": sanitized,
            }
            line = (
                json.dumps(
                    envelope,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
                + b"\n"
            )
            if sum(len(item) for item in encoded) + len(line) > self.slot_bytes:
                dropped += 1
                continue
            encoded.append(line)
            truncated += record_truncated
        self._atomic_write(path, b"".join(encoded))
        self._next_sequence[stream] = sequence + 1
        return RingWriteResult(
            stream=stream,
            sequence=sequence,
            slot=slot,
            path=path,
            written_records=len(encoded),
            dropped_records=dropped,
            truncated_fields=truncated,
            last_trusted_at=timestamp,
        )

    def ordered_files(self, stream: str) -> tuple[Path, ...]:
        if stream not in _ALLOWED_STREAMS:
            raise ValueError(f"unsupported evidence stream: {stream!r}")
        entries: list[tuple[int, Path]] = []
        for path in self.directory.glob(f"{stream}-*.jsonl"):
            sequence = _read_first_sequence(path, stream)
            if sequence is not None:
                entries.append((sequence, path))
        return tuple(path for _, path in sorted(entries))

    def _discover_next_sequence(self, stream: str) -> int:
        sequences = [
            sequence
            for path in self.directory.glob(f"{stream}-*.jsonl")
            if (sequence := _read_first_sequence(path, stream)) is not None
        ]
        return max(sequences, default=-1) + 1

    def _atomic_write(self, path: Path, payload: bytes) -> None:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=self.directory, prefix=f".{path.name}.", suffix=".tmp"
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


def _sanitize_mapping(raw: Mapping[str, object]) -> tuple[dict[str, object], int]:
    if len(raw) > _MAX_RECORD_FIELDS:
        raise ValueError(f"evidence record exceeds {_MAX_RECORD_FIELDS} fields")
    sanitized: dict[str, object] = {}
    truncated = 0
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("evidence record keys must be non-empty strings")
        safe_key = sanitize_text(key, limit=_MAX_FIELD_NAME_CHARS)
        safe_value, count = _sanitize_value(value)
        sanitized[safe_key] = safe_value
        truncated += count + int(safe_key != key)
    return sanitized, truncated


def _sanitize_value(value: object) -> tuple[object, int]:
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0
    if isinstance(value, str):
        sanitized = sanitize_text(value, limit=_MAX_TEXT_CHARS, preserve_line_breaks=True)
        return sanitized, int(sanitized != value)
    if isinstance(value, Mapping):
        return _sanitize_mapping(cast(Mapping[str, object], value))
    if isinstance(value, (list, tuple)):
        items = list(value[:_MAX_COLLECTION_ITEMS])
        truncated = int(len(value) > _MAX_COLLECTION_ITEMS)
        result: list[object] = []
        for item in items:
            sanitized_item, count = _sanitize_value(item)
            result.append(sanitized_item)
            truncated += count
        return result, truncated
    text = sanitize_text(repr(value), limit=_MAX_TEXT_CHARS)
    return text, 1


def _read_first_sequence(path: Path, stream: str) -> int | None:
    try:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
        raw = json.loads(first_line)
    except (OSError, UnicodeError, json.JSONDecodeError, IndexError):
        return None
    if (
        not isinstance(raw, dict)
        or raw.get("schema_version") != EVIDENCE_RING_RECORD_SCHEMA_VERSION
        or raw.get("stream") != stream
        or not isinstance(raw.get("sequence"), int)
    ):
        return None
    return cast(int, raw["sequence"])


def _parse_timestamp(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("captured_at must be ISO-8601") from error
    if parsed.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
