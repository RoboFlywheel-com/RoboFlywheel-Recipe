"""Receipt-driven result shards independent of frozen Task order."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.utils.filesystem import fsync_directory

SPOOL_SCHEMA_VERSION = "2"
DEFAULT_RESULT_SHARD_MAX_BYTES = 128 * 1024 * 1024
DEFAULT_RESULT_RECORD_MAX_BYTES = 128 * 1024 * 1024
DEFAULT_RESULT_BUFFER_MAX_BYTES = 128 * 1024 * 1024
_HEADER = "header.v2.json"
_RECEIPTS = "receipts.v2.jsonl"
_COMPLETION = "completion.v2.json"
_SQLITE_PARAMETER_LIMIT = 900


class ResultRecordTooLargeError(DataInvariantError):
    """A logical result needs a smaller physical spool record."""

    def __init__(
        self, *, dataset_id: str, episode_uids: tuple[str, ...], size_bytes: int, max_bytes: int
    ) -> None:
        self.dataset_id = dataset_id
        self.episode_uids = episode_uids
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(
            "result exceeds the single-record byte budget: "
            f"dataset_id={dataset_id}, episode_uids={episode_uids}, "
            f"size_bytes={size_bytes}, max_bytes={max_bytes}"
        )


@dataclass(frozen=True, slots=True)
class ResultReceipt:
    index: int
    dataset_id: str
    path: str
    record_count: int
    episode_count: int
    byte_count: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "dataset_id": self.dataset_id,
            "path": self.path,
            "record_count": self.record_count,
            "episode_count": self.episode_count,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> ResultReceipt:
        result = cls(
            _integer(raw, "index", minimum=0),
            _string(raw, "dataset_id"),
            _string(raw, "path"),
            _integer(raw, "record_count", minimum=1),
            _integer(raw, "episode_count", minimum=1),
            _integer(raw, "byte_count", minimum=1),
            _digest(raw, "sha256"),
        )
        if "/" in result.dataset_id or ".." in result.dataset_id or "\\" in result.dataset_id:
            raise DataInvariantError("result receipt Dataset identity is not a safe component")
        if result.path != f"shards/{result.index:08d}-{result.dataset_id}.jsonl":
            raise DataInvariantError("result receipt shard path is not canonical")
        return result


@dataclass(slots=True)
class _BufferedDataset:
    records: list[bytes]
    episode_uids: list[str]
    episode_count: int
    byte_count: int
    first_at: float


class ResultSpoolV2:
    """Make a result active only after its immutable shard has a durable receipt.

    The SQLite UID index is rebuilt from receipts at open and is not a completion
    authority. Callers must independently validate every UID against LMDB.
    """

    @classmethod
    def open_read_only(
        cls, root: str | Path, *, run_id: str, source_fingerprint: str
    ) -> ResultSpoolV2:
        return cls(
            root,
            run_id=run_id,
            source_fingerprint=source_fingerprint,
            max_wait_seconds=None,
            read_only=True,
        )

    def __init__(
        self,
        root: str | Path,
        *,
        run_id: str,
        source_fingerprint: str,
        max_shard_bytes: int | None = None,
        max_record_bytes: int | None = None,
        max_buffered_bytes: int | None = None,
        max_wait_seconds: float | None = 5,
        read_only: bool = False,
        defer_validation: bool = False,
    ) -> None:
        if not run_id or not source_fingerprint:
            raise ValueError("run_id and source_fingerprint must be non-empty")
        if not read_only:
            for name, value in (
                ("max_shard_bytes", max_shard_bytes),
                ("max_record_bytes", max_record_bytes),
                ("max_buffered_bytes", max_buffered_bytes),
            ):
                if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                    raise ValueError(f"{name} must be positive")
            assert max_record_bytes is not None
            assert max_shard_bytes is not None
            assert max_buffered_bytes is not None
            if max_record_bytes > max_shard_bytes or max_shard_bytes > max_buffered_bytes:
                raise ValueError("result spool byte budgets must be ordered")
            if not isinstance(max_wait_seconds, (int, float)) or max_wait_seconds <= 0:
                raise ValueError("max_wait_seconds must be positive")
        self.root = Path(root).expanduser().resolve(strict=False)
        self.max_shard_bytes = max_shard_bytes or 0
        self.max_record_bytes = max_record_bytes or 0
        self.max_buffered_bytes = max_buffered_bytes or 0
        self.max_wait_seconds = float(max_wait_seconds or 0)
        self._buffers: dict[str, _BufferedDataset] = {}
        self._buffered_bytes = 0
        self._buffered_uids: dict[str, tuple[str, str]] = {}
        self._receipts: list[ResultReceipt] = []
        self._receipt_payload_bytes = 0
        self._validated_shards: dict[int, tuple[int, int, int, int]] = {}
        self._closed = False
        self._read_only = read_only
        self._defer_validation = defer_validation
        self._indexed_receipt_count = 0
        self._index_directory: tempfile.TemporaryDirectory[str] | None = None
        if not read_only:
            if not self.root.exists():
                archives = sorted(
                    self.root.parent.glob(f"{self.root.name}.incomplete-*"),
                    key=lambda path: path.stat().st_mtime_ns,
                )
                if archives:
                    os.replace(archives[-1], self.root)
                    fsync_directory(self.root.parent)
            self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "manifest.json").exists():
            raise DataInvariantError("old page result spool cannot be resumed as v2")
        header_path = self.root / _HEADER
        header = {
            "schema_version": SPOOL_SCHEMA_VERSION,
            "run_id": run_id,
            "source_fingerprint": source_fingerprint,
        }
        if header_path.exists():
            if _mapping(header_path.read_bytes()) != header:
                raise DataInvariantError("result spool v2 immutable run identity differs")
        else:
            if read_only:
                raise DataInvariantError("result spool v2 header is missing")
            if (self.root / _RECEIPTS).exists() or (self.root / _COMPLETION).exists():
                raise DataInvariantError("result spool v2 receipt exists without header")
            _write_atomic(header_path, _line(header))
            with (self.root / _RECEIPTS).open("xb") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            fsync_directory(self.root)
        if read_only:
            self._index_directory = tempfile.TemporaryDirectory(prefix="result-spool-index-")
            index_path = Path(self._index_directory.name) / "uid-index.sqlite3"
        else:
            index_path = self.root / "uid-index.v2.sqlite3"
            index_path.unlink(missing_ok=True)
        self._index = sqlite3.connect(index_path, check_same_thread=False)
        self._index.execute(
            "CREATE TABLE uid (uid TEXT PRIMARY KEY, credential TEXT NOT NULL, "
            "result_digest TEXT NOT NULL, receipt_index INTEGER NOT NULL)"
        )
        self._index.execute("CREATE INDEX uid_receipt ON uid(receipt_index)")
        self._load_receipts()
        completion_path = self.root / _COMPLETION
        self._committed = completion_path.exists()
        if self._committed:
            completion = _mapping(completion_path.read_bytes())
            if completion != self._completion_payload():
                raise DataInvariantError("result spool v2 completion marker differs")

    @property
    def receipts(self) -> tuple[ResultReceipt, ...]:
        return tuple(self._receipts)

    @property
    def receipt_count(self) -> int:
        return len(self._receipts)

    @property
    def receipt_payload_bytes(self) -> int:
        return self._receipt_payload_bytes

    @property
    def receipt_log_bytes(self) -> int:
        return (self.root / _RECEIPTS).stat().st_size

    def iter_receipts_from(self, index: int) -> Iterator[ResultReceipt]:
        for position in range(index, len(self._receipts)):
            yield self._receipts[position]

    @property
    def is_committed(self) -> bool:
        return self._committed

    @property
    def buffered_bytes(self) -> int:
        return self._buffered_bytes

    def has_buffered(self, dataset_id: str) -> bool:
        return dataset_id in self._buffers

    def append(
        self,
        *,
        dataset_id: str,
        record: Mapping[str, object],
        credentials: Mapping[str, str],
    ) -> bool:
        """Buffer one whole result; return False for an exact prior submission.

        False alone does not certify durability: the matching record may still
        be buffered. Only a receipt and ``lookup`` can authorize payload GC.
        """

        if self._read_only:
            raise DataInvariantError("cannot append to a read-only result spool")
        if self._committed or self._closed:
            raise DataInvariantError("cannot append to a committed or closed result spool")
        if not dataset_id or "/" in dataset_id or ".." in dataset_id:
            raise ValueError("dataset_id must be a safe non-empty component")
        if not credentials or any(not uid or not digest for uid, digest in credentials.items()):
            raise ValueError("result credentials must cover non-empty Episode identities")
        result_digest = _hash(_line(record))
        envelope = _line(
            {
                "dataset_id": dataset_id,
                "record": dict(record),
                "credentials": dict(sorted(credentials.items())),
                "result_digest": result_digest,
            }
        )
        size_bytes = len(envelope)
        if size_bytes > self.max_record_bytes:
            raise ResultRecordTooLargeError(
                dataset_id=dataset_id,
                episode_uids=tuple(credentials),
                size_bytes=size_bytes,
                max_bytes=self.max_record_bytes,
            )
        statuses: list[bool] = []
        durable = self.lookup_many(tuple(credentials))
        for (uid, credential), durable_entry in zip(credentials.items(), durable, strict=True):
            existing = self._buffered_uids.get(uid) if durable_entry is None else durable_entry[:2]
            if existing is None:
                statuses.append(False)
            elif existing == (credential, result_digest):
                statuses.append(True)
            else:
                raise DataInvariantError(f"result spool v2 has conflicting Episode UID: {uid}")
        if any(statuses):
            if not all(statuses):
                raise DataInvariantError("result spool v2 replay mixes durable and new UIDs")
            return False
        self.flush_due()
        current = self._buffers.get(dataset_id)
        if current is not None and current.byte_count + size_bytes > self.max_shard_bytes:
            self.flush(dataset_id)
        while self._buffered_bytes + size_bytes > self.max_buffered_bytes:
            oldest = min(self._buffers, key=lambda key: self._buffers[key].first_at)
            self.flush(oldest)
        current = self._buffers.setdefault(
            dataset_id,
            _BufferedDataset([], [], 0, 0, time.monotonic()),
        )
        current.records.append(envelope)
        current.episode_uids.extend(credentials)
        current.episode_count += len(credentials)
        current.byte_count += size_bytes
        self._buffered_bytes += size_bytes
        self._buffered_uids.update(
            (uid, (credential, result_digest)) for uid, credential in credentials.items()
        )
        if current.byte_count >= self.max_shard_bytes:
            self.flush(dataset_id)
        return True

    def flush_due(self) -> tuple[ResultReceipt, ...]:
        if self._read_only:
            raise DataInvariantError("cannot flush a read-only result spool")
        now = time.monotonic()
        return tuple(
            self.flush(dataset_id)
            for dataset_id, buffer in tuple(self._buffers.items())
            if now - buffer.first_at >= self.max_wait_seconds
        )

    def flush(self, dataset_id: str) -> ResultReceipt:
        if self._read_only:
            raise DataInvariantError("cannot flush a read-only result spool")
        if self._committed or self._closed:
            raise DataInvariantError("cannot flush a closed result spool")
        buffer = self._buffers.get(dataset_id)
        if buffer is None or not buffer.records:
            raise ValueError(f"result spool Dataset has no buffered records: {dataset_id}")
        index = len(self._receipts)
        relative = f"shards/{index:08d}-{dataset_id}.jsonl"
        payload = b"".join(buffer.records)
        receipt = ResultReceipt(
            index,
            dataset_id,
            relative,
            len(buffer.records),
            buffer.episode_count,
            len(payload),
            _hash(payload),
        )
        _write_atomic(self.root / relative, payload)
        verified_payload = self._validate_shard(receipt)
        with (self.root / _RECEIPTS).open("ab") as stream:
            stream.write(_line(receipt.to_dict()))
            stream.flush()
            os.fsync(stream.fileno())
        self._receipts.append(receipt)
        self._receipt_payload_bytes += receipt.byte_count
        self._index_receipt(receipt, verified_payload)
        self._indexed_receipt_count += 1
        self._buffered_bytes -= buffer.byte_count
        for uid in buffer.episode_uids:
            self._buffered_uids.pop(uid, None)
        del self._buffers[dataset_id]
        return receipt

    def flush_all(self) -> tuple[ResultReceipt, ...]:
        if self._read_only:
            raise DataInvariantError("cannot flush a read-only result spool")
        return tuple(self.flush(dataset_id) for dataset_id in tuple(self._buffers))

    def iter_records(self) -> Iterator[tuple[str, Mapping[str, object], dict[str, str]]]:
        for receipt in self._receipts:
            yield from self.iter_receipt_records(receipt)

    def iter_receipt_records(
        self, receipt: ResultReceipt
    ) -> Iterator[tuple[str, Mapping[str, object], dict[str, str]]]:
        if receipt.index >= len(self._receipts) or self._receipts[receipt.index] != receipt:
            raise DataInvariantError("result receipt is not active in this spool")
        if receipt.index >= self._indexed_receipt_count:
            payload = self._index_through(receipt.index)
        else:
            payload = self._validate_shard(receipt)
        for line in payload.splitlines(keepends=True):
            envelope = _mapping(line)
            dataset_id = _string(envelope, "dataset_id")
            record = envelope.get("record")
            if dataset_id != receipt.dataset_id or not isinstance(record, dict):
                raise DataInvariantError("result spool v2 record identity differs")
            yield dataset_id, record, _credentials(envelope)

    def lookup(self, uid: str) -> tuple[str, str, int] | None:
        self.validate()
        row = self._index.execute(
            "SELECT credential, result_digest, receipt_index FROM uid WHERE uid=?", (uid,)
        ).fetchone()
        return None if row is None else (str(row[0]), str(row[1]), int(row[2]))

    def lookup_many(self, uids: tuple[str, ...]) -> tuple[tuple[str, str, int] | None, ...]:
        """Batch-read the derived UID index while preserving input order."""

        if any(not isinstance(uid, str) or not uid for uid in uids):
            raise ValueError("result spool lookup UIDs must be non-empty strings")
        self.validate()
        found: dict[str, tuple[str, str, int]] = {}
        for start in range(0, len(uids), _SQLITE_PARAMETER_LIMIT):
            chunk = tuple(dict.fromkeys(uids[start : start + _SQLITE_PARAMETER_LIMIT]))
            if not chunk:
                continue
            placeholders = ",".join("?" for _ in chunk)
            for uid, credential, result_digest, receipt_index in self._index.execute(
                "SELECT uid, credential, result_digest, receipt_index FROM uid "
                f"WHERE uid IN ({placeholders})",
                chunk,
            ):
                found[str(uid)] = (str(credential), str(result_digest), int(receipt_index))
        return tuple(found.get(uid) for uid in uids)

    def receipt_credentials(self, receipt: ResultReceipt) -> dict[str, str]:
        """Return credentials from the verified derived index without reopening a shard."""

        if receipt.index >= len(self._receipts) or self._receipts[receipt.index] != receipt:
            raise DataInvariantError("result receipt is not active in this spool")
        if receipt.index >= self._indexed_receipt_count:
            self._index_through(receipt.index)
        credentials = {
            str(uid): str(credential)
            for uid, credential in self._index.execute(
                "SELECT uid, credential FROM uid WHERE receipt_index=? ORDER BY uid",
                (receipt.index,),
            )
        }
        if len(credentials) != receipt.episode_count:
            raise DataInvariantError("result receipt credential index count differs")
        return credentials

    def commit(self) -> None:
        if self._read_only:
            raise DataInvariantError("cannot commit a read-only result spool")
        if self._committed:
            return
        self.flush_all()
        self.validate()
        for receipt in self._receipts:
            if self._shard_stat(receipt) != self._validated_shards.get(receipt.index):
                self._validate_shard(receipt)
        _write_atomic(self.root / _COMPLETION, _line(self._completion_payload()))
        self._committed = True

    def close(self) -> None:
        if not self._closed:
            self._index.close()
            if self._index_directory is not None:
                self._index_directory.cleanup()
            self._closed = True

    def __enter__(self) -> ResultSpoolV2:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _load_receipts(self) -> None:
        path = self.root / _RECEIPTS
        valid_length = 0
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                receipt = ResultReceipt.from_dict(_mapping(line))
                if receipt.index != len(self._receipts):
                    raise DataInvariantError("result spool v2 receipt indexes differ")
                self._receipts.append(receipt)
                self._receipt_payload_bytes += receipt.byte_count
                if not self._defer_validation:
                    self._index_through(receipt.index)
                valid_length += len(line)
        if valid_length != path.stat().st_size:
            if self._read_only:
                raise DataInvariantError("result spool v2 receipt log has an incomplete tail")
            with path.open("r+b") as stream:
                stream.truncate(valid_length)
                stream.flush()
                os.fsync(stream.fileno())

    def _validate_shard(self, receipt: ResultReceipt) -> bytes:
        path = self.root / receipt.path
        try:
            payload = path.read_bytes()
        except FileNotFoundError as error:
            raise DataInvariantError(f"result spool v2 shard is missing: {receipt.path}") from error
        identity = self._shard_stat(receipt)
        if len(payload) != receipt.byte_count or (
            identity != self._validated_shards.get(receipt.index)
            and _hash(payload) != receipt.sha256
        ):
            raise DataInvariantError(f"result spool v2 shard checksum differs: {receipt.path}")
        self._validated_shards[receipt.index] = identity
        return payload

    def validate(self) -> None:
        if self._indexed_receipt_count < len(self._receipts):
            self._index_through(len(self._receipts) - 1)

    def _index_through(self, receipt_index: int) -> bytes:
        payload = b""
        while self._indexed_receipt_count <= receipt_index:
            receipt = self._receipts[self._indexed_receipt_count]
            payload = self._validate_shard(receipt)
            self._index_receipt(receipt, payload)
            self._indexed_receipt_count += 1
        return payload

    def _shard_stat(self, receipt: ResultReceipt) -> tuple[int, int, int, int]:
        try:
            stat = (self.root / receipt.path).stat()
        except FileNotFoundError as error:
            raise DataInvariantError(f"result spool v2 shard is missing: {receipt.path}") from error
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns

    def _index_receipt(self, receipt: ResultReceipt, payload: bytes) -> None:
        count = 0
        episodes = 0
        entries: list[tuple[str, str, str, int]] = []
        with self._index:
            for line in payload.splitlines(keepends=True):
                envelope = _mapping(line)
                if _string(envelope, "dataset_id") != receipt.dataset_id:
                    raise DataInvariantError("result spool v2 shard Dataset identity differs")
                record = envelope.get("record")
                if not isinstance(record, dict):
                    raise DataInvariantError("result spool v2 record must be an object")
                result_digest = _digest(envelope, "result_digest")
                if _hash(_line(record)) != result_digest or _line(envelope) != line:
                    raise DataInvariantError(
                        "result spool v2 record digest or canonical form differs"
                    )
                credentials = _credentials(envelope)
                entries.extend(
                    (uid, credential, result_digest, receipt.index)
                    for uid, credential in credentials.items()
                )
                count += 1
                episodes += len(credentials)
            try:
                self._index.executemany("INSERT INTO uid VALUES (?, ?, ?, ?)", entries)
            except sqlite3.IntegrityError as error:
                raise DataInvariantError(
                    "result spool v2 contains duplicate Episode UID"
                ) from error
        if (count, episodes) != (receipt.record_count, receipt.episode_count):
            raise DataInvariantError("result spool v2 receipt counts differ from shard")

    def _completion_payload(self) -> dict[str, object]:
        digest = hashlib.sha256()
        with (self.root / _RECEIPTS).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "schema_version": SPOOL_SCHEMA_VERSION,
            "receipt_count": len(self._receipts),
            "receipt_digest": digest.hexdigest(),
        }


def _line(value: object) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    ).encode("utf-8")


def _hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _mapping(payload: bytes) -> Mapping[str, object]:
    try:
        result: Any = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"invalid result spool v2 JSON: {error}") from error
    if not isinstance(result, dict):
        raise DataInvariantError("result spool v2 record must be an object")
    return result


def _string(raw: Mapping[str, object], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise DataInvariantError(f"result spool v2 {key} must be a non-empty string")
    return value


def _digest(raw: Mapping[str, object], key: str) -> str:
    value = _string(raw, key)
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise DataInvariantError(f"result spool v2 {key} must be SHA-256")
    return value


def _integer(raw: Mapping[str, object], key: str, *, minimum: int) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise DataInvariantError(f"result spool v2 {key} must be >= {minimum}")
    return value


def _credentials(raw: Mapping[str, object]) -> dict[str, str]:
    value = raw.get("credentials")
    if not isinstance(value, dict) or not value:
        raise DataInvariantError("result spool v2 credentials must be a non-empty object")
    result: dict[str, str] = {}
    for uid, credential in value.items():
        if not isinstance(uid, str) or not uid or not isinstance(credential, str) or not credential:
            raise DataInvariantError("result spool v2 credential entry is invalid")
        result[uid] = credential
    return result


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
