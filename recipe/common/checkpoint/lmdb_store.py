"""Local LMDB record storage for schema-v2 Episode completion contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from types import TracebackType

try:
    import lmdb
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "LMDB checkpoint support requires the 'checkpoint' extra: "
        "pip install 'roboflywheel-recipe[checkpoint]'"
    ) from error

from recipe.common.checkpoint._paths import checkpoint_database_path, checkpoint_run_directory
from recipe.common.checkpoint.errors import (
    CheckpointBatchLimitError,
    CheckpointCommitConflictError,
    CheckpointMapFullError,
    CheckpointRestorePayloadConflictError,
)
from recipe.common.checkpoint.limits import (
    DEFAULT_COMMIT_MAX_BYTES,
    DEFAULT_COMMIT_MAX_RECORDS,
    DEFAULT_LMDB_MAP_SIZE,
    DEFAULT_LOOKUP_MAX_RECORDS,
    DEFAULT_LOOKUP_MAX_RESPONSE_BYTES,
    lmdb_key_bytes,
)
from recipe.common.checkpoint.records import (
    CompletionCommit,
    CompletionIdentity,
    CompletionLookup,
    CompletionRecord,
    decode_completion_record,
    decode_restore_payload,
    encode_completion_record,
    encode_owned_restore_payload,
    encode_restore_payload,
)

_COMPLETION_DB = b"completion_records"
_RESTORE_DB = b"completion_restore_payloads"


@dataclass(frozen=True, slots=True)
class CompletionScanPage:
    """One keyset page used only by diagnostics and audit tools."""

    records: tuple[CompletionRecord, ...]
    next_after_key: str | None
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class _PendingWrite:
    key: bytes
    record_value: bytes
    restore_value: bytes | None
    record: CompletionRecord

    @property
    def byte_count(self) -> int:
        return (
            len(self.key)
            + len(self.record_value)
            + (0 if self.restore_value is None else len(self.restore_value))
        )


class LmdbCompletionStore:
    """Own the authoritative completion DB and bounded transient recovery DB."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        run_id: str,
        map_size: int = DEFAULT_LMDB_MAP_SIZE,
    ) -> None:
        _require_positive_integer(map_size, "map_size")
        self.run_id = run_id
        self.directory = checkpoint_run_directory(checkpoint_path, run_id=run_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = checkpoint_database_path(checkpoint_path, run_id=run_id)
        self._environment: lmdb.Environment | None = lmdb.open(
            str(self.path),
            subdir=False,
            lock=True,
            max_dbs=2,
            map_size=map_size,
            metasync=False,
            sync=True,
            readahead=False,
        )
        self._database = self._environment.open_db(_COMPLETION_DB)
        self._restore_database = self._environment.open_db(_RESTORE_DB)

    @property
    def map_size(self) -> int:
        return int(self._require_open().info()["map_size"])

    def put_records(
        self,
        records: Iterable[CompletionRecord],
        *,
        max_records: int = DEFAULT_COMMIT_MAX_RECORDS,
        max_bytes: int = DEFAULT_COMMIT_MAX_BYTES,
    ) -> None:
        """Commit authoritative v2 records without creating restore payloads."""

        writes = (
            _PendingWrite(
                key=_record_key(record.episode_uid),
                record_value=encode_completion_record(record),
                restore_value=None,
                record=record,
            )
            for record in records
        )
        self._put_writes(writes, max_records=max_records, max_bytes=max_bytes)

    def put_commits(
        self,
        commits: Iterable[CompletionCommit],
        *,
        identity: CompletionIdentity,
        max_records: int = DEFAULT_COMMIT_MAX_RECORDS,
        max_bytes: int = DEFAULT_COMMIT_MAX_BYTES,
        before_commit: Callable[[], None] | None = None,
    ) -> None:
        """Commit bounded transactions, checking before_commit immediately before each write.

        A callback failure leaves that transaction unwritten; earlier transactions
        remain durable and recoverable under the existing per-Episode contract.
        """

        if not isinstance(identity, CompletionIdentity):
            raise TypeError("identity must be CompletionIdentity")

        self._put_commits(
            commits,
            identity=identity,
            max_records=max_records,
            max_bytes=max_bytes,
            owned_payload=False,
            before_commit=before_commit,
        )

    def put_owned_commits(
        self,
        commits: Iterable[CompletionCommit],
        *,
        identity: CompletionIdentity,
        max_records: int = DEFAULT_COMMIT_MAX_RECORDS,
        max_bytes: int = DEFAULT_COMMIT_MAX_BYTES,
    ) -> None:
        """Take actor-owned commits; callers must not mutate them until this returns.

        Revalidate the JSON normal form at the Store boundary without copying it.
        """

        if not isinstance(identity, CompletionIdentity):
            raise TypeError("identity must be CompletionIdentity")
        self._put_commits(
            commits,
            identity=identity,
            max_records=max_records,
            max_bytes=max_bytes,
            owned_payload=True,
        )

    def _put_commits(
        self,
        commits: Iterable[CompletionCommit],
        *,
        identity: CompletionIdentity,
        max_records: int,
        max_bytes: int,
        owned_payload: bool,
        before_commit: Callable[[], None] | None = None,
    ) -> None:

        def writes() -> Iterable[_PendingWrite]:
            for commit in commits:
                if not isinstance(commit, CompletionCommit):
                    raise TypeError("commits must contain CompletionCommit values")
                record = commit.bind(identity)
                yield _PendingWrite(
                    key=_record_key(record.episode_uid),
                    record_value=encode_completion_record(record),
                    restore_value=(
                        encode_owned_restore_payload(record, commit.restore_payload)
                        if owned_payload
                        else encode_restore_payload(record, commit.restore_payload)
                    ),
                    record=record,
                )

        self._put_writes(
            writes(), max_records=max_records, max_bytes=max_bytes, before_commit=before_commit
        )

    def lookup_many(
        self,
        episode_uids: Iterable[str],
        *,
        expected_identity: CompletionIdentity | None = None,
        max_records: int = DEFAULT_LOOKUP_MAX_RECORDS,
        max_response_bytes: int = DEFAULT_LOOKUP_MAX_RESPONSE_BYTES,
    ) -> tuple[CompletionLookup | None, ...]:
        """Point-read one bounded atomic batch in input order without truncation."""

        _require_positive_integer(max_response_bytes, "max_response_bytes")
        keys = _bounded_record_keys(
            episode_uids,
            operation="lookup",
            max_records=max_records,
        )

        environment = self._require_open()
        results: list[CompletionLookup | None] = []
        response_bytes = 0
        with environment.begin() as transaction:
            for episode_uid, key in keys:
                record_value = transaction.get(key, db=self._database)
                if record_value is None:
                    response_bytes += 4
                    result = None
                else:
                    record_bytes = bytes(record_value)
                    record = _deserialize_record(key, record_bytes, episode_uid)
                    if expected_identity is not None and record.identity != expected_identity:
                        raise ValueError(
                            "completion identity does not match the current run: "
                            f"episode_uid={episode_uid!r}"
                        )
                    restore_value = transaction.get(key, db=self._restore_database)
                    payload_bytes = b"" if restore_value is None else bytes(restore_value)
                    response_bytes += len(record_bytes) + len(payload_bytes)
                    restore_payload = (
                        None
                        if restore_value is None
                        else decode_restore_payload(record, payload_bytes)
                    )
                    result = CompletionLookup(record, restore_payload)
                if response_bytes > max_response_bytes:
                    raise CheckpointBatchLimitError(
                        operation="lookup",
                        limit_name="max_response_bytes",
                        actual=response_bytes,
                        limit=max_response_bytes,
                        episode_uid=episode_uid,
                    )
                results.append(result)
        return tuple(results)

    def scan_completion_page(
        self,
        *,
        after_key: str | None = None,
        max_records: int = DEFAULT_LOOKUP_MAX_RECORDS,
        max_bytes: int = DEFAULT_LOOKUP_MAX_RESPONSE_BYTES,
    ) -> CompletionScanPage:
        """Read one authoritative keyset page without retaining an LMDB cursor."""

        _require_positive_integer(max_records, "max_records")
        _require_positive_integer(max_bytes, "max_bytes")
        if after_key is not None and not after_key:
            raise ValueError("after_key must be a non-empty string or null")
        environment = self._require_open()
        records: list[CompletionRecord] = []
        payload_bytes = 0
        next_after_key: str | None = None
        with environment.begin() as transaction, transaction.cursor(db=self._database) as cursor:
            positioned = cursor.first()
            if after_key is not None:
                encoded_after = _record_key(after_key)
                positioned = cursor.set_range(encoded_after)
                if positioned and cursor.key() == encoded_after:
                    positioned = cursor.next()
            while positioned:
                key = bytes(cursor.key())
                value = bytes(cursor.value())
                record_bytes = len(key) + len(value)
                if record_bytes > max_bytes and not records:
                    raise CheckpointBatchLimitError(
                        operation="scan",
                        limit_name="max_bytes",
                        actual=record_bytes,
                        limit=max_bytes,
                    )
                if records and payload_bytes + record_bytes > max_bytes:
                    next_after_key = records[-1].episode_uid
                    break
                record = _deserialize_record(key, value)
                records.append(record)
                payload_bytes += record_bytes
                if len(records) >= max_records:
                    if cursor.next():
                        next_after_key = record.episode_uid
                    break
                positioned = cursor.next()
        return CompletionScanPage(tuple(records), next_after_key, payload_bytes)

    def load_records(self) -> tuple[CompletionRecord, ...]:
        """Load all authoritative rows for tests and explicitly small-data tools."""

        environment = self._require_open()
        with environment.begin() as transaction, transaction.cursor(db=self._database) as cursor:
            return tuple(_deserialize_record(bytes(key), bytes(value)) for key, value in cursor)

    def delete_restore_payloads(self, episode_uids: Iterable[str]) -> None:
        """Drop transient recovery data after the corresponding result receipt is durable."""

        self._delete_from_databases(episode_uids, delete_completion=False)

    def delete_records(self, episode_uids: Iterable[str]) -> None:
        """Invalidate completions and any associated transient payloads."""

        self._delete_from_databases(episode_uids, delete_completion=True)

    def restore_payload_count(self) -> int:
        environment = self._require_open()
        with environment.begin() as transaction:
            return int(transaction.stat(self._restore_database)["entries"])

    def close(self) -> None:
        if self._environment is not None:
            self._environment.close()
            self._environment = None

    def __enter__(self) -> LmdbCompletionStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _put_writes(
        self,
        writes: Iterable[_PendingWrite],
        *,
        max_records: int,
        max_bytes: int,
        before_commit: Callable[[], None] | None = None,
    ) -> None:
        _require_positive_integer(max_records, "max_records")
        _require_positive_integer(max_bytes, "max_bytes")
        batch: list[_PendingWrite] = []
        batch_bytes = 0
        for write in writes:
            if write.byte_count > max_bytes:
                raise CheckpointBatchLimitError(
                    operation="commit",
                    limit_name="max_bytes",
                    actual=write.byte_count,
                    limit=max_bytes,
                    episode_uid=write.record.episode_uid,
                )
            if batch and (len(batch) >= max_records or batch_bytes + write.byte_count > max_bytes):
                if before_commit is not None:
                    before_commit()
                self._commit_batch(batch, batch_bytes=batch_bytes)
                batch = []
                batch_bytes = 0
            batch.append(write)
            batch_bytes += write.byte_count
        if batch:
            if before_commit is not None:
                before_commit()
            self._commit_batch(batch, batch_bytes=batch_bytes)

    def _commit_batch(self, batch: list[_PendingWrite], *, batch_bytes: int) -> None:
        environment = self._require_open()
        try:
            with environment.begin(write=True) as transaction:
                for write in batch:
                    existing = transaction.get(write.key, db=self._database)
                    existing_restore = transaction.get(write.key, db=self._restore_database)
                    if existing is None:
                        if existing_restore is not None:
                            raise ValueError(
                                "orphan checkpoint restore payload: "
                                f"episode_uid={write.record.episode_uid!r}"
                            )
                        transaction.put(
                            write.key,
                            write.record_value,
                            db=self._database,
                            overwrite=False,
                        )
                        if write.restore_value is not None:
                            transaction.put(
                                write.key,
                                write.restore_value,
                                db=self._restore_database,
                                overwrite=False,
                            )
                        continue
                    existing_bytes = bytes(existing)
                    if existing_bytes != write.record_value:
                        persisted = _deserialize_record(write.key, existing_bytes)
                        raise CheckpointCommitConflictError(
                            episode_uid=write.record.episode_uid,
                            existing_commit_digest=persisted.commit_digest,
                            requested_commit_digest=write.record.commit_digest,
                        )
                    if write.restore_value is None or existing_restore is None:
                        # A deleted payload means a durable result receipt already covers it.
                        # Idempotent worker retries must not recreate an orphan payload.
                        continue
                    if bytes(existing_restore) != write.restore_value:
                        raise CheckpointRestorePayloadConflictError(
                            episode_uid=write.record.episode_uid,
                            commit_digest=write.record.commit_digest,
                        )
        except lmdb.MapFullError as error:
            self._raise_map_full(error, batch_records=len(batch), batch_bytes=batch_bytes)

    def _delete_from_databases(
        self,
        episode_uids: Iterable[str],
        *,
        delete_completion: bool,
    ) -> None:
        environment = self._require_open()
        iterator = iter(episode_uids)
        while batch := tuple(islice(iterator, DEFAULT_LOOKUP_MAX_RECORDS)):
            keys = tuple(_record_key(episode_uid) for episode_uid in batch)
            try:
                with environment.begin(write=True) as transaction:
                    for key in keys:
                        transaction.delete(key, db=self._restore_database)
                        if delete_completion:
                            transaction.delete(key, db=self._database)
            except lmdb.MapFullError as error:
                self._raise_map_full(
                    error,
                    batch_records=len(keys),
                    batch_bytes=sum(map(len, keys)),
                )

    def _raise_map_full(
        self,
        error: Exception,
        *,
        batch_records: int,
        batch_bytes: int,
    ) -> None:
        environment = self._require_open()
        info = environment.info()
        with environment.begin() as transaction:
            completion_stats = transaction.stat(self._database)
            restore_stats = transaction.stat(self._restore_database)
        map_size = int(info["map_size"])
        current_bytes = (int(info["last_pgno"]) + 1) * int(completion_stats["psize"])
        suggested = max(map_size * 2, current_bytes + batch_bytes * 2)
        raise CheckpointMapFullError(
            run_id=self.run_id,
            path=self.path,
            map_size=map_size,
            entries=int(completion_stats["entries"]) + int(restore_stats["entries"]),
            batch_records=batch_records,
            batch_bytes=batch_bytes,
            suggested_minimum_map_size=suggested,
        ) from error

    def _require_open(self) -> lmdb.Environment:
        if self._environment is None:
            raise RuntimeError("LMDB completion store is closed")
        return self._environment


def _record_key(episode_uid: str) -> bytes:
    return lmdb_key_bytes(episode_uid)


def _bounded_record_keys(
    episode_uids: Iterable[str],
    *,
    operation: str,
    max_records: int,
) -> tuple[tuple[str, bytes], ...]:
    _require_positive_integer(max_records, "max_records")
    keys: list[tuple[str, bytes]] = []
    for episode_uid in episode_uids:
        if len(keys) >= max_records:
            raise CheckpointBatchLimitError(
                operation=operation,
                limit_name="max_records",
                actual=len(keys) + 1,
                limit=max_records,
            )
        key = _record_key(episode_uid)
        keys.append((episode_uid, key))
    return tuple(keys)


def _deserialize_record(
    key: bytes,
    value: bytes,
    expected_episode_uid: str | None = None,
) -> CompletionRecord:
    try:
        episode_uid = key.decode("utf-8")
        record = decode_completion_record(episode_uid, value)
    except (UnicodeDecodeError, ValueError, TypeError) as error:
        raise ValueError(f"invalid completion record for LMDB key {key!r}: {error}") from error
    if _record_key(record.episode_uid) != key:
        raise ValueError("completion LMDB key does not match decoded identity")
    if expected_episode_uid is not None and record.episode_uid != expected_episode_uid:
        raise ValueError(
            "completion identity does not match requested Episode: "
            f"record_episode_uid={record.episode_uid!r}, "
            f"requested_episode_uid={expected_episode_uid!r}"
        )
    return record


def _require_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
