"""Attempt-local Task provenance and Dataset completion tracking."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from contextlib import closing
from pathlib import Path
from typing import Any, cast

from recipe.common.core.errors import ContractError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.executor.ray_data.dynamic_stream import (
    WAIT,
    BackendTaskContext,
    BackendTaskEnvelope,
    DeferredTaskPayload,
    DynamicDatasetSealed,
    DynamicTaskSource,
    DynamicWait,
    GenerationSealed,
)


class DatasetBoundary:
    """An asynchronous Dataset tail yields control before pulling the next plan."""


DATASET_BOUNDARY = DatasetBoundary()


class DatasetTaskAdmission:
    """Track admitted work without duplicating a validated complete-Task plan.

    ``terminal_task_identity`` selects complete-Task results whose input plan has
    already checked global UID uniqueness. Only a count and UID digest are stored
    per Task. Partial/fan-out results still require the per-UID ownership index.
    Both indexes are attempt-local and must be placed in Driver local scratch.
    """

    def __init__(
        self,
        *,
        datasets: Iterable[tuple[str, Iterable[object]]],
        index_path: Path,
        serialize_task: Callable[[object], bytes],
        terminal_consumer: Callable[[object], None],
        dataset_completion_consumer: Callable[[str], None] | None = None,
        terminal_uids: Callable[[object], tuple[str, ...]] | None = None,
        task_identity: Callable[[object], str] | None = None,
        task_uids: Callable[[object], tuple[str, ...]] | None = None,
        task_coverage: Callable[[object], tuple[int, str]] | None = None,
        terminal_task_identity: Callable[[object], str] | None = None,
        terminal_task_coverage: Callable[[object], tuple[int, str]] | None = None,
        dataset_completion_submitter: Callable[[str], Future[None]] | None = None,
        dataset_admitted: Callable[[str], bool] | None = None,
        task_admitted: Callable[[int, str], None] | None = None,
        task_payload_admitted: Callable[[str, int, str, int], bool] | None = None,
    ) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(index_path)
        # Each attempt rebuilds this scratch index; durable facts live in checkpoint.
        # Keep the disk rollback journal and transaction boundaries, without fsync.
        self._db.execute("PRAGMA synchronous=OFF")
        self._db.executescript(
            "PRAGMA cache_size=-2048; PRAGMA temp_store=FILE; "
            "CREATE TABLE dataset(id TEXT PRIMARY KEY, "
            "exhausted INTEGER NOT NULL DEFAULT 0, completed INTEGER NOT NULL DEFAULT 0); "
            "CREATE TABLE task(id TEXT PRIMARY KEY, "
            "dataset_id TEXT NOT NULL, pending INTEGER NOT NULL, "
            "durable INTEGER NOT NULL DEFAULT 0, uid_digest TEXT, source_payload BLOB); "
            "CREATE INDEX task_dataset ON task(dataset_id);"
        )
        if terminal_task_identity is None:
            self._db.executescript(
                "CREATE TABLE uid(id TEXT PRIMARY KEY, "
                "task_id TEXT NOT NULL, received INTEGER NOT NULL DEFAULT 0); "
                "CREATE INDEX uid_task ON uid(task_id);"
            )
        self._datasets = iter(datasets)
        self._current: tuple[str, Iterator[object]] | None = None
        self._last_id: str | None = None
        self._serialize = serialize_task
        self._consume = terminal_consumer
        self._complete = dataset_completion_consumer
        self._submit_completion = dataset_completion_submitter
        self._completions: dict[str, Future[None]] = {}
        self._dataset_admitted = dataset_admitted
        self._dataset_reserved = False
        self._task_admitted = task_admitted
        self._task_payload_admitted = task_payload_admitted
        self._pending_payload: int | None = None
        self._terminal_uids = terminal_uids
        self._task_identity = task_identity
        self._task_uids = task_uids
        self._task_coverage = task_coverage
        self._terminal_task_coverage = terminal_task_coverage
        self._terminal_task_identity = terminal_task_identity
        self._exhausted = False
        self.registered_dataset_count = 0
        self.completed_dataset_count = 0

    def pull(self) -> bytes | DatasetBoundary | DynamicWait | None:
        if self._pending_payload is not None:
            row = self._db.execute(
                "SELECT id,pending,dataset_id,length(source_payload) FROM task WHERE rowid=?",
                (self._pending_payload,),
            ).fetchone()
            assert row is not None
            task_id, rows, dataset_id, payload_size = row
            assert self._task_payload_admitted is not None
            if not self._task_payload_admitted(task_id, rows, dataset_id, payload_size):
                return DATASET_BOUNDARY
            payload = cast(
                bytes,
                self._db.execute(
                    "SELECT source_payload FROM task WHERE id=?", (task_id,)
                ).fetchone()[0],
            )
            with self._db:
                self._db.execute("UPDATE task SET source_payload=NULL WHERE id=?", (task_id,))
            self._pending_payload = None
            return payload
        while not self._exhausted:
            if self._current is None:
                entry = next(self._datasets, None)
                if entry is None:
                    self._exhausted = True
                    return None
                dataset_id, tasks = entry
                if not dataset_id or (self._last_id is not None and dataset_id <= self._last_id):
                    raise ContractError("Dataset stream is not strictly ordered")
                self._last_id = dataset_id
                with self._db:
                    self._db.execute("INSERT INTO dataset(id) VALUES (?)", (dataset_id,))
                self.registered_dataset_count += 1
                self._current = dataset_id, iter(tasks)
            dataset_id, tasks = self._current
            if not self._dataset_reserved:
                if self._dataset_admitted is not None and not self._dataset_admitted(dataset_id):
                    return DATASET_BOUNDARY
                self._dataset_reserved = True
            task = next(tasks, None)
            if task is DATASET_BOUNDARY:
                return DATASET_BOUNDARY
            if task is None:
                with self._db:
                    self._db.execute("UPDATE dataset SET exhausted=1 WHERE id=?", (dataset_id,))
                self._current = None
                self._dataset_reserved = False
                self._maybe_complete(dataset_id)
                if self._submit_completion is not None:
                    return DATASET_BOUNDARY
                continue
            return self._admit_task(dataset_id, task)
        return None

    def _admit_task(self, dataset_id: str, task: object) -> bytes | DatasetBoundary:
        uids: tuple[str, ...] = ()
        digest: str | None
        if self._task_coverage is not None:
            if self._task_identity is None or self._terminal_task_coverage is None:
                raise ContractError("Complete work requires input and terminal coverage")
            task_id = self._task_identity(task)
            count, digest = self._task_coverage(task)
        else:
            if self._task_identity is None or self._task_uids is None:
                if not isinstance(task, EpisodeRefTask):
                    raise ContractError("Task stream requires EpisodeRefTask provenance")
                task_id = task.task_id
                uids = tuple(ref.episode_uid for ref in task.episode_refs)
            else:
                task_id, uids = self._task_identity(task), self._task_uids(task)
            if (
                not uids
                or any(not isinstance(uid, str) or not uid for uid in uids)
                or len(uids) != len(set(uids))
            ):
                raise ContractError("Task stream contains invalid provenance")
            count = len(uids)
            digest = _uid_digest(uids) if self._terminal_task_identity is not None else None
        if not isinstance(task_id, str) or not task_id or count <= 0:
            raise ContractError("Task stream contains invalid work identity")
        payload = self._serialize(task)
        try:
            with self._db:
                rowid = self._db.execute(
                    "INSERT INTO task(id,dataset_id,pending,uid_digest) VALUES (?,?,?,?)",
                    (
                        task_id,
                        dataset_id,
                        count,
                        digest,
                    ),
                ).lastrowid
                if self._terminal_task_identity is None:
                    self._db.executemany(
                        "INSERT INTO uid(id,task_id) VALUES (?,?)",
                        ((uid, task_id) for uid in uids),
                    )
        except sqlite3.IntegrityError as error:
            raise ContractError("Task stream contains overlapping Task/UID identity") from error
        if self._task_payload_admitted is not None:
            if not self._task_payload_admitted(task_id, count, dataset_id, len(payload)):
                # An unexpectedly larger lookahead must not occupy RAM
                # while prior work needs the remaining completion credit.
                with self._db:
                    self._db.execute(
                        "UPDATE task SET source_payload=? WHERE id=?", (payload, task_id)
                    )
                assert rowid is not None
                self._pending_payload = rowid
                return DATASET_BOUNDARY
        elif self._task_admitted is not None:
            self._task_admitted(count, dataset_id)
        return payload

    def terminal(self, item: object) -> None:
        self._terminal(item, None)

    def try_terminal(self, item: object, receiver: Callable[[object], bool]) -> bool:
        """Validate provenance before transferring ownership to an async receiver."""
        return self._terminal(item, receiver)

    def _terminal(self, item: object, receiver: Callable[[object], bool] | None) -> bool:
        if self._terminal_task_coverage is not None:
            return self._complete_task(
                item, (), receiver, coverage=self._terminal_task_coverage(item)
            )
        uids = getattr(item, "episode_uids", None)
        if uids is None and self._terminal_uids is not None:
            uids = self._terminal_uids(item)
        if (
            not isinstance(uids, tuple)
            or not uids
            or any(not isinstance(uid, str) or not uid for uid in uids)
            or len(uids) != len(set(uids))
        ):
            raise ContractError("terminal result requires unique Episode UID provenance")
        if self._terminal_task_identity is not None:
            return self._complete_task(item, uids, receiver)
        rows = [
            self._db.execute("SELECT task_id,received FROM uid WHERE id=?", (uid,)).fetchone()
            for uid in uids
        ]
        if any(row is None or row[1] for row in rows) or len({row[0] for row in rows if row}) != 1:
            raise ContractError("terminal result has unknown, duplicate or mixed Task provenance")
        task_id = rows[0][0]
        if receiver is None:
            self._consume(item)
        elif not receiver(item):
            return False
        with self._db:
            self._db.executemany("UPDATE uid SET received=1 WHERE id=?", ((uid,) for uid in uids))
            self._db.execute("UPDATE task SET pending=pending-? WHERE id=?", (len(uids), task_id))
        dataset_id = self._db.execute(
            "SELECT dataset_id FROM task WHERE id=?", (task_id,)
        ).fetchone()[0]
        self._maybe_complete(dataset_id)
        return True

    def _complete_task(
        self,
        item: object,
        uids: tuple[str, ...],
        receiver: Callable[[object], bool] | None,
        *,
        coverage: tuple[int, str] | None = None,
    ) -> bool:
        assert self._terminal_task_identity is not None
        task_id = self._terminal_task_identity(item)
        if not isinstance(task_id, str) or not task_id:
            raise ContractError("terminal result requires a Task identity")
        row = self._db.execute(
            "SELECT dataset_id,pending,uid_digest FROM task WHERE id=?", (task_id,)
        ).fetchone()
        if row is None or row[1] == 0:
            raise ContractError("terminal result has unknown or duplicate Task provenance")
        dataset_id, expected, digest = row
        count, actual_digest = coverage if coverage is not None else compute_task_coverage(uids)
        if count != expected or actual_digest != digest:
            raise ContractError("terminal result differs from complete Task Episode coverage")
        if receiver is None:
            self._consume(item)
        elif not receiver(item):
            return False
        with self._db:
            self._db.execute("UPDATE task SET pending=0 WHERE id=?", (task_id,))
        self._maybe_complete(dataset_id)
        return True

    def _maybe_complete(self, dataset_id: str) -> None:
        row = self._db.execute(
            "SELECT exhausted,completed FROM dataset WHERE id=?", (dataset_id,)
        ).fetchone()
        if (
            dataset_id in self._completions
            or row != (1, 0)
            or self._db.execute(
                "SELECT 1 FROM task WHERE dataset_id=? AND pending>0 LIMIT 1", (dataset_id,)
            ).fetchone()
        ):
            return
        if self._submit_completion is not None:
            self._completions[dataset_id] = self._submit_completion(dataset_id)
            return
        # The existing consumer flushes the tail batch, waits for durable commit,
        # verifies coverage, then publishes. No DB transaction spans that work.
        if self._complete is not None:
            self._complete(dataset_id)
        with self._db:
            self._db.execute("UPDATE task SET durable=1 WHERE dataset_id=?", (dataset_id,))
            self._db.execute("UPDATE dataset SET completed=1 WHERE id=?", (dataset_id,))
        self.completed_dataset_count += 1

    def poll_completions(self) -> bool:
        for dataset_id, future in tuple(self._completions.items()):
            if future.done():
                future.result()
                with self._db:
                    self._db.execute("UPDATE task SET durable=1 WHERE dataset_id=?", (dataset_id,))
                    self._db.execute("UPDATE dataset SET completed=1 WHERE id=?", (dataset_id,))
                self.completed_dataset_count += 1
                del self._completions[dataset_id]
        return bool(self._completions)

    def verify_complete(self) -> None:
        if not self._exhausted or self.completed_dataset_count != self.registered_dataset_count:
            raise ContractError("Task stream ended before durable Dataset completion")

    def close(self) -> None:
        self._db.close()


class DynamicDatasetTaskAdmission(DatasetTaskAdmission):
    """Use the existing complete-Task facts with explicit dynamic Dataset input seals."""

    def __init__(
        self,
        *,
        source: DynamicTaskSource,
        validate_context: Callable[[BackendTaskContext], None],
        task_identity: Callable[[object], str],
        task_uids: Callable[[object], tuple[str, ...]],
        terminal_task_identity: Callable[[object], str],
        terminal_task_coverage: Callable[[object], tuple[int, str]],
        **kwargs: object,
    ) -> None:
        self._source = source
        self._validate_context = validate_context
        self._raw_task_identity = task_identity
        self._raw_terminal_identity = terminal_task_identity
        self._pending_event: BackendTaskEnvelope | DynamicDatasetSealed | None = None
        self._pending_context: BackendTaskContext | None = None
        self._issued_task: tuple[str, BackendTaskContext, int, int] | None = None
        self._index_path = cast(Path, kwargs["index_path"]).absolute()
        super().__init__(
            datasets=(),
            task_identity=lambda value: task_identity(self._envelope(value).item),
            task_uids=lambda value: task_uids(self._envelope(value).item),
            terminal_task_identity=lambda value: terminal_task_identity(self._envelope(value).item),
            terminal_task_coverage=lambda value: terminal_task_coverage(self._envelope(value).item),
            **cast(Any, kwargs),
        )
        self._db.executescript(
            "ALTER TABLE dataset ADD COLUMN binding_digest TEXT; "
            "ALTER TABLE task ADD COLUMN binding_digest TEXT; "
            "ALTER TABLE task ADD COLUMN generation TEXT; "
            "ALTER TABLE task ADD COLUMN lease_id TEXT;"
        )

    @staticmethod
    def _envelope(item: object) -> BackendTaskEnvelope:
        if not isinstance(item, BackendTaskEnvelope):
            raise ContractError("dynamic stream requires a backend Task envelope")
        item.__post_init__()
        item.context.__post_init__()
        return item

    def _register_dataset(self, dataset_id: str, binding_digest: str) -> bool:
        row = self._db.execute(
            "SELECT binding_digest FROM dataset WHERE id=?", (dataset_id,)
        ).fetchone()
        if row is not None:
            if row[0] != binding_digest:
                raise ContractError("dynamic Dataset binding conflicts")
            return True
        if self._dataset_admitted is not None and not self._dataset_admitted(dataset_id):
            return False
        with self._db:
            self._db.execute(
                "INSERT INTO dataset(id,binding_digest) VALUES (?,?)", (dataset_id, binding_digest)
            )
        self.registered_dataset_count += 1
        return True

    def _seal_dataset(self, event: DynamicDatasetSealed) -> None:
        event.__post_init__()
        row = self._db.execute(
            "SELECT binding_digest FROM dataset WHERE id=?", (event.dataset_id,)
        ).fetchone()
        if row is None:
            # Completion control owns its own bounded credit; it never needs a
            # data admission reservation merely to record an empty/restored source.
            with self._db:
                self._db.execute(
                    "INSERT INTO dataset(id,binding_digest) VALUES (?,?)",
                    (event.dataset_id, event.binding_digest),
                )
            self.registered_dataset_count += 1
        elif row[0] != event.binding_digest:
            raise ContractError("dynamic Dataset binding conflicts")
        with self._db:
            self._db.execute("UPDATE dataset SET exhausted=1 WHERE id=?", (event.dataset_id,))
        self._maybe_complete(event.dataset_id)

    def _maybe_complete(self, dataset_id: str) -> None:
        if (
            isinstance(self._pending_event, BackendTaskEnvelope)
            and self._pending_event.context.dataset_id == dataset_id
        ):
            return
        super()._maybe_complete(dataset_id)

    def poll_control(self) -> DatasetBoundary | DynamicWait | None:
        if self._exhausted:
            return None
        poll = getattr(self._source, "poll_control", None)
        event = WAIT if poll is None else poll()
        if isinstance(event, DynamicDatasetSealed):
            self._seal_dataset(event)
            return DATASET_BOUNDARY
        if isinstance(event, GenerationSealed):
            self._exhausted = True
            return None
        if not isinstance(event, DynamicWait):
            raise ContractError("dynamic control poll must not load a Task payload")
        return WAIT

    def mark_submitted(self) -> None:
        self._issued_task = None

    def defer_unsubmitted(
        self,
        prefetched: bytes | None,
        *,
        deserialize: Callable[[bytes], object],
        cleanup: Callable[[], None],
    ) -> DeferredTaskPayload | None:
        context: BackendTaskContext
        if prefetched is not None:
            if self._issued_task is None:
                raise ContractError("prefetched Task lacks its admission identity")
            task_id, context, rows, size = self._issued_task
            with self._db:
                self._db.execute(
                    "UPDATE task SET source_payload=? WHERE id=?", (prefetched, task_id)
                )
        elif self._pending_payload is not None:
            assert self._pending_context is not None
            context = self._pending_context
            task_id, rows, size = self._db.execute(
                "SELECT id,pending,length(source_payload) FROM task WHERE rowid=?",
                (self._pending_payload,),
            ).fetchone()
        elif isinstance(self._pending_event, BackendTaskEnvelope):
            envelope = self._pending_event
            context = envelope.context
            task_id = self._raw_task_identity(envelope.item)
            assert self._task_uids is not None
            uids = self._task_uids(envelope)
            rows = len(uids)
            payload = self._serialize(envelope)
            size = len(payload)
            with self._db:
                registered = self._db.execute(
                    "INSERT OR IGNORE INTO dataset(id,binding_digest) VALUES (?,?)",
                    (context.dataset_id, context.binding_digest),
                )
                if registered.rowcount:
                    self.registered_dataset_count += 1
                self._db.execute(
                    "INSERT INTO task(id,dataset_id,pending,uid_digest,source_payload) "
                    "VALUES (?,?,?,?,?)",
                    (task_id, context.dataset_id, rows, _uid_digest(uids), payload),
                )
        else:
            return None
        with self._db:
            # This is only an attempt-local handoff, never a durable Task fact.
            # Its Dataset input continues in the next graph before finalization.
            self._db.execute("UPDATE task SET pending=0 WHERE id=?", (task_id,))
            self._db.execute("UPDATE dataset SET exhausted=0 WHERE id=?", (context.dataset_id,))
        path = self._index_path

        def load() -> BackendTaskEnvelope:
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as database:
                row = database.execute(
                    "SELECT source_payload FROM task WHERE id=?", (task_id,)
                ).fetchone()
            if row is None or not isinstance(row[0], bytes) or len(row[0]) != size:
                raise ContractError("deferred Task scratch payload is missing or truncated")
            return DynamicDatasetTaskAdmission._envelope(deserialize(row[0]))

        self._issued_task = None
        self._pending_context = None
        self._pending_payload = None
        self._pending_event = None
        return DeferredTaskPayload(task_id, context, rows, size, load, cleanup)

    def pull(self) -> bytes | DatasetBoundary | DynamicWait | None:
        if self._pending_payload is not None:
            # The inherited retry reads only the one lookahead payload, not new input.
            assert self._pending_context is not None
            self._validate_context(self._pending_context)
            task_id, rows, size = self._db.execute(
                "SELECT id,pending,length(source_payload) FROM task WHERE rowid=?",
                (self._pending_payload,),
            ).fetchone()
            payload = super().pull()
            if isinstance(payload, bytes):
                self._issued_task = task_id, self._pending_context, rows, size
                self._pending_context = None
            return WAIT if payload is DATASET_BOUNDARY else payload
        if self._exhausted:
            return None
        was_pending = self._pending_event is not None
        event = self._pending_event if was_pending else self._source.poll()
        self._pending_event = None
        if isinstance(event, DynamicWait):
            return WAIT
        if isinstance(event, GenerationSealed):
            self._exhausted = True
            return None
        if isinstance(event, DynamicDatasetSealed):
            self._seal_dataset(event)
            return DATASET_BOUNDARY
        envelope = self._envelope(event)
        context = envelope.context
        self._validate_context(context)
        if not self._register_dataset(context.dataset_id, context.binding_digest):
            self._pending_event = envelope
            return WAIT
        if (
            self._db.execute(
                "SELECT exhausted FROM dataset WHERE id=?", (context.dataset_id,)
            ).fetchone()[0]
            and not was_pending
        ):
            raise ContractError("dynamic Task arrived after its Dataset input was sealed")
        payload = self._admit_task(context.dataset_id, envelope)
        if payload is DATASET_BOUNDARY:
            self._pending_context = context
        else:
            assert isinstance(payload, bytes)
            assert self._task_uids is not None
            self._issued_task = (
                self._raw_task_identity(envelope.item),
                context,
                len(self._task_uids(envelope)),
                len(payload),
            )
        with self._db:
            self._db.execute(
                "UPDATE task SET binding_digest=?,generation=?,lease_id=? WHERE id=?",
                (
                    context.binding_digest,
                    context.generation,
                    context.lease_id,
                    self._raw_task_identity(envelope.item),
                ),
            )
        return WAIT if payload is DATASET_BOUNDARY else payload

    def _terminal(self, item: object, receiver: Callable[[object], bool] | None) -> bool:
        envelope = self._envelope(item)
        context = envelope.context
        self._validate_context(context)
        row = self._db.execute(
            "SELECT dataset_id,binding_digest,generation,lease_id FROM task WHERE id=?",
            (self._raw_terminal_identity(envelope.item),),
        ).fetchone()
        if row != (
            context.dataset_id,
            context.binding_digest,
            context.generation,
            context.lease_id,
        ):
            raise ContractError("dynamic terminal Task binding, generation or lease differs")
        return super()._terminal(envelope, receiver)

    def verify_complete(self) -> None:
        if (
            not self._exhausted
            or self._completions
            or self._db.execute("SELECT 1 FROM task WHERE pending>0 LIMIT 1").fetchone()
            or self._db.execute(
                "SELECT 1 FROM dataset WHERE exhausted=1 AND completed=0 LIMIT 1"
            ).fetchone()
        ):
            raise ContractError("dynamic generation ended before admitted work was complete")


def _uid_digest(uids: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for uid in sorted(uids):
        encoded = uid.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def compute_task_coverage(uids: tuple[str, ...]) -> tuple[int, str]:
    """Complete-Task set proof; source order is verified by the durable owner."""
    if (
        not uids
        or len(uids) != len(set(uids))
        or any(not isinstance(uid, str) or not uid for uid in uids)
    ):
        raise ContractError("terminal result requires unique Episode UID provenance")
    return len(uids), _uid_digest(uids)
