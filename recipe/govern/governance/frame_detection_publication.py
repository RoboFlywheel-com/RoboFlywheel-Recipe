"""Bounded Dataset publication of recoverable quality-frame facts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import zlib
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import ArtifactIdentity, ArtifactRef, ArtifactState, StorageRole
from recipe.govern.governance.errors import GovernanceSchemaError
from recipe.govern.governance.frame_detections import (
    METRICS,
    block_key,
    decode_block,
    encode_block,
    index_key,
    read_frame_block,
    record_from_facts,
    validate_index,
)
from recipe.govern.governance.paths import join_dataset_uri

if TYPE_CHECKING:
    from recipe.common.core import EpisodeRef
    from recipe.common.storage import ResolvedOutputTarget
    from recipe.govern.governance import GovernanceFileIdentity, GovernancePublishResult
    from recipe.govern.governance.replay_records import PreparedTaskReplay
    from recipe.govern.stages.writers.governance import (
        GovernanceDatasetWriteResult,
        GovernanceTaskResult,
    )

RAW_BLOCK_LIMIT = 4 * 1024 * 1024


def task_detection_key(run_id: str, task_id: str) -> str:
    """Locate one immutable Task result without checkpoint metadata."""

    if not task_id:
        raise ValueError("frame detection Task ID must be non-empty")
    return index_key(run_id).removesuffix("_index.json") + (
        f"tasks/{hashlib.sha256(task_id.encode('utf-8')).hexdigest()}.bin"
    )


def write_task_detections(
    result: GovernanceTaskResult | PreparedTaskReplay,
    target: ResolvedOutputTarget,
    run_id: str,
) -> None:
    findings = getattr(result, "frame_detections", None)
    if findings is None:
        raise ValueError("frame detection Task lacks findings")
    facts = dict(findings)
    records = tuple(
        record_from_facts(row.episode_uid, row.source_ref.source_order, facts[row.episode_uid])
        for row in result.rows
    )
    payload = encode_block(records)
    identity = ArtifactIdentity(len(payload), hashlib.sha256(payload).hexdigest())
    with tempfile.NamedTemporaryFile(suffix=".frame-detection-task", delete=False) as file:
        path = Path(file.name)
        file.write(payload)
    try:
        location = target.store.parse_location(
            join_dataset_uri(target.root_uri, task_detection_key(run_id, result.task_id)),
            role=StorageRole.GOVERNANCE,
        )
        target.store.commit_file(path, location, identity, kind="frame_detections")
    finally:
        path.unlink(missing_ok=True)


def commit_task_detections(
    result: GovernanceTaskResult, target: ResolvedOutputTarget, run_id: str
) -> GovernanceTaskResult:
    """Commit independent Task findings before the Task's checkpoint commit."""

    if result.frame_detections is None:
        return result
    write_task_detections(result, target, run_id)
    return replace(result, frame_detections=None)


def load_published_index_ref(
    governance: GovernanceDatasetWriteResult, target: ResolvedOutputTarget
) -> ArtifactRef:
    """Recover the published index reference from the Dataset artifact itself."""

    location = target.store.parse_location(
        join_dataset_uri(target.root_uri, index_key(governance.run_id)),
        role=StorageRole.GOVERNANCE,
    )
    with target.store.open_reader(location) as stream:
        payload = stream.read()
    document = json.loads(payload)
    if not isinstance(document, dict):
        raise ValueError("frame detection index must be an object")
    validate_index(document)
    for name, expected in (
        ("run_id", governance.run_id),
        ("dataset_id", governance.dataset_id),
        ("expected_episode_count", governance.row_count),
        ("governance", _governance_binding(governance, target)),
    ):
        if document[name] != expected:
            raise ValueError(f"frame detection index {name} differs")
    _verify_index_blocks(document, target, governance.row_count)
    return ArtifactRef(
        location,
        "frame_detections",
        len(payload),
        ArtifactState.VERIFIED,
        hashlib.sha256(payload).hexdigest(),
    )


def _verify_index_blocks(
    document: Mapping[str, Any], target: ResolvedOutputTarget, expected_count: int
) -> None:
    seen_orders = bytearray(expected_count)
    ranges = document.get("source_order_ranges", [[0, expected_count]])
    starts = [start for start, _ in ranges]
    offsets = []
    offset = 0
    for start, end in ranges:
        offsets.append(offset)
        offset += end - start
    for descriptor in document["blocks"]:
        records = read_frame_block(descriptor, target.store, target.root_uri)
        for record in records:
            order = record["source_order"]
            interval = bisect_right(starts, order) - 1
            if interval < 0 or order >= ranges[interval][1]:
                raise ValueError("frame detection block source_order coverage differs")
            rank = offsets[interval] + order - ranges[interval][0]
            if seen_orders[rank]:
                raise ValueError("frame detection block source_order coverage differs")
            seen_orders[rank] = 1
    if sum(seen_orders) != expected_count:
        raise ValueError("frame detection block Dataset coverage differs")


def read_task_detections(
    result: GovernanceTaskResult | PreparedTaskReplay,
    target: ResolvedOutputTarget,
    run_id: str,
) -> tuple[dict[str, object], ...]:
    expected = {row.episode_uid: row.source_ref.source_order for row in result.rows}
    return _read_task_records(result.task_id, expected, target, run_id)


def _read_task_records(
    task_id: str,
    expected: Mapping[str, int],
    target: ResolvedOutputTarget,
    run_id: str,
) -> tuple[dict[str, object], ...]:
    location = target.store.parse_location(
        join_dataset_uri(target.root_uri, task_detection_key(run_id, task_id)),
        role=StorageRole.GOVERNANCE,
    )
    with target.store.open_reader(location) as stream:
        records = decode_block(stream.read())
    observed = {record["episode_uid"]: record["source_order"] for record in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError("frame detection Task artifact differs from committed Task coverage")
    return records


class FrameDetectionSpool:
    """One local SQLite index, with sorted iteration from an independent connection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=30000")
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS detections ("
            "dataset_uri TEXT NOT NULL, episode_uid TEXT NOT NULL, source_order INTEGER NOT NULL, "
            "facts TEXT NOT NULL, PRIMARY KEY(dataset_uri, episode_uid), "
            "UNIQUE(dataset_uri, source_order))"
        )

    def append(
        self,
        result: GovernanceTaskResult | PreparedTaskReplay,
        *,
        target: ResolvedOutputTarget | None = None,
        run_id: str | None = None,
    ) -> None:
        findings = getattr(result, "frame_detections", None)
        if target is not None and run_id is not None:
            if findings is not None:
                write_task_detections(result, target, run_id)
            records = read_task_detections(result, target, run_id)
        elif findings is not None:
            facts = dict(findings)
            records = tuple(
                record_from_facts(
                    row.episode_uid, row.source_ref.source_order, facts[row.episode_uid]
                )
                for row in result.rows
            )
        else:
            raise ValueError("planned frame detection Task lacks its artifact target")
        self._insert(result.dataset_uri, records)

    def append_task(
        self,
        task: EpisodeRefTask,
        *,
        dataset_uri: str,
        target: ResolvedOutputTarget,
        run_id: str,
    ) -> None:
        expected = {ref.episode_uid: ref.source_ref.source_order for ref in task.episode_refs}
        self._insert(dataset_uri, _read_task_records(task.task_id, expected, target, run_id))

    def restore_task_if_missing(
        self,
        task: EpisodeRefTask,
        *,
        dataset_uri: str,
        target: ResolvedOutputTarget,
        run_id: str,
    ) -> bool:
        """Rebuild a checkpointed Task from its immutable frame facts, once."""

        expected = {ref.episode_uid: ref.source_ref.source_order for ref in task.episode_refs}
        if not expected:
            return False
        observed: dict[str, int] = {}
        uids = tuple(expected)
        for offset in range(0, len(uids), 500):
            batch = uids[offset : offset + 500]
            placeholders = ",".join("?" for _ in batch)
            observed.update(
                self._connection.execute(
                    "SELECT episode_uid, source_order FROM detections "
                    f"WHERE dataset_uri = ? AND episode_uid IN ({placeholders})",
                    (dataset_uri, *batch),
                )
            )
        if observed == expected:
            return False
        if observed:
            raise ValueError(
                f"frame detection Task has partial or mismatched spool coverage: {task.task_id}"
            )
        self.append_task(task, dataset_uri=dataset_uri, target=target, run_id=run_id)
        return True

    def _insert(self, dataset_uri: str, records: tuple[dict[str, object], ...]) -> None:
        try:
            with self._connection:
                self._connection.executemany(
                    "INSERT INTO detections VALUES (?, ?, ?, ?)",
                    (
                        (
                            dataset_uri,
                            record["episode_uid"],
                            record["source_order"],
                            json.dumps(record, sort_keys=True, separators=(",", ":")),
                        )
                        for record in records
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise ValueError("duplicate frame detection Episode or source_order") from error

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> FrameDetectionSpool:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    @staticmethod
    def iter_records(
        path: Path,
        dataset_uri: str,
        expected_count: int,
        *,
        expected_episode_refs: Iterable[EpisodeRef] | None = None,
    ) -> Iterator[dict[str, object]]:
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            observed, first, last = connection.execute(
                "SELECT COUNT(*), MIN(source_order), MAX(source_order) FROM detections "
                "WHERE dataset_uri = ?",
                (dataset_uri,),
            ).fetchone()
            if observed != expected_count:
                raise ValueError("frame detection Dataset coverage differs from frozen Episodes")
            if expected_episode_refs is None:
                if expected_count and (first != 0 or last != expected_count - 1):
                    raise ValueError(
                        "frame detection Dataset coverage differs from frozen Episodes"
                    )
            else:
                expected = connection.execute(
                    "SELECT episode_uid, source_order FROM detections "
                    "WHERE dataset_uri = ? ORDER BY source_order",
                    (dataset_uri,),
                )
                count = 0
                for ref in expected_episode_refs:
                    if ref.source_ref.dataset_uri != dataset_uri or expected.fetchone() != (
                        ref.episode_uid,
                        ref.source_ref.source_order,
                    ):
                        raise ValueError(
                            "frame detection Dataset coverage differs from frozen Episodes"
                        )
                    count += 1
                if count != expected_count or expected.fetchone() is not None:
                    raise ValueError(
                        "frame detection Dataset coverage differs from frozen Episodes"
                    )
            for uid, order, payload in connection.execute(
                "SELECT episode_uid, source_order, facts FROM detections "
                "WHERE dataset_uri = ? ORDER BY episode_uid",
                (dataset_uri,),
            ):
                record = json.loads(payload)
                if record["episode_uid"] != uid or record["source_order"] != order:
                    raise ValueError("frame detection spool record identity differs")
                yield record
        finally:
            connection.close()


def _write_bytes(
    target: ResolvedOutputTarget, key: str, payload: bytes, scratch: Path
) -> ArtifactRef:
    identity = ArtifactIdentity(len(payload), hashlib.sha256(payload).hexdigest())
    with tempfile.NamedTemporaryFile(dir=scratch, suffix=".frame-detection", delete=False) as file:
        path = Path(file.name)
        file.write(payload)
    try:
        location = target.store.parse_location(
            join_dataset_uri(target.root_uri, key), role=StorageRole.GOVERNANCE
        )
        return target.store.replace_file(path, location, identity, kind="frame_detections")
    finally:
        path.unlink(missing_ok=True)


def _descriptor(
    key: str, data: bytes, raw_size: int, records: list[Mapping[str, object]]
) -> dict[str, object]:
    return {
        "key": key,
        "first_episode_uid": records[0]["episode_uid"],
        "last_episode_uid": records[-1]["episode_uid"],
        "episode_count": len(records),
        "size_bytes": len(data),
        "raw_size_bytes": raw_size,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _governance_binding(
    publication: GovernancePublishResult | GovernanceDatasetWriteResult,
    target: ResolvedOutputTarget,
) -> dict[str, object]:
    from recipe.govern.stages.writers.governance import GovernanceDatasetWriteResult

    if isinstance(publication, GovernanceDatasetWriteResult):
        ref = publication.artifact_ref
        storage_format = publication.storage_format
        output_form = publication.output_form
    else:
        ref = publication.file.artifact_ref
        storage_format = publication.file.metadata.storage_format
        output_form = publication.file.output_form
    prefix = target.root_uri.rstrip("/") + "/"
    if not ref.location.uri.startswith(prefix) or ref.sha256 is None:
        raise ValueError("Governance artifact is outside the frame detection Dataset root")
    return {
        "storage_format": storage_format.value,
        "output_form": output_form,
        "key": ref.location.uri[len(prefix) :],
        "size_bytes": ref.size_bytes,
        "sha256": ref.sha256,
    }


class FrameDetectionPublisher:
    def __init__(self, scratch_root: Path) -> None:
        self.scratch_root = scratch_root

    def publish(
        self,
        *,
        spool_path: Path,
        dataset_uri: str,
        expected_count: int,
        identity: GovernanceFileIdentity,
        governance: GovernancePublishResult | GovernanceDatasetWriteResult,
        target: ResolvedOutputTarget,
        expected_episode_refs: Iterable[EpisodeRef] | None = None,
    ) -> ArtifactRef:
        blocks: list[dict[str, object]] = []
        pending: list[Mapping[str, object]] = []
        pending_size = 0
        source_order_ranges: list[list[int]] = []

        def collect_orders(refs: Iterable[EpisodeRef]) -> Iterator[EpisodeRef]:
            for ref in refs:
                order = ref.source_ref.source_order
                if source_order_ranges and source_order_ranges[-1][1] == order:
                    source_order_ranges[-1][1] = order + 1
                else:
                    source_order_ranges.append([order, order + 1])
                yield ref

        def flush() -> None:
            nonlocal pending_size
            if not pending:
                return
            raw = encode_block(pending)
            key = block_key(identity.run_id, len(blocks))
            compressed = zlib.compress(raw, level=9)
            _write_bytes(target, key, compressed, self.scratch_root)
            blocks.append(_descriptor(key, compressed, len(raw), pending))
            pending.clear()
            pending_size = 0

        for record in FrameDetectionSpool.iter_records(
            spool_path,
            dataset_uri,
            expected_count,
            expected_episode_refs=(
                None if expected_episode_refs is None else collect_orders(expected_episode_refs)
            ),
        ):
            size = len(encode_block((record,)))
            if pending and pending_size + size > RAW_BLOCK_LIMIT:
                flush()
            pending.append(record)
            pending_size += size
        flush()
        document: dict[str, Any] = {
            "schema_version": "1",
            "dataset_id": identity.dataset_id,
            "run_id": identity.run_id,
            "source_dataset_fingerprint": identity.source_dataset_fingerprint,
            "governance_plan_fingerprint": identity.governance_plan_fingerprint,
            "expected_episode_count": expected_count,
            "bit_order": "lsb0",
            "metrics": list(METRICS),
            "governance": _governance_binding(governance, target),
            "blocks": blocks,
        }
        if expected_episode_refs is not None and source_order_ranges != (
            [[0, expected_count]] if expected_count else []
        ):
            document["source_order_ranges"] = source_order_ranges
        validate_index(document)
        payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return _write_bytes(target, index_key(identity.run_id), payload, self.scratch_root)

    def recover(
        self,
        *,
        identity: GovernanceFileIdentity,
        governance: GovernancePublishResult | GovernanceDatasetWriteResult,
        target: ResolvedOutputTarget,
        expected_count: int,
    ) -> ArtifactRef:
        location = target.store.parse_location(
            join_dataset_uri(target.root_uri, index_key(identity.run_id)),
            role=StorageRole.GOVERNANCE,
        )
        with target.store.open_reader(location) as stream:
            payload = stream.read()
        document = json.loads(payload)
        if not isinstance(document, dict):
            raise ValueError("frame detection index must be an object")
        try:
            validate_index(document)
        except GovernanceSchemaError as error:
            raise ValueError("invalid frame detection index identity") from error
        for name, expected in (
            ("run_id", identity.run_id),
            ("dataset_id", identity.dataset_id),
            ("source_dataset_fingerprint", identity.source_dataset_fingerprint),
            ("governance_plan_fingerprint", identity.governance_plan_fingerprint),
            ("expected_episode_count", expected_count),
            ("governance", _governance_binding(governance, target)),
        ):
            if document[name] != expected:
                raise ValueError(f"frame detection index {name} differs")
        _verify_index_blocks(document, target, expected_count)
        return ArtifactRef(
            location,
            "frame_detections",
            len(payload),
            ArtifactState.VERIFIED,
            hashlib.sha256(payload).hexdigest(),
        )
