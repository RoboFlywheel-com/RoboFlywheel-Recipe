"""Structured checkpoint persistence failures."""

from __future__ import annotations

from pathlib import Path


class CheckpointBatchLimitError(ValueError):
    """A checkpoint request cannot be served atomically within its bound."""

    def __init__(
        self,
        operation: str,
        limit_name: str,
        actual: int,
        limit: int,
        episode_uid: str | None = None,
    ) -> None:
        self.operation = operation
        self.limit_name = limit_name
        self.actual = actual
        self.limit = limit
        self.episode_uid = episode_uid
        episode_context = "" if episode_uid is None else f", episode_uid={episode_uid!r}"
        super().__init__(
            f"checkpoint {operation} exceeds {limit_name}: "
            f"actual={actual}, limit={limit}{episode_context}"
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            type(self),
            (
                self.operation,
                self.limit_name,
                self.actual,
                self.limit,
                self.episode_uid,
            ),
        )


class CheckpointMapFullError(RuntimeError):
    """LMDB capacity failure with enough context to resize and retry."""

    def __init__(
        self,
        *,
        run_id: str,
        path: Path,
        map_size: int,
        entries: int,
        batch_records: int,
        batch_bytes: int,
        suggested_minimum_map_size: int,
    ) -> None:
        self.run_id = run_id
        self.path = path
        self.map_size = map_size
        self.entries = entries
        self.batch_records = batch_records
        self.batch_bytes = batch_bytes
        self.suggested_minimum_map_size = suggested_minimum_map_size
        super().__init__(
            "LMDB checkpoint map is full: "
            f"run_id={run_id!r}, path={path}, map_size={map_size}, entries={entries}, "
            f"batch_records={batch_records}, batch_bytes={batch_bytes}; configure at least "
            f"{suggested_minimum_map_size} bytes and retry"
        )

    @classmethod
    def _rebuild(
        cls,
        run_id: str,
        path: Path,
        map_size: int,
        entries: int,
        batch_records: int,
        batch_bytes: int,
        suggested_minimum_map_size: int,
    ) -> CheckpointMapFullError:
        return cls(
            run_id=run_id,
            path=path,
            map_size=map_size,
            entries=entries,
            batch_records=batch_records,
            batch_bytes=batch_bytes,
            suggested_minimum_map_size=suggested_minimum_map_size,
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            type(self)._rebuild,
            (
                self.run_id,
                self.path,
                self.map_size,
                self.entries,
                self.batch_records,
                self.batch_bytes,
                self.suggested_minimum_map_size,
            ),
        )


class CheckpointCommitConflictError(RuntimeError):
    """One Episode UID was already committed with different durable content."""

    def __init__(
        self,
        *,
        episode_uid: str,
        existing_commit_digest: bytes,
        requested_commit_digest: bytes,
    ) -> None:
        self.episode_uid = episode_uid
        self.existing_commit_digest = existing_commit_digest
        self.requested_commit_digest = requested_commit_digest
        super().__init__(
            "checkpoint completion conflict: "
            f"episode_uid={episode_uid!r}, "
            f"existing_commit_digest={existing_commit_digest.hex()}, "
            f"requested_commit_digest={requested_commit_digest.hex()}; "
            "the existing commit was not overwritten"
        )


class CheckpointRestorePayloadConflictError(RuntimeError):
    """The same durable commit was paired with different recovery metadata."""

    def __init__(self, *, episode_uid: str, commit_digest: bytes) -> None:
        self.episode_uid = episode_uid
        self.commit_digest = commit_digest
        super().__init__(
            "checkpoint restore payload conflict: "
            f"episode_uid={episode_uid!r}, commit_digest={commit_digest.hex()}; "
            "the existing payload was not overwritten"
        )
