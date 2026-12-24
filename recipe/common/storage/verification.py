"""Invocation-local evidence for exact, content-versioned artifacts."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from types import TracebackType

from recipe.common.core.contracts import digest
from recipe.common.storage.base import ArtifactStore
from recipe.common.storage.capabilities import StoreCapability
from recipe.common.storage.models import ArtifactRef, VerificationLevel, VerificationResult

ContentVerifier = Callable[[ArtifactStore, ArtifactRef], VerificationResult]


class ContentVerificationScope:
    """Reuse successful byte checks only while the provider confirms the exact version.

    Evidence is disposable Driver scratch, not a checkpoint or a persistent trust cache.
    The bounded SQLite page cache avoids retaining millions of shard references in RAM.
    """

    def __init__(self) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="content-verification-")
        self._connection = sqlite3.connect(
            Path(self._directory.name) / "verified.sqlite", check_same_thread=False
        )
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA cache_size=-8192")
        self._connection.execute("CREATE TABLE verified (key TEXT PRIMARY KEY) WITHOUT ROWID")
        self._condition = threading.Condition()
        self._active: set[str] = set()
        self._stores: dict[int, ArtifactStore] = {}
        self._closing = False
        self._worker_evidence_invalidated = False

    def __enter__(self) -> ContentVerificationScope:
        with self._condition:
            self._require_open()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._condition:
            if self._closing:
                return
            self._closing = True
            self._condition.notify_all()
            while self._active:
                self._condition.wait()
            try:
                self._connection.close()
            finally:
                self._stores.clear()
                self._directory.cleanup()

    def _require_open(self) -> None:
        if self._closing:
            raise RuntimeError("content verification scope is closed")

    def verify(
        self,
        store: ArtifactStore,
        ref: ArtifactRef,
        *,
        content_verifier: ContentVerifier | None = None,
    ) -> VerificationResult:
        return self._verify(store, ref, worker_verified=False, content_verifier=content_verifier)

    def _accept_worker_verified(
        self, store: ArtifactStore, ref: ArtifactRef
    ) -> VerificationResult | None:
        """Adopt a fresh Worker byte check when current versions can prove its validity."""
        with self._condition:
            self._require_open()
        if not self._supports_reuse(store, ref):
            # Keep the existing Driver CONTENT path; do not add another fallback read.
            return None
        return self._verify(store, ref, worker_verified=True)

    def _invalidate_worker_evidence(self) -> None:
        # A failed durable commit must not leave reusable cross-module evidence behind.
        with self._condition:
            self._worker_evidence_invalidated = True

    @staticmethod
    def _supports_reuse(store: ArtifactStore, ref: ArtifactRef) -> bool:
        return (
            StoreCapability.CONTENT_VERSION in store.output_capabilities
            and ref.version is not None
            and ref.identity is not None
        )

    def _verify(
        self,
        store: ArtifactStore,
        ref: ArtifactRef,
        *,
        worker_verified: bool,
        content_verifier: ContentVerifier | None = None,
    ) -> VerificationResult:
        reusable = self._supports_reuse(store, ref)
        key = digest({"store": id(store), "ref": ref.to_dict()})
        with self._condition:
            self._require_open()
            while key in self._active:
                self._condition.wait()
                self._require_open()
            self._stores[id(store)] = store
            reusable = reusable and not self._worker_evidence_invalidated
            cached = (
                reusable
                and self._connection.execute(
                    "SELECT 1 FROM verified WHERE key=?", (key,)
                ).fetchone()
                is not None
            )
            self._active.add(key)
        valid = False
        try:
            level = (
                VerificationLevel.IDENTITY
                if cached or (worker_verified and reusable)
                else VerificationLevel.CONTENT
            )
            if level is VerificationLevel.CONTENT and reusable and content_verifier is not None:
                result = content_verifier(store, ref)
                if not isinstance(result, VerificationResult) or result.level is not level:
                    raise ValueError("content verifier did not return a full-content result")
            else:
                result = store.verify(ref, level=level)
            if result.valid and reusable and not cached and not worker_verified:
                # A read-before-HEAD proof could miss replacement during the content read.
                result = store.verify(ref, level=VerificationLevel.IDENTITY)
            valid = result.valid
            return result
        finally:
            with self._condition:
                try:
                    if reusable:
                        if valid:
                            self._connection.execute(
                                "INSERT OR IGNORE INTO verified VALUES (?)", (key,)
                            )
                        else:
                            self._connection.execute("DELETE FROM verified WHERE key=?", (key,))
                finally:
                    self._active.remove(key)
                    self._condition.notify_all()
