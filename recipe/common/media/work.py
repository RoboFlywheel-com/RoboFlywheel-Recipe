"""Invocation-owned media copies with asynchronous, dependency-injected cleanup."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.work import WorkContext
from recipe.common.media.store import FileLease, LocalMediaFileStore
from recipe.common.storage.cache.deletion import validate_mirror_root
from recipe.common.storage.cache.task_deletion import ClosedWorkDeletionTask
from recipe.common.utils.local_filesystem import LOCAL_FILESYSTEMS, mounted_filesystem

_LOGGER = logging.getLogger(__name__)


@dataclass
class _MediaWork:
    binding: WorkMediaBinding
    context: WorkContext
    root: Path | None = None
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    _lock: Any = field(default_factory=threading.RLock, repr=False)
    _closed: bool = False

    @property
    def base(self) -> Path:
        return self.binding.scratch / self.context.run_id / "media"

    @property
    def store_id(self) -> str:
        return "operator-media"

    def directory(self) -> Path:
        with self._lock:
            if self._closed:
                raise ConfigurationError("media access outlived its Work")
            return self._directory()

    def _directory(self) -> Path:
        if self.root is None:
            base = self.base
            validate_mirror_root(base)
            if mounted_filesystem(base.resolve()) not in LOCAL_FILESYSTEMS:
                raise ConfigurationError(f"Work media requires node-local scratch: {base}")
            base.mkdir(parents=True, exist_ok=True)
            root = base / self.context.work_id
            root.mkdir()
            self.root = root
            self._write(".work-owner.json")
            _LOGGER.info(
                "Work media opened run_id=%s work_id=%s root=%s",
                self.context.run_id,
                self.context.work_id,
                root,
            )
        return self.root

    def _write(self, name: str) -> None:
        assert self.root is not None
        payload = {
            "run_id": self.context.run_id,
            "work_id": self.context.work_id,
            "owner_token": self.token,
        }
        temporary = self.root / (name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.root / name)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        if self.root is None:
            return
        try:
            self._write(".work-closed.json")
            task = ClosedWorkDeletionTask(
                str(self.base.resolve()), self.context.run_id, self.context.work_id, self.token
            )
            result = self.context.submit_cleanup(task, self.binding.concurrency)
            _LOGGER.info(
                "Work media sealed run_id=%s work_id=%s cleanup=%s root=%s",
                self.context.run_id,
                self.context.work_id,
                result,
                self.root,
            )
            if result not in {"accepted", "duplicate"}:
                raise RuntimeError(f"Work cleanup handoff returned {result}")
        except Exception:
            _LOGGER.exception(
                "Work media cleanup pending run_id=%s work_id=%s root=%s",
                self.context.run_id,
                self.context.work_id,
                self.root,
            )


@dataclass
class WorkMediaBinding:
    scratch: Path
    concurrency: int
    _current: ContextVar[_MediaWork | None] | None = field(default=None, init=False, repr=False)
    _active: dict[str, _MediaWork] = field(default_factory=dict, init=False, repr=False)
    _lock: Any = field(default_factory=threading.RLock, init=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        return {"scratch": self.scratch, "concurrency": self.concurrency}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.scratch, self.concurrency, self._current = state["scratch"], state["concurrency"], None
        self._active, self._lock = {}, threading.RLock()

    @property
    def current(self) -> _MediaWork | None:
        current = None if self._current is None else self._current.get()
        if current is not None:
            return current
        with self._lock:
            if len(self._active) > 1:
                raise ConfigurationError(
                    "media thread has ambiguous Work ownership; propagate its context explicitly"
                )
            return next(iter(self._active.values()), None)

    @contextmanager
    def scope(self, context: WorkContext) -> Iterator[None]:
        work = _MediaWork(self, context)
        with self._lock:
            if self._current is None:
                self._current = ContextVar("work-media", default=None)
            if context.work_id in self._active:
                raise ConfigurationError("Work media scope identity is already active")
            self._active[context.work_id] = work
        token = self._current.set(work)
        try:
            yield
        finally:
            try:
                work.close()
            finally:
                self._current.reset(token)
                with self._lock:
                    self._active.pop(context.work_id)


class WorkMediaFileStore(LocalMediaFileStore):
    """A cached accessor follows the explicit invocation binding on every acquire."""

    def __init__(self, binding: WorkMediaBinding, fallback: Path, *, node_id: str) -> None:
        self.binding, self.fallback, self._node_id = binding, fallback, node_id

    @property
    def root(self) -> Path:
        current = self.binding.current
        return self.fallback if current is None else current.directory() / "source"

    @property
    def store_id(self) -> str:
        current = self.binding.current
        return "operator-media" if current is None else current.store_id

    def acquire(
        self, source_ref: Any, *, source_store: Any, episode_uid: str | None = None
    ) -> FileLease:
        return LocalMediaFileStore(self.root, store_id=self.store_id, node_id=self.node_id).acquire(
            source_ref, source_store=source_store, episode_uid=episode_uid
        )

    @property
    def retain_materializations(self) -> bool:
        return self.binding.current is None
