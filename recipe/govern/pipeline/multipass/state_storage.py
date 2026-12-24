"""Driver-local Task state with verified, descriptor-preserving POSIX spill."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.utils.filesystem import fsync_directory
from recipe.govern.checkpoint.result_shards import DEFAULT_RESULT_SHARD_MAX_BYTES
from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json

if TYPE_CHECKING:
    from recipe.deployment.multipass import MultiPassStorageConfig
    from recipe.govern.pipeline.multipass.task_state import TaskStateDescriptor, TaskStateStore

_LOCATION_SCHEMA = "task-state-location/v1"


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _verify_payload(path: Path, descriptor: TaskStateDescriptor) -> None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != descriptor.size_bytes or digest.hexdigest() != descriptor.sha256:
            raise DataInvariantError(f"Task state content mismatch task_id={descriptor.task_id}")
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        identity = json.loads((parquet.schema_arrow.metadata or {})[b"recipe.task_state"])
        expected = {
            key: descriptor.to_dict()[key]
            for key in (
                "task_id",
                "task_digest",
                "run_id",
                "segment",
                "plan_digest",
                "schema_version",
            )
        }
        if identity != expected or parquet.metadata.num_rows != descriptor.row_count:
            raise DataInvariantError(
                f"Task state Parquet binding mismatch task_id={descriptor.task_id}"
            )
    except (OSError, ValueError, KeyError) as error:
        raise DataInvariantError(
            f"cannot read Task state task_id={descriptor.task_id}: verification failed: {error}"
        ) from error


def _task_id_from_control(path: Path) -> str:
    try:
        raw = json.loads(path.read_bytes())
        task_id = raw.get("task_id") if isinstance(raw, dict) else None
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("descriptor requires a non-empty Task identity")
        return task_id
    except (OSError, ValueError) as error:
        raise DataInvariantError(f"invalid Task state descriptor {path}: {error}") from error


class _PayloadWriter(io.RawIOBase):
    """One uncommitted Parquet stream; only its completed descriptor becomes durable."""

    def __init__(self, owner: TaskStateStorage, store: TaskStateStore, task_id: str) -> None:
        super().__init__()
        self.owner, self.store, self.task_id = owner, store, task_id
        self.target = store.root / store._key(task_id).with_suffix(".parquet")
        self.local = True
        self._reserved = 0
        self._size = 0
        self._digest = hashlib.sha256()
        self.committed = False
        self.path, self._file = self._temporary(self.target.parent)

    def _temporary(self, directory: Path) -> tuple[Path, BinaryIO]:
        directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{self.target.name}.", dir=directory)
        return Path(name), cast(BinaryIO, os.fdopen(fd, "wb"))

    @property
    def size_bytes(self) -> int:
        return self._size

    @property
    def sha256(self) -> str:
        return self._digest.hexdigest()

    def writable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._size

    def flush(self) -> None:
        stream = getattr(self, "_file", None)
        if stream is not None and not stream.closed:
            stream.flush()

    def close(self) -> None:
        stream = getattr(self, "_file", None)
        if stream is not None and not stream.closed:
            try:
                stream.flush()
                os.fsync(stream.fileno())
            finally:
                stream.close()
        super().close()

    def _migrate_to_nas(self, incoming: int) -> None:
        root = self.owner.config.nas_root
        if root is None:
            raise DataInvariantError(
                "Driver Task state capacity exhausted and NAS spill is unavailable"
            )
        scope = digest_json(
            {
                "run_id": self.store.run_id,
                "segment": self.store.segment,
                "plan_digest": self.store.plan_digest,
            }
        )
        directory = root / scope / ".staging" / self.store._key(self.task_id).parent
        if not directory.resolve(strict=False).is_relative_to(root.resolve()):
            raise DataInvariantError("Task state NAS staging path escapes configured root")
        directory.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(directory).free < self._size + incoming:
            raise DataInvariantError("NAS Task state capacity exhausted")
        self._file.flush()
        path, output = self._temporary(directory)
        try:
            with self.path.open("rb") as source:
                shutil.copyfileobj(source, output)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            output.close()
            path.unlink(missing_ok=True)
            raise
        self._file.close()
        previous = self.path
        previous.unlink()
        fsync_directory(previous.parent)
        self.owner._pending_local_bytes -= self._reserved
        self._reserved = 0
        self.path, self._file, self.local = path, output, False

    def write(self, payload: Any) -> int:
        if self.closed:
            raise ValueError("write to a closed Task state stream")
        size = len(payload)
        with self.owner._lock:
            if self.local:
                limit = self.owner.config.local_max_bytes
                if self._size and (limit is None or self._size + size <= limit):
                    self.owner._spill_until(size)
                if not self.owner._available(size):
                    self._migrate_to_nas(size)
            if not self.local and shutil.disk_usage(self.path.parent).free < size:
                raise DataInvariantError("NAS Task state capacity exhausted")
            if self.local:
                self.owner._pending_local_bytes += size
                self._reserved += size
            written = self._file.write(payload)
            if written != size:
                raise DataInvariantError("incomplete Task state stream write")
            self._size += written
            self._digest.update(payload)
            return written

    def commit(self, descriptor: TaskStateDescriptor) -> None:
        self.close()
        _verify_payload(self.path, descriptor)
        with self.owner._lock:
            if self.owner._readers.get(self.target, 0):
                raise DataInvariantError("cannot replace Task state with an in-flight read")
            if self.local:
                old_size = self.target.stat().st_size if self.target.exists() else 0
                os.replace(self.path, self.target)
                fsync_directory(self.target.parent)
                self.owner._pending_local_bytes -= self._reserved
                self._reserved = 0
                self.owner._local_bytes += descriptor.size_bytes - old_size
                self.committed = True
                location = self.owner._location_file(self.store, descriptor)
                if location.exists():
                    location.unlink()
                    fsync_directory(location.parent)
            else:
                target = self.owner._nas_path(descriptor)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path
                os.replace(temporary, target)
                fsync_directory(target.parent)
                self.committed = True
                self.owner._prune_nas_parents(self.store, temporary)
                self.owner._publish_location(self.store, descriptor)
                self.owner._release_local(self.target)

    def discard(self) -> None:
        try:
            self.close()
        finally:
            with self.owner._lock:
                self.owner._pending_local_bytes -= self._reserved
                self._reserved = 0
                if not self.committed:
                    self.path.unlink(missing_ok=True)
                    if not self.local:
                        self.owner._prune_nas_parents(self.store, self.path)


class TaskStateStorage:
    """Own physical residency; logical descriptors and manifests remain immutable."""

    def __init__(
        self, config: MultiPassStorageConfig, *, memory_budget_bytes: int | None = None
    ) -> None:
        self.config = config
        self.memory_budget_bytes = (
            DEFAULT_RESULT_SHARD_MAX_BYTES if memory_budget_bytes is None else memory_budget_bytes
        )
        self._workspace: Callable[[int, int, str | None], AbstractContextManager[int]] | None = None
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes <= 0:
            raise ValueError("Task state processing budget must be positive")
        self._stores: dict[Path, TaskStateStore] = {}
        self._lock = threading.RLock()
        self._readers: dict[Path, int] = {}
        self._moving: set[Path] = set()
        self._pending_release: set[Path] = set()
        self._local_bytes = 0
        self._pending_local_bytes = 0

    def bind_workspace(
        self, workspace: Callable[[int, int, str | None], AbstractContextManager[int]]
    ) -> None:
        if self._workspace is not None:
            raise DataInvariantError("Task state workspace already has a Run owner")
        self._workspace = workspace

    @contextmanager
    def workspace(
        self, minimum: int, dataset_id: str | None = None, *, preferred_bytes: int | None = None
    ) -> Iterator[int]:
        if not 0 < minimum <= self.memory_budget_bytes:
            raise DataInvariantError(
                f"one Episode state exceeds processing workspace required_bytes={minimum} "
                f"budget_bytes={self.memory_budget_bytes}"
            )
        preferred = min(
            self.memory_budget_bytes,
            self.memory_budget_bytes if preferred_bytes is None else preferred_bytes,
        )
        if preferred < minimum:
            raise ValueError("preferred state workspace must cover one row")
        if self._workspace is None:
            yield preferred
        else:
            with self._workspace(minimum, preferred, dataset_id) as amount:
                yield amount

    def register_store(self, store: TaskStateStore) -> None:
        with self._lock:
            if store.root in self._stores:
                previous = self._stores[store.root]
                if (previous.run_id, previous.segment, previous.plan_digest) != (
                    store.run_id,
                    store.segment,
                    store.plan_digest,
                ):
                    raise DataInvariantError("Task state root registered with conflicting identity")
                return
            store.root.mkdir(parents=True, exist_ok=True)
            self._stores[store.root] = store
            self._local_bytes += sum(
                path.stat().st_size
                for path in store.root.glob("tasks/*/*")
                if path.is_file() and (path.name.endswith(".parquet") or ".parquet." in path.name)
            )

    def _location_file(self, store: TaskStateStore, descriptor: TaskStateDescriptor) -> Path:
        return (
            store.root
            / "locations"
            / Path(descriptor.path).relative_to("tasks").with_suffix(".json")
        )

    def _nas_relative(self, descriptor: TaskStateDescriptor) -> Path:
        scope = digest_json(
            {
                "run_id": descriptor.run_id,
                "segment": descriptor.segment,
                "plan_digest": descriptor.plan_digest,
            }
        )
        return Path(scope) / descriptor.sha256 / descriptor.path

    def _nas_path(self, descriptor: TaskStateDescriptor) -> Path:
        if self.config.nas_root is None:
            raise DataInvariantError("Task state NAS spill is not configured")
        root = self.config.nas_root.resolve()
        path = root / self._nas_relative(descriptor)
        if not path.resolve(strict=False).is_relative_to(root):
            raise DataInvariantError("Task state NAS path escapes configured root")
        return path

    def _location(self, descriptor: TaskStateDescriptor) -> dict[str, object]:
        return {
            "schema_version": _LOCATION_SCHEMA,
            "task_id": descriptor.task_id,
            "task_digest": descriptor.task_digest,
            "run_id": descriptor.run_id,
            "segment": descriptor.segment,
            "plan_digest": descriptor.plan_digest,
            "sha256": descriptor.sha256,
            "size_bytes": descriptor.size_bytes,
            "nas_path": self._nas_relative(descriptor).as_posix(),
        }

    def payload_path(self, store: TaskStateStore, descriptor: TaskStateDescriptor) -> Path:
        location = self._location_file(store, descriptor)
        if not location.exists():
            return store.root / descriptor.path
        try:
            value = json.loads(location.read_bytes())
        except (OSError, ValueError) as error:
            raise DataInvariantError(
                f"cannot read Task state location task_id={descriptor.task_id}: {error}"
            ) from error
        if value != self._location(descriptor):
            raise DataInvariantError(
                f"Task state location identity mismatch task_id={descriptor.task_id}"
            )
        return self._nas_path(descriptor)

    @contextmanager
    def read_payload(
        self, store: TaskStateStore, descriptor: TaskStateDescriptor
    ) -> Iterator[Path]:
        with self._lock:
            path = self.payload_path(store, descriptor)
            self._readers[path] = self._readers.get(path, 0) + 1
        try:
            yield path
        finally:
            with self._lock:
                count = self._readers[path] - 1
                if count:
                    self._readers[path] = count
                else:
                    del self._readers[path]
                    if path in self._pending_release:
                        self._pending_release.remove(path)
                        self._release_local(path)

    def _available(self, additional: int) -> bool:
        limit = self.config.local_max_bytes
        if limit is not None and self._local_bytes + self._pending_local_bytes + additional > limit:
            return False
        if not self._stores:
            return True
        root = self.config.local_root or next(iter(self._stores))
        root.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(root).free - additional >= self.config.reserve_free_bytes

    def _release_local(self, path: Path) -> None:
        if not path.exists():
            return
        size = path.stat().st_size
        path.unlink()
        self._local_bytes = max(0, self._local_bytes - size)
        fsync_directory(path.parent)

    def _publish_location(self, store: TaskStateStore, descriptor: TaskStateDescriptor) -> None:
        _write_atomic(
            self._location_file(store, descriptor), canonical_json_bytes(self._location(descriptor))
        )

    def _publish_nas(
        self,
        store: TaskStateStore,
        descriptor: TaskStateDescriptor,
        *,
        source: Path | None = None,
        payload: bytes | None = None,
    ) -> None:
        target = self._nas_path(descriptor)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            _verify_payload(target, descriptor)
        else:
            fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            temporary = Path(temporary_name)
            try:
                with os.fdopen(fd, "wb") as stream:
                    if source is not None:
                        with source.open("rb") as incoming:
                            shutil.copyfileobj(incoming, stream, length=1024 * 1024)
                    elif payload is not None:
                        stream.write(payload)
                    else:
                        raise ValueError("NAS publication requires source or payload")
                    stream.flush()
                    os.fsync(stream.fileno())
                _verify_payload(temporary, descriptor)
                os.replace(temporary, target)
                fsync_directory(target.parent)
            finally:
                temporary.unlink(missing_ok=True)
        self._publish_location(store, descriptor)

    def spill(self, store: TaskStateStore, task_id: str) -> bool:
        descriptor = store.descriptor(task_id)
        local = store.root / descriptor.path
        with self._lock:
            if local in self._moving or self._readers.get(local, 0) or not local.exists():
                return False
            self._moving.add(local)
        try:
            _verify_payload(local, descriptor)
            self._publish_nas(store, descriptor, source=local)
            with self._lock:
                if self._readers.get(local, 0):
                    self._pending_release.add(local)
                else:
                    self._release_local(local)
            return True
        except OSError as error:
            raise DataInvariantError(
                f"cannot spill Task state task_id={task_id}: {error}"
            ) from error
        finally:
            with self._lock:
                self._moving.discard(local)

    def _spill_until(self, additional: int) -> None:
        limit = self.config.local_max_bytes
        if (
            self._available(additional)
            or self.config.nas_root is None
            or self._local_bytes == 0
            or (limit is not None and additional > limit)
        ):
            return
        for store in tuple(self._stores.values()):
            # Residency is physical: NAS-only descriptor history cannot free
            # local space and must not become an ever-growing admission scan.
            for payload in store.root.glob("tasks/*/*.parquet"):
                if payload in self._moving or self._readers.get(payload, 0):
                    continue
                path = payload.with_suffix(".json")
                if not path.exists():
                    continue
                task_id = _task_id_from_control(path)
                self.spill(store, task_id)
                if self._available(additional):
                    return

    def before_admit(self) -> None:
        """Release cold committed payloads before admitting additional first-pass work."""
        with self._lock:
            self._spill_until(1)
            if not self._available(0) and self.config.nas_root is None:
                raise DataInvariantError(
                    "Driver Task state capacity exhausted and NAS spill is unavailable"
                )

    @contextmanager
    def open_payload(self, store: TaskStateStore, task_id: str) -> Iterator[_PayloadWriter]:
        local = store.root / store._key(task_id).with_suffix(".parquet")
        with self._lock:
            if self._readers.get(local, 0) or local in self._moving:
                raise DataInvariantError(
                    "cannot replace Task state with an in-flight read or transfer"
                )
            self._moving.add(local)
        stream = None
        try:
            stream = _PayloadWriter(self, store, task_id)
            yield stream
        except OSError as error:
            raise DataInvariantError(
                f"cannot persist Task state task_id={task_id}: {error}"
            ) from error
        finally:
            try:
                if stream is not None:
                    stream.discard()
            finally:
                with self._lock:
                    self._moving.discard(local)

    def write_payload(
        self, store: TaskStateStore, descriptor: TaskStateDescriptor, payload: bytes
    ) -> None:
        if (
            len(payload) != descriptor.size_bytes
            or hashlib.sha256(payload).hexdigest() != descriptor.sha256
        ):
            raise DataInvariantError("Task state payload does not match descriptor")
        with self.open_payload(store, descriptor.task_id) as stream:
            stream.write(payload)
            stream.commit(descriptor)

    def iter_payload_stats(self, store: TaskStateStore) -> Iterator[dict[str, Any]]:
        """Stream selected Task residency statistics using descriptors and stat only."""
        for control in store.root.glob("tasks/*/*.json"):
            try:
                descriptor = store.descriptor(_task_id_from_control(control))
                local = store.root / descriptor.path
                nas = self._nas_path(descriptor) if self.config.nas_root is not None else None
                yield {
                    "task_id": descriptor.task_id,
                    "row_count": descriptor.row_count,
                    "logical_bytes": descriptor.size_bytes,
                    "local_bytes": local.stat().st_size if local.exists() else 0,
                    "nas_bytes": nas.stat().st_size if nas is not None and nas.exists() else 0,
                }
            except (OSError, KeyError, ValueError) as error:
                raise DataInvariantError(
                    f"cannot inspect Task state residency {control}: {error}"
                ) from error

    def _validate_owned_payload(self, store: TaskStateStore, path: Path) -> None:
        import pyarrow.parquet as pq

        try:
            parquet = pq.ParquetFile(path)
            identity = json.loads((parquet.schema_arrow.metadata or {})[b"recipe.task_state"])
            if not isinstance(identity, dict):
                raise ValueError("embedded Task identity must be an object")
            if any(
                identity.get(key) != value
                for key, value in (
                    ("run_id", store.run_id),
                    ("segment", store.segment),
                    ("plan_digest", store.plan_digest),
                )
            ):
                raise DataInvariantError(
                    f"orphan Task state has a different owner; preserved: {path}"
                )
            task_id = identity.get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("missing Task identity")
            expected_name = store._key(task_id).with_suffix(".parquet").name
            if path.name != expected_name and not path.name.startswith(f".{expected_name}."):
                raise ValueError("payload name differs from embedded Task identity")
        except (OSError, KeyError, ValueError) as error:
            raise DataInvariantError(
                f"cannot establish orphan Task state ownership; preserved {path}: {error}"
            ) from error

    def _prune_nas_parents(self, store: TaskStateStore, payload: Path) -> None:
        if self.config.nas_root is None:
            return
        root = self.config.nas_root.resolve()
        scope = root / digest_json(
            {"run_id": store.run_id, "segment": store.segment, "plan_digest": store.plan_digest}
        )
        parent = payload.parent
        if not parent.is_relative_to(scope):
            raise DataInvariantError("Task state directory cleanup escapes Dataset scope")
        while parent.is_relative_to(scope):
            # A symlink is an unknown ownership boundary, even when its target
            # happens to remain inside the configured NAS root.
            if parent.resolve(strict=False) != parent:
                return
            try:
                parent.rmdir()
            except FileNotFoundError:
                pass
            except OSError as error:
                if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    return
                raise
            else:
                fsync_directory(parent.parent)
            if parent == scope:
                return
            parent = parent.parent

    def _prune_empty_nas_layout(self, store: TaskStateStore) -> None:
        if self.config.nas_root is None:
            return
        scope = self.config.nas_root.resolve() / digest_json(
            {"run_id": store.run_id, "segment": store.segment, "plan_digest": store.plan_digest}
        )
        if not scope.exists() or scope.is_symlink():
            return
        hexadecimal = frozenset("0123456789abcdef")
        for content in scope.iterdir():
            if (
                content.is_symlink()
                or not content.is_dir()
                or len(content.name) != 64
                or not set(content.name) <= hexadecimal
            ):
                continue
            tasks = content / "tasks"
            if tasks.is_dir() and not tasks.is_symlink():
                for prefix in tasks.iterdir():
                    if (
                        prefix.is_dir()
                        and not prefix.is_symlink()
                        and len(prefix.name) == 2
                        and set(prefix.name) <= hexadecimal
                    ):
                        self._prune_nas_parents(store, prefix / ".empty-layout")
                self._prune_nas_parents(store, tasks / ".empty-layout")
            self._prune_nas_parents(store, content / ".empty-layout")
        self._prune_nas_parents(store, scope / ".empty-layout")

    def _cleanup_orphan_payloads(self, store: TaskStateStore) -> None:
        roots = [(store.root, store.root / "tasks", True)]
        if self.config.nas_root is not None:
            nas_root = self.config.nas_root.resolve()
            scope = digest_json(
                {"run_id": store.run_id, "segment": store.segment, "plan_digest": store.plan_digest}
            )
            roots.append((nas_root, nas_root / scope, False))
        for boundary, scan, local in roots:
            if not scan.exists():
                continue

            def scan_error(error: OSError) -> None:
                raise DataInvariantError(f"cannot scan orphan Task state: {error}") from error

            # Bottom-up traversal finishes scanning children before cleanup prunes their parents.
            for directory, _, names in os.walk(scan, topdown=False, onerror=scan_error):
                for name in names:
                    path = Path(directory) / name
                    if not path.is_file() or (
                        not path.name.endswith(".parquet") and ".parquet." not in path.name
                    ):
                        continue
                    if not path.resolve(strict=False).is_relative_to(boundary.resolve()):
                        raise DataInvariantError(
                            f"orphan Task state path escapes owner root; preserved: {path}"
                        )
                    if self._readers.get(path, 0) or path in self._moving:
                        raise DataInvariantError(
                            f"orphan Task state still in flight; preserved: {path}"
                        )
                    self._validate_owned_payload(store, path)
                    try:
                        if local:
                            self._release_local(path)
                        else:
                            path.unlink()
                            fsync_directory(path.parent)
                            self._prune_nas_parents(store, path)
                    except OSError as error:
                        raise DataInvariantError(
                            f"cannot clean orphan Task state {path}: {error}"
                        ) from error

    def cleanup_store(self, store: TaskStateStore) -> None:
        """Delete only this completed Dataset's payloads, retaining all control records."""
        with self._lock:
            if any(path.is_relative_to(store.root) for path in self._moving):
                raise DataInvariantError("Task state cleanup has an in-flight write or transfer")
            for path in store.root.glob("tasks/*/*.json"):
                task_id = _task_id_from_control(path)
                descriptor = store.descriptor(task_id)
                local = store.root / descriptor.path
                if self._location_file(store, descriptor).exists():
                    self.payload_path(store, descriptor)
                nas = self._nas_path(descriptor) if self.config.nas_root is not None else None
                if (
                    local in self._moving
                    or self._readers.get(local, 0)
                    or (nas is not None and self._readers.get(nas, 0))
                ):
                    raise DataInvariantError(
                        f"Task state cleanup has an in-flight read task_id={task_id}"
                    )
                try:
                    self._release_local(local)
                    if nas is not None:
                        nas.unlink(missing_ok=True)
                        if nas.parent.exists():
                            fsync_directory(nas.parent)
                        self._prune_nas_parents(store, nas)
                except OSError as error:
                    raise DataInvariantError(
                        f"cannot clean Task state task_id={task_id}: {error}"
                    ) from error
            self._cleanup_orphan_payloads(store)
            self._prune_empty_nas_layout(store)
