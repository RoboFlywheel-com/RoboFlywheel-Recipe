"""Bounded, exact deletion inside a framework-managed Dataset mirror."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import suppress
from errno import EEXIST, ENOTEMPTY
from pathlib import Path, PurePosixPath

from recipe.common.storage.cache.types import CacheError


def validate_closed_work(root: Path, work_id: str, run_id: str, token: str) -> Path:
    """Authorize only the exact, sealed owner beneath a frozen private root."""
    validate_mirror_root(root)
    target = mirror_child_path(root, work_id)
    if not target.exists():
        return target
    expected = {"run_id": run_id, "work_id": work_id, "owner_token": token}
    for name in (".work-owner.json", ".work-closed.json"):
        path = mirror_child_path(root, f"{work_id}/{name}")
        try:
            actual = json.loads(path.read_bytes())
        except (OSError, ValueError) as error:
            raise CacheError(f"Work deletion authorization unavailable: {path}") from error
        if actual != expected:
            raise CacheError(f"Work deletion ownership differs: {path}")
    return target


def iter_closed_work_files(root: Path, work_id: str) -> Iterator[str]:
    """Enumerate without a full inventory; control records outlive partial deletion."""
    target = mirror_child_path(root, work_id)

    def walk(directory: Path) -> Iterator[str]:
        try:
            entries = os.scandir(directory)
        except FileNotFoundError:
            return
        with entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_symlink():
                    raise CacheError(f"Work media contains a symbolic link: {path}")
                if entry.is_dir(follow_symlinks=False):
                    yield from walk(path)
                elif entry.is_file(follow_symlinks=False):
                    if path.parent != target or path.name not in {
                        ".work-owner.json",
                        ".work-closed.json",
                    }:
                        yield path.relative_to(root).as_posix()
                else:
                    raise CacheError(f"Work media contains a non-file entry: {path}")

    yield from walk(target)


def delete_private_file(root: Path, relative: str) -> tuple[int, int]:
    return _unlink_file(mirror_child_path(root, relative))


def finish_closed_work(root: Path, work_id: str, run_id: str, token: str) -> None:
    target = validate_closed_work(root, work_id, run_id, token)
    if not target.exists():
        return

    def prune(directory: Path) -> None:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise CacheError(f"Work media contains a symbolic link: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    prune(Path(entry.path))
        if directory != target:
            directory.rmdir()

    prune(target)
    with os.scandir(target) as entries:
        if any(entry.name not in {".work-closed.json", ".work-owner.json"} for entry in entries):
            raise CacheError(f"Work media still has undeleted entries: {target}")
    for name in (".work-closed.json", ".work-owner.json"):
        (target / name).unlink(missing_ok=True)
    target.rmdir()


def validate_mirror_root(root: Path) -> None:
    if not root.is_absolute() or root == Path(root.anchor):
        raise CacheError(f"unsafe Dataset mirror root: {root}")
    for parent in (root, *root.parents):
        if parent.is_symlink():
            raise CacheError(f"Dataset mirror path contains a symbolic link: {parent}")


def mirror_child_path(root: Path, relative: str) -> Path:
    if (
        not relative
        or relative.startswith("/")
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or "\\" in relative
    ):
        raise CacheError(f"unsafe Dataset mirror relative path: {relative!r}")
    path = root.joinpath(*PurePosixPath(relative).parts)
    if not path.is_relative_to(root) or path == root:
        raise CacheError(f"Dataset mirror path escapes root: {relative!r}")
    for parent in (path, *path.parents):
        if parent == root.parent:
            break
        if parent.is_symlink():
            raise CacheError(f"Dataset mirror path contains a symbolic link: {parent}")
    return path


def delete_complete_file(root: Path, relative: str) -> tuple[int, int]:
    """Delete one cache object only when its adjacent completion marker exists."""

    validate_mirror_root(root)
    path = mirror_child_path(root, relative)
    marker = path.with_name(f"{path.name}.complete.json")
    if marker.is_symlink():
        raise CacheError(f"Dataset mirror marker is a symbolic link: {marker}")
    try:
        marker_stat = marker.stat(follow_symlinks=False)
    except FileNotFoundError:
        return 0, 0
    if not stat.S_ISREG(marker_stat.st_mode):
        raise CacheError(f"Dataset mirror marker is not a regular file: {marker}")
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return 0, 0
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CacheError(f"Dataset mirror marker is invalid: {marker}") from error
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != "4"
        or record.get("relative_key") != relative
        or not isinstance(record.get("size_bytes"), int)
        or isinstance(record.get("size_bytes"), bool)
        or not isinstance(record.get("source_identity"), str)
        or not record["source_identity"]
    ):
        raise CacheError(f"Dataset mirror marker does not match path: {marker}")
    try:
        data_stat = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        data_stat = None
    if data_stat is not None and (
        not stat.S_ISREG(data_stat.st_mode) or data_stat.st_size != record["size_bytes"]
    ):
        raise CacheError(f"Dataset mirror object differs from marker: {path}")
    files = 0
    bytes_deleted = 0
    for candidate in (path, marker):
        try:
            details = candidate.stat(follow_symlinks=False)
            if not stat.S_ISREG(details.st_mode):
                raise CacheError(f"Dataset mirror object is not a regular file: {candidate}")
            candidate.unlink()
        except FileNotFoundError:
            continue
        files += 1
        bytes_deleted += details.st_size
    return files, bytes_deleted


def delete_residual_partition(root: Path, relative: str, *, concurrency: int) -> tuple[int, int]:
    """Remove one disjoint subtree or file using at most ``concurrency`` I/O workers."""

    validate_mirror_root(root)
    target = mirror_child_path(root, relative)
    if not target.exists():
        return 0, 0
    if target.is_symlink():
        raise CacheError(f"Dataset mirror contains a symbolic link: {target}")
    if target.is_file():
        return _unlink_file(target)
    if not target.is_dir():
        if not target.exists():
            return 0, 0
        raise CacheError(f"Dataset mirror partition is not a directory: {target}")
    files = 0
    bytes_deleted = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending: set[Future[tuple[int, int]]] = set()

        def drain() -> None:
            nonlocal files, bytes_deleted
            while pending:
                done, remaining = wait(pending, return_when=FIRST_COMPLETED)
                pending.clear()
                pending.update(remaining)
                for future in done:
                    count, size = future.result()
                    files += count
                    bytes_deleted += size

        def remove_tree(directory: Path) -> None:
            try:
                entries = os.scandir(directory)
            except FileNotFoundError:
                return
            with entries:
                for entry in entries:
                    child = Path(entry.path)
                    try:
                        if entry.is_symlink():
                            raise CacheError(f"Dataset mirror contains a symbolic link: {child}")
                        if entry.is_dir(follow_symlinks=False):
                            remove_tree(child)
                        elif entry.is_file(follow_symlinks=False):
                            pending.add(pool.submit(_unlink_file, child))
                            if len(pending) >= 2 * concurrency:
                                drain()
                        else:
                            child.stat(follow_symlinks=False)
                            raise CacheError(f"Dataset mirror contains a non-file entry: {child}")
                    except FileNotFoundError:
                        continue
            drain()
            with suppress(FileNotFoundError):
                directory.rmdir()

        remove_tree(target)
    return files, bytes_deleted


def remove_empty_mirror_root(root: Path) -> None:
    validate_mirror_root(root)
    with suppress(FileNotFoundError):
        root.rmdir()


def prune_empty_mirror_parents(root: Path, cache_root: Path) -> None:
    """Remove empty mirror ancestors below the configured cache root."""

    validate_mirror_root(root)
    validate_mirror_root(cache_root)
    if root == cache_root or not root.is_relative_to(cache_root):
        raise CacheError(f"Dataset mirror is outside cache root: {root}")
    parent = root.parent
    while parent != cache_root:
        validate_mirror_root(parent)
        try:
            parent.rmdir()
        except FileNotFoundError:
            pass
        except OSError as error:
            if error.errno in {EEXIST, ENOTEMPTY}:
                break
            raise
        parent = parent.parent


def delete_residual_root(root: Path, *, concurrency: int) -> tuple[int, int]:
    """Drain one mirror without collecting its directory entries in memory."""

    validate_mirror_root(root)
    if not root.exists():
        return 0, 0
    files = 0
    size = 0
    while True:
        try:
            with os.scandir(root) as entries:
                child = next(entries, None)
        except FileNotFoundError:
            return files, size
        if child is None:
            break
        count, bytes_deleted = delete_residual_partition(root, child.name, concurrency=concurrency)
        files += count
        size += bytes_deleted
    remove_empty_mirror_root(root)
    return files, size


def delete_shared_file_shard(
    root: Path, *, shard_index: int, shard_count: int, concurrency: int
) -> tuple[int, int]:
    """Unlink one stable, disjoint file shard without deleting any directories."""

    validate_mirror_root(root)
    if not 0 <= shard_index < shard_count or concurrency <= 0:
        raise ValueError("invalid shared cache deletion shard")
    if not root.exists():
        return 0, 0
    files = 0
    size = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending: set[Future[tuple[int, int]]] = set()

        def drain() -> None:
            nonlocal files, size
            while pending:
                done, remaining = wait(pending, return_when=FIRST_COMPLETED)
                pending.clear()
                pending.update(remaining)
                for future in done:
                    count, bytes_deleted = future.result()
                    files += count
                    size += bytes_deleted

        for path in _iter_tree_files(root):
            relative = path.relative_to(root).as_posix()
            digest = hashlib.blake2b(relative.encode(), digest_size=8).digest()
            if int.from_bytes(digest, "big") % shard_count != shard_index:
                continue
            pending.add(pool.submit(_unlink_file, path))
            if len(pending) >= 2 * concurrency:
                drain()
        drain()
    return files, size


def _iter_tree_files(directory: Path) -> Iterator[Path]:
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            try:
                if entry.is_symlink():
                    raise CacheError(f"Dataset mirror contains a symbolic link: {path}")
                if entry.is_dir(follow_symlinks=False):
                    yield from _iter_tree_files(path)
                elif entry.is_file(follow_symlinks=False):
                    yield path
                else:
                    raise CacheError(f"Dataset mirror contains a non-file entry: {path}")
            except FileNotFoundError:
                continue


def _unlink_file(path: Path) -> tuple[int, int]:
    try:
        details = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(details.st_mode):
            raise CacheError(f"Dataset mirror object is not a regular file: {path}")
        path.unlink()
    except FileNotFoundError:
        return 0, 0
    return 1, details.st_size
