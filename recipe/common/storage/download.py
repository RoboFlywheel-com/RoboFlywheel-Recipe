"""Exact-version artifact downloads into caller-owned temporary files."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path
from typing import BinaryIO

from recipe.common.storage.errors import ArtifactConflictError, StoragePreconditionFailedError
from recipe.common.storage.models import ArtifactRef, ByteRange, ObjectStat, StorageRole
from recipe.common.storage.protocols import TransferBudgetStore
from recipe.common.storage.sources import DatasetSource

_COPY_BUFFER_SIZE = 1024 * 1024


def download_frozen_artifact(
    source_ref: ArtifactRef,
    *,
    source_store: DatasetSource,
    target_path: str | Path,
) -> None:
    """Download one frozen ArtifactRef without accepting a replacement version."""

    if not isinstance(source_ref, ArtifactRef):
        raise TypeError("source_ref must be an ArtifactRef")
    if not isinstance(source_store, DatasetSource):
        raise TypeError("source_store must be a DatasetSource")
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        source = source_store.parse_location(source_ref.location.uri, role=StorageRole.ARTIFACT)
        observed = source_store.stat(source)
        _validate_frozen_source(source_ref, observed)
        if _should_use_range_download(source_ref, source_store):
            _download_ranges(
                source_ref,
                source_store=source_store,
                target=target,
            )
        else:
            _download_single(source_ref, source_store=source_store, target=target)
        size_bytes = target.stat().st_size
        if size_bytes != source_ref.size_bytes:
            raise ArtifactConflictError(
                f"downloaded artifact size differs for {source_ref.location.uri}"
            )
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _should_use_range_download(source_ref: ArtifactRef, source_store: DatasetSource) -> bool:
    if not isinstance(source_store, TransferBudgetStore):
        return False
    budget = source_store.transfer_budget
    if budget is None or source_ref.version is None:
        return False
    return (
        source_ref.size_bytes >= budget.profile.multipart_download_threshold_bytes
        and source_ref.size_bytes > budget.profile.download_part_size_bytes
    )


def _download_single(
    source_ref: ArtifactRef,
    *,
    source_store: DatasetSource,
    target: Path,
) -> None:
    source = source_store.parse_location(source_ref.location.uri, role=StorageRole.ARTIFACT)
    with (
        source_store.open_reader(
            source,
            expected_version=source_ref.version,
        ) as reader,
        target.open("xb") as writer,
    ):
        _copy_exact(reader, writer, expected_bytes=source_ref.size_bytes)
        writer.flush()
        os.fsync(writer.fileno())


def _download_ranges(
    source_ref: ArtifactRef,
    *,
    source_store: DatasetSource,
    target: Path,
) -> None:
    if not isinstance(source_store, TransferBudgetStore):
        raise RuntimeError("range download requires a transfer-budget Store")
    budget = source_store.transfer_budget
    if budget is None:
        raise RuntimeError("range download requires a shared transfer budget")
    ranges = _download_ranges_for(
        source_ref.size_bytes,
        part_size_bytes=budget.profile.download_part_size_bytes,
        max_parts=budget.profile.max_download_parts_per_object,
    )
    with tempfile.TemporaryDirectory(prefix=f".{target.name}.parts-", dir=target.parent) as raw:
        part_root = Path(raw)
        futures: list[Future[None]] = []
        part_paths: list[Path] = []
        try:
            for index, byte_range in enumerate(ranges):
                part_path = part_root / f"part-{index:05d}"
                part_paths.append(part_path)
                futures.append(
                    budget.submit_task(
                        _download_range_part,
                        source_ref,
                        source_store,
                        byte_range,
                        part_path,
                    )
                )
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            for future in futures:
                with suppress(BaseException):
                    future.result()
            raise
        with target.open("xb") as writer:
            for part_path in part_paths:
                with part_path.open("rb") as reader:
                    shutil.copyfileobj(reader, writer, length=_COPY_BUFFER_SIZE)
            writer.flush()
            os.fsync(writer.fileno())


def _download_range_part(
    source_ref: ArtifactRef,
    source_store: DatasetSource,
    byte_range: ByteRange,
    part_path: Path,
) -> None:
    source = source_store.parse_location(source_ref.location.uri, role=StorageRole.ARTIFACT)
    with (
        source_store.open_reader(
            source,
            byte_range=byte_range,
            expected_version=source_ref.version,
        ) as reader,
        part_path.open("xb") as writer,
    ):
        _copy_exact(reader, writer, expected_bytes=byte_range.length)
        writer.flush()
        os.fsync(writer.fileno())


def _copy_exact(reader: BinaryIO, writer: BinaryIO, *, expected_bytes: int) -> None:
    remaining = expected_bytes
    while remaining:
        chunk = reader.read(min(_COPY_BUFFER_SIZE, remaining))
        if not chunk:
            observed_bytes = expected_bytes - remaining
            raise ArtifactConflictError(
                f"download ended early: expected {expected_bytes} bytes, got {observed_bytes}"
            )
        writer.write(chunk)
        remaining -= len(chunk)
    if reader.read(1):
        raise ArtifactConflictError(f"download exceeded the expected {expected_bytes} bytes")


def _download_ranges_for(
    size_bytes: int,
    *,
    part_size_bytes: int,
    max_parts: int,
) -> tuple[ByteRange, ...]:
    part_count = min(max_parts, math.ceil(size_bytes / part_size_bytes))
    actual_part_size = math.ceil(size_bytes / part_count)
    return tuple(
        ByteRange(start, min(size_bytes, start + actual_part_size))
        for start in range(0, size_bytes, actual_part_size)
    )


def _validate_frozen_source(
    source_ref: ArtifactRef,
    observed: ObjectStat,
) -> None:
    if (
        observed.location.backend is not source_ref.location.backend
        or observed.location.scope is not source_ref.location.scope
    ):
        raise StoragePreconditionFailedError("source backend/scope differs from frozen ArtifactRef")
    if observed.size_bytes != source_ref.size_bytes:
        raise StoragePreconditionFailedError(
            f"source size no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )
    if source_ref.version is not None and not observed.matches_version(source_ref.version):
        raise StoragePreconditionFailedError(
            f"source version no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )
    if (
        source_ref.sha256 is not None
        and observed.sha256 is not None
        and observed.sha256 != source_ref.sha256
    ):
        raise StoragePreconditionFailedError(
            f"source checksum no longer matches frozen ArtifactRef: {source_ref.location.uri}"
        )
