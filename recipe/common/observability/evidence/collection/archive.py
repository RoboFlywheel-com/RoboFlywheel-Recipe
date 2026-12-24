"""Deterministic, bounded ``.tar.gz`` archives for collected Run evidence."""

from __future__ import annotations

import gzip
import os
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast

from recipe.common.observability.evidence.collection.planning import (
    MAX_COLLECTION_BYTES,
    EvidenceCollectionError,
    EvidenceCollectionPlan,
    _validated_source,
    prepare_evidence_collection,
)
from recipe.common.observability.evidence.inspection import EvidenceState
from recipe.common.observability.evidence.paths import EvidencePaths
from recipe.common.utils.filesystem import fsync_directory as _fsync_directory
from recipe.common.utils.filesystem import sha256_file

EVIDENCE_ARCHIVE_SCHEMA_VERSION = "evidence-archive/v1"
_ARCHIVE_ROOT = "evidence"
_ARCHIVE_SUFFIXES = (".tar", ".gz")


@dataclass(frozen=True, slots=True)
class EvidenceArchiveResult:
    """Published archive metadata suitable for humans and automation."""

    run_id: str
    evidence_state: EvidenceState
    output: Path
    file_count: int
    source_bytes: int
    archive_bytes: int
    archive_checksum: str
    schema_version: str = EVIDENCE_ARCHIVE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "evidence_state": self.evidence_state.value,
            "output": str(self.output),
            "file_count": self.file_count,
            "source_bytes": self.source_bytes,
            "archive_bytes": self.archive_bytes,
            "archive_checksum": self.archive_checksum,
        }


def write_evidence_archive(
    *,
    run_id: str,
    paths: EvidencePaths,
    output: Path,
    max_total_bytes: int = MAX_COLLECTION_BYTES,
) -> EvidenceArchiveResult:
    """Validate evidence and atomically publish a deterministic ``.tar.gz`` archive."""

    output_path = _validate_output_path(output, paths)
    plan = prepare_evidence_collection(run_id, paths, max_total_bytes=max_total_bytes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if _path_exists(output_path):
        raise EvidenceCollectionError(f"evidence archive output already exists: {output_path}")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as raw_output:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                compresslevel=9,
                fileobj=raw_output,
                mtime=0,
            ) as compressed_output:
                write_evidence_tar_stream(
                    plan=plan,
                    paths=paths,
                    output=cast(BinaryIO, compressed_output),
                )
            raw_output.flush()
            os.fsync(raw_output.fileno())

        _validate_archive(temporary, plan)
        archive_bytes = temporary.stat().st_size
        archive_checksum = "sha256:" + sha256_file(temporary)
        _publish_no_clobber(temporary, output_path)
        _fsync_directory(output_path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    return EvidenceArchiveResult(
        run_id=run_id,
        evidence_state=plan.state,
        output=output_path,
        file_count=len(plan.relative_paths),
        source_bytes=plan.total_bytes,
        archive_bytes=archive_bytes,
        archive_checksum=archive_checksum,
    )


def write_evidence_tar_stream(
    *,
    plan: EvidenceCollectionPlan,
    paths: EvidencePaths,
    output: BinaryIO,
) -> int:
    """Write stable tar entries to ``output`` without selecting a compression format."""

    _validate_current_plan(plan, paths, phase="before")
    start = _stream_position(output)
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for relative_path in plan.relative_paths:
            source = _validated_source(paths.directory, relative_path)
            stat = source.stat()
            info = tarfile.TarInfo(name=f"{_ARCHIVE_ROOT}/{relative_path}")
            info.size = stat.st_size
            info.mode = 0o600
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            with source.open("rb") as stream:
                archive.addfile(info, stream)
    _validate_current_plan(plan, paths, phase="during")
    end = _stream_position(output)
    return end - start


def _validate_output_path(output: Path, paths: EvidencePaths) -> Path:
    if not isinstance(output, Path):
        raise TypeError("output must be a pathlib.Path")
    if output.suffixes[-2:] != list(_ARCHIVE_SUFFIXES):
        raise ValueError("evidence archive output must end with .tar.gz")
    output_path = output.expanduser().resolve(strict=False)
    evidence_directory = paths.directory.resolve(strict=False)
    try:
        output_path.relative_to(evidence_directory)
    except ValueError:
        pass
    else:
        raise EvidenceCollectionError(
            "evidence archive output must be outside the evidence directory"
        )
    return output_path


def _validate_archive(path: Path, plan: EvidenceCollectionPlan) -> None:
    expected = tuple(f"{_ARCHIVE_ROOT}/{item}" for item in plan.relative_paths)
    try:
        with tarfile.open(path, mode="r:gz") as archive:
            members = archive.getmembers()
    except (OSError, tarfile.TarError) as error:
        raise EvidenceCollectionError(f"cannot verify evidence archive: {error}") from error

    actual = tuple(member.name for member in members)
    if actual != expected:
        raise EvidenceCollectionError("evidence archive file set does not match collection plan")
    for member in members:
        member_path = PurePosixPath(member.name)
        if (
            not member.isfile()
            or not member_path.parts
            or member_path.parts[0] != _ARCHIVE_ROOT
            or any(part in {"", ".", ".."} for part in member_path.parts)
        ):
            raise EvidenceCollectionError(f"unsafe evidence archive member: {member.name}")


def _validate_current_plan(
    plan: EvidenceCollectionPlan,
    paths: EvidencePaths,
    *,
    phase: str,
) -> None:
    current = prepare_evidence_collection(
        plan.run_id,
        paths,
        max_total_bytes=max(plan.total_bytes, 1),
    )
    if (
        current.state is not plan.state
        or current.relative_paths != plan.relative_paths
        or current.total_bytes != plan.total_bytes
    ):
        raise EvidenceCollectionError(f"Run evidence changed {phase} archive creation")


def _stream_position(output: BinaryIO) -> int:
    try:
        position = output.tell()
    except (AttributeError, OSError) as error:
        raise TypeError("output must be a seek-position-aware binary stream") from error
    if not isinstance(position, int):
        raise TypeError("output stream tell() must return an integer")
    return position


def _path_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _publish_no_clobber(temporary: Path, output: Path) -> None:
    """Atomically expose a complete archive without replacing a concurrent writer."""

    try:
        os.link(temporary, output)
    except FileExistsError as error:
        raise EvidenceCollectionError(
            f"evidence archive output already exists: {output}"
        ) from error
    except OSError as error:
        raise EvidenceCollectionError(
            f"cannot atomically publish evidence archive: {type(error).__name__}"
        ) from error
    temporary.unlink()
