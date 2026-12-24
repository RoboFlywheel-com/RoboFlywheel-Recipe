"""Local committed storage for multi-pass control-plane manifests and shards."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, TypeVar, cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.storage._io import compute_stream_identity
from recipe.govern.pipeline.multipass.decision_parquet import (
    SHARD_TARGET_BYTES,
    iter_decision_rows,
    write_decision_payload,
)
from recipe.govern.pipeline.multipass.models import (
    INLINE_PASS2_PLAN_SCHEMA_VERSION,
    PASS2_PLAN_SCHEMA_VERSION,
    ControlShard,
    ConvergeOutputs,
    DecisionRecord,
    DecisionsManifest,
    Pass2PlanManifest,
    Pass2PlanRecord,
    canonical_json_bytes,
)

if TYPE_CHECKING:
    import pyarrow as pa

_RecordT = TypeVar("_RecordT", DecisionRecord, Pass2PlanRecord)
_LoadT = TypeVar("_LoadT")
_MANIFEST_FILENAME = "manifest.json"
_COMPLETION_FILENAME = "completion.json"


class CommittedControlStore:
    """Read and write manifest-last control-plane artifacts."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def commit_decisions(
        self,
        *,
        run_id: str,
        segment: str,
        dataset_catalog_digest: str,
        episode_index_manifest_digest: str,
        records: Iterable[DecisionRecord],
        shard_size: int = 10_000,
        shard_written: Callable[[int], None] | None = None,
        decision_attribute_types: Mapping[str, pa.DataType] | None = None,
    ) -> DecisionsManifest:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        if self.is_committed:
            existing = self.load_decisions_manifest()
            if (
                existing.run_id == run_id
                and existing.segment == segment
                and existing.dataset_catalog_digest == dataset_catalog_digest
                and existing.episode_index_manifest_digest == episode_index_manifest_digest
                and _records_equal(self.iter_decisions(existing), records)
            ):
                return existing
            raise DataInvariantError(
                "committed decisions store already exists and conflicts with the current request: "
                f"root={self.root}, existing=(run_id={existing.run_id!r}, "
                f"segment={existing.segment!r}, "
                f"dataset_catalog_digest={existing.dataset_catalog_digest!r}, "
                "episode_index_manifest_digest="
                f"{existing.episode_index_manifest_digest!r}, "
                f"manifest_digest={existing.manifest_digest!r}), "
                f"current=(run_id={run_id!r}, segment={segment!r}, "
                f"dataset_catalog_digest={dataset_catalog_digest!r}, "
                f"episode_index_manifest_digest={episode_index_manifest_digest!r}). "
                "The records or immutable identity differ; use the original request or a new "
                "empty control-store root."
            )
        shards, counts = self._write_shards(
            records,
            shard_size=shard_size,
            kind="decisions",
            shard_written=shard_written,
            decision_attribute_types=decision_attribute_types,
        )
        manifest = DecisionsManifest(
            run_id=run_id,
            segment=segment,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
            total_count=counts["records"],
            keep_count=counts["keep"],
            drop_count=counts["drop"],
            failed_count=counts["failed"],
            shards=shards,
        )
        self._commit_manifest(manifest.to_dict(), manifest.manifest_digest)
        return manifest

    def commit_pass2_plan(
        self,
        *,
        run_id: str,
        segment: str,
        decisions_manifest_digest: str,
        dataset_catalog_digest: str,
        episode_index_manifest_digest: str,
        total_count: int,
        records: Iterable[Pass2PlanRecord],
        shard_size: int = 10_000,
    ) -> Pass2PlanManifest:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        if self.is_committed:
            existing = self.load_pass2_plan_manifest()
            if (
                existing.run_id == run_id
                and existing.segment == segment
                and existing.decisions_manifest_digest == decisions_manifest_digest
                and existing.dataset_catalog_digest == dataset_catalog_digest
                and existing.episode_index_manifest_digest == episode_index_manifest_digest
                and existing.total_count == total_count
                and _records_equal(self.iter_pass2_plan(existing), records)
            ):
                return existing
            raise DataInvariantError(
                "committed Pass2Plan store conflicts with the current request: "
                f"root={self.root}, existing=(run_id={existing.run_id!r}, "
                f"segment={existing.segment!r}, "
                f"decisions_manifest_digest={existing.decisions_manifest_digest!r}, "
                f"dataset_catalog_digest={existing.dataset_catalog_digest!r}, "
                "episode_index_manifest_digest="
                f"{existing.episode_index_manifest_digest!r}, "
                f"total_count={existing.total_count}, "
                f"manifest_digest={existing.manifest_digest!r}), "
                f"current=(run_id={run_id!r}, segment={segment!r}, "
                f"decisions_manifest_digest={decisions_manifest_digest!r}, "
                f"dataset_catalog_digest={dataset_catalog_digest!r}, "
                f"episode_index_manifest_digest={episode_index_manifest_digest!r}, "
                f"total_count={total_count}). The records or "
                "immutable identity differ; use the original request or a new empty "
                "control-store root."
            )
        shards, counts = self._write_shards(records, shard_size=shard_size, kind="pass2")
        if counts["records"] != total_count:
            raise DataInvariantError(
                f"Pass2Plan emitted {counts['records']} records but total_count is {total_count}"
            )
        manifest = Pass2PlanManifest(
            schema_version=PASS2_PLAN_SCHEMA_VERSION
            if counts["referenced"]
            else INLINE_PASS2_PLAN_SCHEMA_VERSION,
            run_id=run_id,
            segment=segment,
            decisions_manifest_digest=decisions_manifest_digest,
            dataset_catalog_digest=dataset_catalog_digest,
            episode_index_manifest_digest=episode_index_manifest_digest,
            total_count=total_count,
            keep_count=counts["keep"],
            drop_count=counts["drop"],
            failed_count=counts["failed"],
            shards=shards,
        )
        self._commit_manifest(manifest.to_dict(), manifest.manifest_digest)
        return manifest

    def load_decisions_manifest(self, *, validate_shards: bool = False) -> DecisionsManifest:
        """Load committed decisions metadata, optionally validating every shard.

        Normal streaming consumers should leave ``validate_shards`` disabled because
        :meth:`iter_decisions` validates each shard while reading it. Enable the flag
        for diagnostics that need eager payload verification without consuming rows.
        """

        raw = self._load_committed_manifest()
        try:
            manifest = DecisionsManifest.from_dict(raw)
        except ValueError as error:
            raise DataInvariantError(f"invalid decisions manifest: {error}") from error
        if validate_shards:
            self._validate_shards(manifest.shards)
        return manifest

    def load_pass2_plan_manifest(self, *, validate_shards: bool = False) -> Pass2PlanManifest:
        """Load committed Pass 2 metadata, optionally validating every shard."""

        raw = self._load_committed_manifest()
        try:
            manifest = Pass2PlanManifest.from_dict(raw)
        except ValueError as error:
            raise DataInvariantError(f"invalid Pass2Plan manifest: {error}") from error
        if validate_shards:
            self._validate_shards(manifest.shards)
        return manifest

    @property
    def is_committed(self) -> bool:
        """Return whether the manifest-last commit marker exists."""

        return (self.root / _COMPLETION_FILENAME).is_file()

    def iter_decisions(self, manifest: DecisionsManifest) -> Iterator[DecisionRecord]:
        for shard in manifest.shards:
            yield from self.iter_decision_shard(shard)

    def iter_decision_shard(
        self,
        shard: ControlShard,
        *,
        include_outputs: bool = True,
        row_indices: Sequence[int] | None = None,
    ) -> Iterator[DecisionRecord]:
        """Verify one shard, optionally selecting ascending rows from a Parquet shard."""
        if shard.path.endswith(".parquet"):
            path = self.shard_path(shard)
            with self._open_parquet_shard(path, shard) as stream:
                yield from iter_decision_rows(
                    stream, shard, row_indices, include_outputs=include_outputs
                )
            return
        if row_indices is not None:
            raise DataInvariantError("Pass 2 decision references require a Parquet shard")
        for record in self._iter_records((shard,), DecisionRecord.from_dict):
            if not include_outputs and not record.outputs.is_empty:
                record = replace(record, outputs=ConvergeOutputs())
            yield record

    def iter_pass2_plan(self, manifest: Pass2PlanManifest) -> Iterator[Pass2PlanRecord]:
        yield from self._iter_records(manifest.shards, Pass2PlanRecord.from_dict)

    def iter_pass2_plan_shard(self, shard: ControlShard) -> Iterator[Pass2PlanRecord]:
        """Read and validate one Pass 2 shard without scanning sibling shards."""

        yield from self._iter_records((shard,), Pass2PlanRecord.from_dict)

    def write_diagnostic(self, payload: Mapping[str, object]) -> Path:
        path = self.root / "diagnostics" / "pass2-planning.json"
        _write_bytes_atomically(path, canonical_json_bytes(payload) + b"\n")
        return path

    def publish_staged_pass2_plan(
        self,
        staged_store: CommittedControlStore,
        manifest: Pass2PlanManifest,
    ) -> Pass2PlanManifest:
        """Publish a validated staged plan with the completion marker written last."""

        if staged_store.root == self.root:
            raise ValueError("staged_store must be different from the destination store")
        staged_manifest = staged_store.load_pass2_plan_manifest()
        if staged_manifest != manifest:
            raise DataInvariantError(
                "staged Pass2Plan manifest does not match the publish request: "
                f"staged_root={staged_store.root}, destination_root={self.root}, "
                f"staged_manifest_digest={staged_manifest.manifest_digest!r}, "
                f"requested_manifest_digest={manifest.manifest_digest!r}"
            )

        diagnostic_source = staged_store.root / "diagnostics" / "pass2-planning.json"
        diagnostic_target = self.root / "diagnostics" / "pass2-planning.json"
        if self.is_committed:
            existing = self.load_pass2_plan_manifest(validate_shards=True)
            if existing != manifest:
                raise DataInvariantError(
                    "committed control store contains a different Pass2Plan: "
                    f"root={self.root}, "
                    f"existing_manifest_digest={existing.manifest_digest!r}, "
                    f"requested_manifest_digest={manifest.manifest_digest!r}. Use the "
                    "original plan or a new empty control-store root."
                )
            if diagnostic_source.is_file():
                _copy_file_atomically(diagnostic_source, diagnostic_target)
            return existing

        for shard in manifest.shards:
            _copy_validated_shard_atomically(
                staged_store.shard_path(shard),
                self.shard_path(shard),
                shard,
            )
        if diagnostic_source.is_file():
            _copy_file_atomically(diagnostic_source, diagnostic_target)
        self._commit_manifest(manifest.to_dict(), manifest.manifest_digest)
        return manifest

    def shard_path(self, shard: ControlShard) -> Path:
        path = (self.root / shard.path).resolve(strict=False)
        try:
            path.relative_to(self.root)
        except ValueError as error:
            raise DataInvariantError("control shard path escapes store root") from error
        return path

    def _write_shards(
        self,
        records: Iterable[_RecordT],
        *,
        shard_size: int,
        kind: str,
        shard_written: Callable[[int], None] | None = None,
        decision_attribute_types: Mapping[str, pa.DataType] | None = None,
    ) -> tuple[tuple[ControlShard, ...], dict[str, int]]:
        shards: list[ControlShard] = []
        counts = {"keep": 0, "drop": 0, "failed": 0, "records": 0, "referenced": 0}
        current: list[_RecordT] = []
        current_dataset: str | None = None
        current_source_task_id: str | None = None
        previous_key: tuple[str, int, str] | None = None
        new_positions = 0
        structured_bytes = 0

        def flush() -> None:
            nonlocal new_positions, structured_bytes
            if not current:
                return
            shard_index = len(shards)
            logical_id = f"part-{shard_index:08d}"
            if structured_bytes and decision_attribute_types:
                relative = Path("shards") / f"{logical_id}.parquet"
                payload = write_decision_payload(
                    cast(Sequence[DecisionRecord], current), decision_attribute_types
                )
            else:
                relative = Path("shards") / f"{logical_id}.jsonl"
                payload = b"".join(
                    canonical_json_bytes(record.to_dict()) + b"\n" for record in current
                )
            structured_bytes = 0
            _write_bytes_atomically(self.root / relative, payload)
            shards.append(
                ControlShard(
                    logical_shard_id=logical_id,
                    path=relative.as_posix(),
                    dataset_id=current[0].dataset_id,
                    row_count=len(current),
                    byte_count=len(payload),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    first_source_order=current[0].source_order,
                    last_source_order=current[-1].source_order,
                )
            )
            current.clear()
            if shard_written is not None:
                shard_written(new_positions)
                new_positions = 0

        for record in records:
            if kind == "decisions" and not isinstance(record, DecisionRecord):
                raise TypeError("decision records must contain DecisionRecord values")
            if kind == "pass2" and not isinstance(record, Pass2PlanRecord):
                raise TypeError("Pass2Plan records must contain Pass2PlanRecord values")
            if isinstance(record, Pass2PlanRecord) and record.decision_ref is not None:
                counts["referenced"] += 1
            key = (record.dataset_id, record.source_order, record.episode_uid)
            if previous_key is not None and key < previous_key:
                raise DataInvariantError("control records must be in canonical ascending order")
            source_task_changed = (
                isinstance(record, Pass2PlanRecord)
                and current_source_task_id is not None
                and record.source_task_id != current_source_task_id
            )
            reached_size_boundary = len(current) >= shard_size and (
                isinstance(record, DecisionRecord) or source_task_changed
            )
            item_bytes = 0
            if decision_attribute_types:
                for name, value in record.outputs.attributes:
                    if name in decision_attribute_types:
                        if not isinstance(value, str):
                            raise DataInvariantError(
                                "structured decision attribute must be canonical JSON"
                            )
                        item_bytes += len(value.encode("utf-8"))
            if current and (
                record.dataset_id != current_dataset
                or reached_size_boundary
                or structured_bytes + item_bytes > SHARD_TARGET_BYTES
            ):
                flush()
            if shard_written is not None and (previous_key is None or key[:2] != previous_key[:2]):
                # Duplicates are preserved for reconciliation, but are not new positions.
                new_positions += 1
            previous_key = key
            current_dataset = record.dataset_id
            current_source_task_id = (
                record.source_task_id if isinstance(record, Pass2PlanRecord) else None
            )
            current.append(record)
            structured_bytes += item_bytes
            counts["records"] += 1
            if isinstance(record, (DecisionRecord, Pass2PlanRecord)):
                counts[record.decision.value] += 1
        flush()
        return tuple(shards), counts

    def _commit_manifest(self, raw: Mapping[str, object], digest: str) -> None:
        manifest_path = self.root / _MANIFEST_FILENAME
        completion_path = self.root / _COMPLETION_FILENAME
        if completion_path.exists():
            existing = self._load_committed_manifest()
            if existing == dict(raw):
                return
            raise DataInvariantError(
                "committed control store contains a different manifest: "
                f"root={self.root}, "
                f"existing_manifest_digest={existing.get('manifest_digest')!r}, "
                f"requested_manifest_digest={raw.get('manifest_digest')!r}. Use the original "
                "request or a new empty control-store root."
            )
        _write_bytes_atomically(manifest_path, canonical_json_bytes(raw) + b"\n")
        completion = {"manifest_digest": digest, "schema_version": "1", "status": "committed"}
        _write_bytes_atomically(completion_path, canonical_json_bytes(completion) + b"\n")

    def _load_committed_manifest(self) -> dict[str, object]:
        manifest_path = self.root / _MANIFEST_FILENAME
        completion_path = self.root / _COMPLETION_FILENAME
        try:
            manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            completion_raw = json.loads(completion_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise DataInvariantError(f"control store is not committed: {self.root}") from error
        except (OSError, json.JSONDecodeError) as error:
            raise DataInvariantError(f"failed to load committed control store: {error}") from error
        if not isinstance(manifest_raw, dict) or not isinstance(completion_raw, dict):
            raise DataInvariantError("control manifest and completion must be JSON objects")
        expected_completion = {
            "manifest_digest": manifest_raw.get("manifest_digest"),
            "schema_version": "1",
            "status": "committed",
        }
        if completion_raw != expected_completion:
            raise DataInvariantError(
                "control completion does not match its manifest: "
                f"completion_path={completion_path}, manifest_path={manifest_path}, "
                f"stored_completion={completion_raw!r}, "
                f"expected_completion={expected_completion!r}"
            )
        return cast(dict[str, object], manifest_raw)

    @staticmethod
    @contextmanager
    def _open_parquet_shard(path: Path, shard: ControlShard) -> Iterator[BinaryIO]:
        try:
            with path.open("rb") as stream:
                identity = compute_stream_identity(stream)
                _validate_shard_stats(
                    path,
                    shard,
                    byte_count=identity.size_bytes,
                    digest=identity.sha256,
                    row_count=None,
                )
                stream.seek(0)
                yield stream
        except (ValueError, OSError) as error:
            raise DataInvariantError(f"failed to read control shard {path}: {error}") from error

    def _validate_shards(self, shards: tuple[ControlShard, ...]) -> None:
        for shard in shards:
            path = self.shard_path(shard)
            if path.suffix == ".parquet":
                with self._open_parquet_shard(path, shard) as stream:
                    # An empty selection authenticates format and footer row count
                    # without materializing any of the nested payload columns.
                    tuple(iter_decision_rows(stream, shard, row_indices=()))
                continue
            try:
                with path.open("rb") as stream:
                    digest = hashlib.sha256()
                    byte_count = 0
                    row_count = 0
                    for line in stream:
                        digest.update(line)
                        byte_count += len(line)
                        row_count += 1
            except OSError as error:
                raise DataInvariantError(f"failed to read control shard {path}: {error}") from error
            _validate_shard_stats(
                path,
                shard,
                byte_count=byte_count,
                row_count=row_count,
                digest=digest.hexdigest(),
            )

    def _iter_records(
        self,
        shards: tuple[ControlShard, ...],
        loader: Callable[[Mapping[str, object]], _LoadT],
    ) -> Iterator[_LoadT]:
        for shard in shards:
            path = self.shard_path(shard)
            try:
                with path.open("rb") as stream:
                    digest = hashlib.sha256()
                    byte_count = 0
                    row_count = 0
                    for line_number, line in enumerate(stream, start=1):
                        digest.update(line)
                        byte_count += len(line)
                        row_count += 1
                        try:
                            raw = json.loads(line)
                            if not isinstance(raw, dict):
                                raise ValueError("record must be a JSON object")
                            record = loader(cast(Mapping[str, object], raw))
                        except (
                            json.JSONDecodeError,
                            TypeError,
                            UnicodeDecodeError,
                            ValueError,
                        ) as error:
                            raise DataInvariantError(
                                f"invalid control record {path}:{line_number}: {error}"
                            ) from error
                        yield record
            except OSError as error:
                raise DataInvariantError(f"failed to read control shard {path}: {error}") from error
            _validate_shard_stats(
                path,
                shard,
                byte_count=byte_count,
                row_count=row_count,
                digest=digest.hexdigest(),
            )


def _write_bytes_atomically(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as f:
            temporary_path = Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _copy_file_atomically(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with (
            source.open("rb") as input_stream,
            tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                delete=False,
            ) as output_stream,
        ):
            temporary_path = Path(output_stream.name)
            while chunk := input_stream.read(1024 * 1024):
                output_stream.write(chunk)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _copy_validated_shard_atomically(
    source: Path,
    destination: Path,
    shard: ControlShard,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    digest = hashlib.sha256()
    byte_count = 0
    row_count = 0
    try:
        with (
            source.open("rb") as input_stream,
            tempfile.NamedTemporaryFile(
                dir=destination.parent,
                prefix=f".{destination.name}.",
                delete=False,
            ) as output_stream,
        ):
            temporary_path = Path(output_stream.name)
            for line in input_stream:
                digest.update(line)
                byte_count += len(line)
                row_count += 1
                output_stream.write(line)
            _validate_shard_stats(
                source,
                shard,
                byte_count=byte_count,
                row_count=row_count,
                digest=digest.hexdigest(),
            )
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.replace(temporary_path, destination)
    except OSError as error:
        raise DataInvariantError(f"failed to publish control shard {source}: {error}") from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_shard_stats(
    path: Path,
    shard: ControlShard,
    *,
    byte_count: int,
    row_count: int | None,
    digest: str,
) -> None:
    if byte_count != shard.byte_count:
        raise DataInvariantError(
            "control shard byte_count mismatch: "
            f"path={path}, expected_byte_count={shard.byte_count}, "
            f"actual_byte_count={byte_count}"
        )
    if digest != shard.sha256:
        raise DataInvariantError(
            "control shard digest mismatch: "
            f"path={path}, expected_sha256={shard.sha256!r}, actual_sha256={digest!r}"
        )
    if row_count is not None and row_count != shard.row_count:
        raise DataInvariantError(
            "control shard row_count mismatch: "
            f"path={path}, expected_row_count={shard.row_count}, "
            f"actual_row_count={row_count}"
        )


def _records_equal(first: Iterable[object], second: Iterable[object]) -> bool:
    sentinel = object()
    equal = True
    for left, right in zip_longest(first, second, fillvalue=sentinel):
        if left != right:
            equal = False
    return equal
