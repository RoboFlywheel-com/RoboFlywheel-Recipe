"""Driver-owned, strongly bound Task Parquet state for multi-pass recovery."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import EpisodeRef
from recipe.common.utils.filesystem import fsync_directory
from recipe.govern.pipeline.multipass.inline_provider import InlineEvidenceRecord
from recipe.govern.pipeline.multipass.models import canonical_json_bytes, digest_json

if TYPE_CHECKING:
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

TASK_STATE_SCHEMA_VERSION = "task-state/v3"


def task_state_identity(refs: Sequence[EpisodeRef]) -> str:
    """Bind one state file to the complete, original frozen Task refs."""
    return digest_json(
        {
            "episodes": [
                {
                    "episode_uid": ref.episode_uid,
                    "source_ref": ref.source_ref.to_plan_dict(),
                    "frame_count": ref.frame_count,
                    "task_names": list(ref.task_names),
                    "task_indices": list(ref.task_indices)
                    if ref.task_indices is not None
                    else None,
                }
                for ref in refs
            ]
        }
    )


@dataclass(frozen=True, slots=True)
class Pass1TaskPayload:
    """One bounded Worker result; only the Driver writes durable paths."""

    task_id: str
    dataset_id: str
    logical_shard_id: str
    attempt_id: str
    task_digest: str
    records: tuple[InlineEvidenceRecord, ...]
    states: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class TaskStateDescriptor:
    task_id: str
    task_digest: str
    run_id: str
    segment: str
    plan_digest: str
    path: str
    row_count: int
    size_bytes: int
    sha256: str
    schema_version: str = TASK_STATE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TaskStateDescriptor:
        expected = set(cls.__dataclass_fields__)
        if set(value) != expected:
            raise DataInvariantError("invalid Task state descriptor fields")
        try:
            result = cls(**value)
        except TypeError as error:
            raise DataInvariantError(f"invalid Task state descriptor: {error}") from error
        if result.schema_version != TASK_STATE_SCHEMA_VERSION:
            raise DataInvariantError("unsupported Task state schema; use a new multi-pass Run")
        for key in ("task_id", "task_digest", "run_id", "segment", "plan_digest", "path", "sha256"):
            if not isinstance(getattr(result, key), str) or not getattr(result, key):
                raise DataInvariantError(f"invalid Task state descriptor {key}")
        for key in ("row_count", "size_bytes"):
            item = getattr(result, key)
            if not isinstance(item, int) or isinstance(item, bool) or item <= 0:
                raise DataInvariantError(f"invalid Task state descriptor {key}")
        return result


@dataclass(frozen=True, slots=True)
class TaskStateColumnBatch:
    """Columnar rows held under the store's shared codec lease until consumed."""

    batch: Any
    workspace_bytes: int


class TaskStateStore:
    """Persist one logical Parquet per Task, keeping control data separate."""

    def __init__(
        self,
        root: str | Path,
        *,
        run_id: str,
        segment: str,
        plan_digest: str,
        storage: TaskStateStorage | None = None,
        dataset_id: str | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.run_id = run_id
        self.segment = segment
        self.plan_digest = plan_digest
        self.dataset_id = dataset_id
        if storage is None:
            from recipe.deployment.multipass import MultiPassStorageConfig
            from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage

            storage = TaskStateStorage(MultiPassStorageConfig(local_root=self.root))
        self.storage = storage
        if not all(isinstance(value, str) and value for value in (run_id, segment, plan_digest)):
            raise ValueError("Task state requires run, segment, and plan identities")
        storage.register_store(self)

    def _key(self, task_id: str) -> Path:
        name = hashlib.sha256(task_id.encode()).hexdigest()
        return Path("tasks") / name[:2] / name

    def descriptor(self, task_id: str) -> TaskStateDescriptor:
        path = self.root / self._key(task_id).with_suffix(".json")
        try:
            raw = json.loads(path.read_bytes())
            if not isinstance(raw, dict):
                raise ValueError("descriptor must be an object")
            result = TaskStateDescriptor.from_dict(raw)
        except (OSError, ValueError, TypeError) as error:
            raise DataInvariantError(
                f"cannot read committed Task state task_id={task_id}: {error}"
            ) from error
        if (result.task_id, result.run_id, result.segment, result.plan_digest) != (
            task_id,
            self.run_id,
            self.segment,
            self.plan_digest,
        ):
            raise DataInvariantError(f"Task state identity mismatch task_id={task_id}")
        if result.path != self._key(task_id).with_suffix(".parquet").as_posix():
            raise DataInvariantError(f"noncanonical Task state path task_id={task_id}")
        return result

    def write(
        self,
        task_id: str,
        *,
        task_digest: str,
        states: Sequence[dict[str, Any]],
        replace: bool = False,
    ) -> TaskStateDescriptor:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if not states:
            raise DataInvariantError("Task state cannot be empty")
        descriptor_path = self.root / self._key(task_id).with_suffix(".json")
        if descriptor_path.exists() and not replace:
            existing = self.descriptor(task_id)
            if existing.task_digest != task_digest or existing.row_count != len(states):
                raise DataInvariantError(f"conflicting committed Task state task_id={task_id}")
            for position, saved in self.iter_states(task_id, task_digest=task_digest):
                if saved != states[position]:
                    raise DataInvariantError(f"conflicting committed Task state task_id={task_id}")
            return existing
        identity = {
            "task_id": task_id,
            "task_digest": task_digest,
            "run_id": self.run_id,
            "segment": self.segment,
            "plan_digest": self.plan_digest,
            "schema_version": TASK_STATE_SCHEMA_VERSION,
        }
        schema = _state_schema().with_metadata(
            {b"recipe.task_state": canonical_json_bytes(identity)}
        )
        expected_fields = set(schema.names) - {
            "episode_position_in_task",
            "metadata_set_json",
            "metadata_delete",
            "source_media_json",
        } | {"metadata_patch", "source_media"}
        rows: list[dict[str, Any]] = []
        workspace = 0
        capacity = 0
        max_row_workspace = 0
        try:
            with self.storage.open_payload(self, task_id) as stream, ExitStack() as leases:
                with pq.ParquetWriter(
                    stream, schema, compression="zstd", store_schema=False, write_statistics=False
                ) as writer:
                    # Keep recovery bindings independent of the optional Arrow schema.
                    writer.add_key_value_metadata(schema.metadata or {})
                    for position, state in enumerate(states):
                        if set(state) != expected_fields or state.get("schema_version") != "2":
                            raise DataInvariantError("invalid Episode state fields or schema")
                        size = len(canonical_json_bytes(state))
                        required = state_workspace_bytes(size)
                        max_row_workspace = max(max_row_workspace, required)
                        if rows and workspace + required > capacity:
                            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                            rows.clear()
                            workspace = 0
                            leases.close()
                        if not rows:
                            capacity = leases.enter_context(
                                self.storage.workspace(
                                    required,
                                    self.dataset_id,
                                    preferred_bytes=required * (len(states) - position),
                                )
                            )
                        row = dict(state)
                        row["source_media_json"] = canonical_json_bytes(
                            row.pop("source_media")
                        ).decode()
                        patch = row.pop("metadata_patch")
                        row["metadata_set_json"] = canonical_json_bytes(patch["set"]).decode()
                        row["metadata_delete"] = list(patch["delete"])
                        row["episode_position_in_task"] = position
                        rows.append(row)
                        workspace += required
                    if rows:
                        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                        rows.clear()
                    writer.add_key_value_metadata(
                        {"recipe.task_state_max_workspace_bytes": str(max_row_workspace)}
                    )
                stream.close()
                descriptor = TaskStateDescriptor(
                    **{key: value for key, value in identity.items() if key != "schema_version"},
                    path=self._key(task_id).with_suffix(".parquet").as_posix(),
                    row_count=len(states),
                    size_bytes=stream.size_bytes,
                    sha256=stream.sha256,
                )
                stream.commit(descriptor)
        except (TypeError, ValueError, pa.ArrowException) as error:
            raise DataInvariantError(
                f"cannot encode Task state task_id={task_id}: {error}"
            ) from error
        _write_atomic(descriptor_path, canonical_json_bytes(descriptor.to_dict()))
        return descriptor

    def iter_states(
        self,
        task_id: str,
        *,
        task_digest: str | None = None,
        batch_rows: int | None = None,
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Validate and stream typed rows without materializing or copying a Task file."""
        for batch in self.iter_state_batches(
            task_id, task_digest=task_digest, batch_rows=batch_rows
        ):
            yield from batch
            del batch

    def iter_state_batches(
        self,
        task_id: str,
        *,
        task_digest: str | None = None,
        batch_rows: int | None = None,
    ) -> Iterator[tuple[tuple[int, dict[str, Any]], ...]]:
        """Keep each decoded batch inside its shared Run codec lease until consumed."""
        yield from self._iter_batches(task_id, task_digest=task_digest, batch_rows=batch_rows)

    def iter_terminal_states(
        self, task_id: str, *, task_digest: str | None = None, include_source_media: bool = False
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Project terminal flags and, when requested, the frozen media references."""
        for batch in self._iter_batches(
            task_id,
            task_digest=task_digest,
            terminal_only=True,
            include_source_media=include_source_media,
        ):
            yield from batch
            del batch

    def iter_column_batches(
        self, task_id: str, *, task_digest: str | None = None
    ) -> Iterator[TaskStateColumnBatch]:
        """Stream typed columns with full payload identity and position coverage checks."""
        yield from self._iter_batches(task_id, task_digest=task_digest, columnar=True)

    def _iter_batches(
        self,
        task_id: str,
        *,
        task_digest: str | None = None,
        batch_rows: int | None = None,
        terminal_only: bool = False,
        include_source_media: bool = False,
        columnar: bool = False,
    ) -> Iterator[Any]:
        import pyarrow.parquet as pq

        from recipe.govern.pipeline.multipass.state_storage import _verify_payload

        descriptor = self.descriptor(task_id)
        if task_digest is not None and descriptor.task_digest != task_digest:
            raise DataInvariantError(f"Task state frozen refs mismatch task_id={task_id}")
        count = batch_rows if batch_rows is not None else self.storage.config.read_batch_rows
        if count is not None and (type(count) is not int or count <= 0):
            raise ValueError("Task state batch_rows must be a positive integer")
        lease = self.storage.read_payload(self, descriptor)
        seen = bytearray((descriptor.row_count + 7) // 8)
        observed = 0
        try:
            with lease as path:
                _verify_payload(path, descriptor)
                parquet = pq.ParquetFile(path)
                raw_workspace = (parquet.metadata.metadata or {}).get(
                    b"recipe.task_state_max_workspace_bytes"
                )
                max_row_workspace = None if raw_workspace is None else int(raw_workspace)
                if max_row_workspace is None:
                    probe_seen = bytearray((descriptor.row_count + 7) // 8)
                    max_row_workspace = 0
                    with self.storage.workspace(1, self.dataset_id):
                        for probe in parquet.iter_batches(batch_size=1):
                            for _, row in self._decode_batch(probe, descriptor, probe_seen):
                                max_row_workspace = max(
                                    max_row_workspace,
                                    state_workspace_bytes(len(canonical_json_bytes(row))),
                                )
                            del probe, row
                if max_row_workspace <= 0:
                    raise DataInvariantError("invalid Task state codec metadata")
                for group_index in range(parquet.num_row_groups):
                    group = parquet.metadata.row_group(group_index)
                    if not group.num_rows:
                        continue
                    minimum = max_row_workspace
                    planned = group.num_rows if count is None else min(count, group.num_rows)
                    with self.storage.workspace(
                        minimum, self.dataset_id, preferred_bytes=minimum * planned
                    ) as capacity:
                        bounded = max(1, capacity // minimum)
                        group_count = bounded if count is None else min(count, bounded)
                        for batch in parquet.iter_batches(
                            batch_size=group_count,
                            row_groups=[group_index],
                            columns=(
                                [
                                    "episode_position_in_task",
                                    "activity",
                                    "skip_remaining_stage",
                                    "governance.list.element.outcome",
                                    *(["source_media_json"] if include_source_media else []),
                                ]
                                if terminal_only
                                else None
                            ),
                        ):
                            if columnar:
                                for position in batch.column(
                                    "episode_position_in_task"
                                ).to_pylist():
                                    self._mark_position(position, descriptor, seen)
                                if batch.nbytes > capacity:
                                    raise DataInvariantError(
                                        f"columnar Task state exceeds codec lease task_id={task_id}"
                                    )
                                observed += batch.num_rows
                                yield TaskStateColumnBatch(batch, capacity)
                                del batch
                                continue
                            decoded = tuple(
                                self._decode_batch(batch, descriptor, seen, terminal_only)
                            )
                            required = sum(
                                state_workspace_bytes(len(canonical_json_bytes(row)))
                                for _, row in decoded
                            )
                            if required > capacity:
                                raise DataInvariantError(
                                    f"decoded Task state exceeds codec lease task_id={task_id} "
                                    f"required_bytes={required} budget_bytes={capacity}"
                                )
                            observed += batch.num_rows
                            yield decoded
                            del decoded, batch

        except (OSError, KeyError, ValueError) as error:
            raise DataInvariantError(
                f"cannot read Task state task_id={task_id}: {error}"
            ) from error
        if observed != descriptor.row_count:
            raise DataInvariantError(f"incomplete Task state coverage task_id={task_id}")

    @staticmethod
    def _decode_batch(
        batch: Any,
        descriptor: TaskStateDescriptor,
        seen: bytearray,
        terminal_only: bool = False,
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        for row in batch.to_pylist():
            position = row.pop("episode_position_in_task")
            TaskStateStore._mark_position(position, descriptor, seen)
            if not terminal_only:
                decode_state_columns(row)
            elif "source_media_json" in row:
                row["source_media"] = json.loads(row.pop("source_media_json"))
            yield position, row

    @staticmethod
    def _mark_position(position: Any, descriptor: TaskStateDescriptor, seen: bytearray) -> None:
        if type(position) is not int or not 0 <= position < descriptor.row_count:
            raise DataInvariantError(f"invalid Task state position task_id={descriptor.task_id}")
        byte, bit = divmod(position, 8)
        if seen[byte] & (1 << bit):
            raise DataInvariantError(f"duplicate Task state position task_id={descriptor.task_id}")
        seen[byte] |= 1 << bit

    def load(self, task_id: str, *, task_digest: str | None = None) -> tuple[dict[str, Any], ...]:
        """Load one admitted Task in its original positions; scans use iter_states()."""
        descriptor = self.descriptor(task_id)
        states = dict(self.iter_states(task_id, task_digest=task_digest))
        return tuple(states[position] for position in range(descriptor.row_count))

    def _build_manifest(self) -> dict[str, Any]:
        """Compute descriptor identities without duplicating Episode keys."""
        digest = hashlib.sha256()
        task_count = row_count = size_bytes = 0
        for path in sorted(self.root.glob("tasks/*/*.json")):
            raw = json.loads(path.read_bytes())
            descriptor = self.descriptor(raw["task_id"])
            digest.update(canonical_json_bytes(descriptor.to_dict()) + b"\n")
            task_count += 1
            row_count += descriptor.row_count
            size_bytes += descriptor.size_bytes
        content = {
            "schema_version": TASK_STATE_SCHEMA_VERSION,
            "run_id": self.run_id,
            "segment": self.segment,
            "plan_digest": self.plan_digest,
            "task_count": task_count,
            "row_count": row_count,
            "size_bytes": size_bytes,
            "descriptors_digest": digest.hexdigest(),
        }
        return {**content, "manifest_digest": digest_json(content)}

    def commit(self) -> str:
        """Publish state completeness after every Task payload is durable."""
        manifest = self._build_manifest()
        _write_atomic(self.root / "manifest.json", canonical_json_bytes(manifest))
        return str(manifest["manifest_digest"])

    def manifest_digest(self) -> str:
        try:
            raw = json.loads((self.root / "manifest.json").read_bytes())
            digest = raw.pop("manifest_digest")
        except (OSError, ValueError, KeyError) as error:
            raise DataInvariantError(f"cannot read Task state manifest: {error}") from error
        if raw.get("schema_version") != TASK_STATE_SCHEMA_VERSION:
            raise DataInvariantError("unsupported Task state schema; use a new multi-pass Run")
        if digest_json(raw) != digest or any(
            raw.get(key) != value
            for key, value in (
                ("run_id", self.run_id),
                ("segment", self.segment),
                ("plan_digest", self.plan_digest),
            )
        ):
            raise DataInvariantError("Task state manifest identity mismatch")
        return cast(str, digest)

    def validate(self) -> str:
        expected = self.manifest_digest()
        for path in self.root.glob("tasks/*/*.json"):
            raw = json.loads(path.read_bytes())
            for _ in self.iter_states(raw["task_id"]):
                pass
        actual = str(self._build_manifest()["manifest_digest"])
        if actual != expected:
            raise DataInvariantError("Task state manifest does not cover committed descriptors")
        return actual


def validate_task_states(states: Sequence[dict[str, Any]]) -> None:
    """Validate serializability without imposing a total logical-Task size limit."""
    for state in states:
        canonical_json_bytes(state)


def state_workspace_bytes(encoded_bytes: int) -> int:
    """Charge row conversion copies using the existing result-processing factors."""
    return 4 * encoded_bytes + 6 * encoded_bytes


def decode_state_columns(row: dict[str, Any]) -> None:
    """Decode business JSON once, after the caller validates the row's position."""
    row["metadata_patch"] = {
        "set": json.loads(row.pop("metadata_set_json")),
        "delete": row.pop("metadata_delete"),
    }
    row["source_media"] = json.loads(row.pop("source_media_json"))


def _state_schema() -> Any:
    import pyarrow as pa

    string = pa.string()
    return pa.schema(
        [
            ("episode_position_in_task", pa.int64()),
            ("schema_version", string),
            ("source_media_json", string),
            ("activity", string),
            ("skip_remaining_stage", string),
            ("tags", pa.list_(string)),
            ("tag_records", pa.list_(pa.struct([("name", string), ("stage_name", string)]))),
            (
                "scores",
                pa.list_(
                    pa.struct(
                        [
                            ("name", string),
                            ("value", pa.float64()),
                            ("stage_name", string),
                            ("operator_name", string),
                        ]
                    )
                ),
            ),
            (
                "attributes",
                pa.list_(
                    pa.struct(
                        [
                            ("name", string),
                            ("stage_name", string),
                            ("value_type", string),
                            ("value_string", string),
                            ("value_int", pa.int64()),
                            ("value_float", pa.float64()),
                            ("value_bool", pa.bool_()),
                        ]
                    )
                ),
            ),
            (
                "governance",
                pa.list_(
                    pa.struct([("stage_name", string), ("outcome", string), ("message", string)])
                ),
            ),
            ("metadata_set_json", string),
            ("metadata_delete", pa.list_(string)),
        ]
    )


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
