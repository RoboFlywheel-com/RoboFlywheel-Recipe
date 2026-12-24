"""Immutable, typed Writer results and atomic Task-to-shard commits."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import lmdb

from recipe.common.checkpoint._paths import checkpoint_database_path, checkpoint_run_directory
from recipe.common.core.aggregation import AggregateEpisodeRecord
from recipe.common.core.dataset_outputs import DatasetOutputValue, EpisodePublicationResult
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import SourceRef
from recipe.common.utils.filesystem import fsync_directory
from recipe.common.utils.filesystem import sha256_file as _sha256_file
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding, FrozenTaskVerifier
from recipe.govern.governance.annotation.models import EpisodeDerivation
from recipe.govern.governance.descriptor import GovernanceSchemaDescriptor
from recipe.govern.governance.schema import GovernanceFileIdentity, GovernanceRow
from recipe.govern.stages.writers.governance import GovernanceTaskResult

_SHARDS_DB = b"result_shards"
_TASKS_DB = b"task_commits"
_BINDINGS_DB = b"dataset_bindings"
_SHARED_LAYOUT = b"shared-datasets/v1"
_SINGLE_LAYOUT = b"single-source/v1"
_SCHEMA_VERSION = "result-shard/v1"
DEFAULT_RESULT_SHARD_MAX_BYTES = 1024 * 1024 * 1024
MAX_RESULT_SHARD_COMMIT_BATCH = 16
_EMPTY_MAPPING_KEY = "__roboflywheel_empty_mapping__"
_LOGGER = logging.getLogger(__name__)


class TaskReplayError(DataInvariantError):
    """A readable, committed Task needs recomputation; missing files stay fatal."""

    def __init__(self, task_id: str, message: str) -> None:
        self.task_id = task_id
        super().__init__(task_id, message)

    def __str__(self) -> str:
        return f"checkpoint Task replay failed task_id={self.task_id}: {self.args[1]}"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _arrow_value(value: Any, *, shared_values: Mapping[int, Any] | None = None) -> Any:
    if isinstance(value, dict):
        if shared_values is not None and id(value) in shared_values:
            return shared_values[id(value)]
        if not value:
            return {_EMPTY_MAPPING_KEY: True}
        if _EMPTY_MAPPING_KEY in value:
            raise DataInvariantError("result value contains reserved Arrow mapping key")
        return {key: _arrow_value(item, shared_values=shared_values) for key, item in value.items()}
    if isinstance(value, list):
        return [_arrow_value(item, shared_values=shared_values) for item in value]
    return value


class _ResultRowEncoder:
    """Reuse immutable row context only inside one owned result serialization."""

    def __init__(self) -> None:
        self._contexts: dict[tuple[int, int], dict[str, object]] = {}

    def encode(self, row: GovernanceRow) -> dict[str, object]:
        key = id(row.identity), id(row.schema_descriptor)
        context = self._contexts.get(key)
        if context is None:
            context = {
                "identity": row.identity.to_dict(),
                "governance_schema": row.schema_descriptor.to_dict(),
            }
            self._contexts[key] = context
        return {**context, **row.to_file_dict()}

    def compute_arrow_contexts(self) -> dict[int, Any]:
        return {
            id(value): _arrow_value(value)
            for context in self._contexts.values()
            for value in context.values()
        }


def _encode_frozen_source(source: SourceRef) -> str | None:
    # Public lineage omits source versions; internal replay still checks the frozen Task.
    if (
        source.data_version is None
        and source.data_sha256 is None
        and source.data_size_bytes is None
        and not source.media_refs
    ):
        return None
    return _canonical_bytes(
        {
            "data_version": source.data_version,
            "data_sha256": source.data_sha256,
            "data_size_bytes": source.data_size_bytes,
            "media_refs": source.media_refs,
        }
    ).decode("utf-8")


def _decoded_arrow_value(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get(_EMPTY_MAPPING_KEY) is True:
            return {}
        return {
            key: _decoded_arrow_value(item)
            for key, item in value.items()
            if key != _EMPTY_MAPPING_KEY
        }
    if isinstance(value, list):
        return [_decoded_arrow_value(item) for item in value]
    return value


def _encode_dynamic_fields(record: dict[str, object]) -> dict[str, object]:
    """Keep arbitrary user JSON values out of Arrow's fixed struct inference."""

    outputs = record["dataset_outputs"]
    assert isinstance(outputs, list)
    for output in outputs:
        if "value" in output:
            output["value_json"] = _canonical_bytes(output.pop("value")).decode("utf-8")
        if "fallback" in output:
            output["fallback_json"] = _canonical_bytes(output.pop("fallback")).decode("utf-8")
    aggregate = record["aggregate_episode"]
    if aggregate is not None:
        assert isinstance(aggregate, dict)
        for name in ("operator_results", "source_to_episode_fields"):
            aggregate[f"{name}_json"] = _canonical_bytes(aggregate.pop(name)).decode("utf-8")
    derivations = record["derivations"]
    assert isinstance(derivations, list)
    for derivation in derivations:
        for child in derivation["result"]["children"]:
            for name in ("field_patch", "metadata_patch", "media_patch"):
                child[f"{name}_json"] = _canonical_bytes(child.pop(name)).decode("utf-8")
    return record


def _decode_dynamic_fields(record: dict[str, Any]) -> dict[str, Any]:
    for output in record["dataset_outputs"]:
        for name in ("value", "fallback"):
            encoded = output.pop(f"{name}_json", None)
            if encoded is not None:
                output[name] = json.loads(encoded)
    aggregate = record["aggregate_episode"]
    if aggregate is not None:
        for name in ("operator_results", "source_to_episode_fields"):
            aggregate[name] = json.loads(aggregate.pop(f"{name}_json"))
    for derivation in record["derivations"]:
        for child in derivation["result"]["children"]:
            for name in ("field_patch", "metadata_patch", "media_patch"):
                child[name] = json.loads(child.pop(f"{name}_json"))
    return record


class _ResultRowDecoder:
    """Reuse only the last validated immutable context inside one shard read."""

    def __init__(self) -> None:
        self._identity_key: bytes | None = None
        self._identity: GovernanceFileIdentity | None = None
        self._schema_key: bytes | None = None
        self._schema: GovernanceSchemaDescriptor | None = None

    def decode(self, record: dict[str, Any]) -> tuple[dict[str, Any], GovernanceRow]:
        governance = record.pop("governance")
        identity_raw = governance.pop("identity")
        schema_raw = governance.pop("governance_schema")
        identity, schema = self._decode_context(identity_raw, schema_raw)
        return self._decode_fields(record, governance, identity, schema)

    def _decode_context(
        self, identity_raw: Any, schema_raw: Any
    ) -> tuple[GovernanceFileIdentity, GovernanceSchemaDescriptor]:
        # Compare complete values, not a claimed digest or Python equality
        # (which conflates bool and int). Changed context must be validated.
        identity_key = _canonical_bytes(identity_raw)
        identity = self._identity if identity_key == self._identity_key else None
        if identity is None:
            identity = GovernanceFileIdentity.from_dict(_decoded_arrow_value(identity_raw))
            if len(identity_key) <= 1024 * 1024:
                self._identity_key, self._identity = identity_key, identity
        schema_key = _canonical_bytes(schema_raw)
        schema = self._schema if schema_key == self._schema_key else None
        if schema is None:
            schema = GovernanceSchemaDescriptor.from_dict(_decoded_arrow_value(schema_raw))
            if len(schema_key) <= 1024 * 1024:
                self._schema_key, self._schema = schema_key, schema
        return identity, schema

    @staticmethod
    def _decode_fields(
        record: dict[str, Any],
        governance: dict[str, Any],
        identity: GovernanceFileIdentity,
        schema: GovernanceSchemaDescriptor,
    ) -> tuple[dict[str, Any], GovernanceRow]:
        frozen = record.pop("frozen_source_json", None)
        row = GovernanceRow.from_file_dict(
            _decoded_arrow_value(governance), identity=identity, schema_descriptor=schema
        )
        if frozen is not None:
            try:
                raw = json.loads(frozen)
                if (
                    not isinstance(raw, dict)
                    or set(raw) != {"data_version", "data_sha256", "data_size_bytes", "media_refs"}
                    or not isinstance(raw["media_refs"], list)
                ):
                    raise ValueError("invalid frozen source fields")
                source = SourceRef(
                    **row.source_ref.lineage_dict(),  # type: ignore[arg-type]
                    data_version=raw["data_version"],
                    data_size_bytes=raw["data_size_bytes"],
                    data_sha256=raw["data_sha256"],
                    media_refs=tuple(tuple(item) for item in raw["media_refs"]),
                )
                row = replace(row, source_ref=source)
            except (ValueError, TypeError, KeyError) as error:
                raise DataInvariantError(
                    "result shard has invalid frozen source identity"
                ) from error
        return _decode_dynamic_fields(_decoded_arrow_value(record)), row

    def decode_batch(self, batch: Any) -> Iterator[tuple[dict[str, Any], GovernanceRow]]:
        import pyarrow as pa

        if not len(batch):
            return
        governance = batch.column("governance")
        contexts = [governance.field(name) for name in ("identity", "governance_schema")]
        # Equality covers every typed Arrow value before sharing context. Keep
        # varying or nullable context on the ordinary per-row validation path.
        if governance.null_count or any(
            not values[0].is_valid or not values.equals(pa.repeat(values[0], len(values)))
            for values in contexts
        ):
            for record in batch.to_pylist():
                yield self.decode(record)
            return
        identity, schema = self._decode_context(*(values[0].as_py() for values in contexts))
        fields = [
            field
            for field in governance.type
            if field.name not in {"identity", "governance_schema"}
        ]
        values = pa.StructArray.from_arrays(
            [governance.field(field.name) for field in fields], fields=fields
        )
        index = batch.schema.get_field_index("governance")
        narrow = batch.set_column(index, "governance", values)
        for record in narrow.to_pylist():
            yield self._decode_fields(record, record.pop("governance"), identity, schema)


@dataclass(frozen=True, slots=True)
class TaskResultIdentity:
    task_id: str
    digest: str
    episode_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "digest": self.digest,
            "episode_count": self.episode_count,
        }


def encode_task_result_identity(result: GovernanceTaskResult) -> tuple[TaskResultIdentity, int]:
    encoder = _ResultRowEncoder()
    payload = result._to_dict(encoder.encode)
    shared = {
        id(value): _canonical_bytes(value)
        for context in encoder._contexts.values()
        for value in context.values()
    }

    def parts(mapping: Mapping[str, Any], *, rows: bool = False) -> Iterator[bytes]:
        # Preserve the exact v1 canonical byte stream while encoding immutable
        # contexts once. Ordinary contiguous fields still use the JSON encoder.
        yield b"{"
        normal: dict[str, Any] = {}
        emitted = False
        for key in sorted(mapping):
            value = mapping[key]
            if not (rows and key == "rows") and id(value) not in shared:
                normal[key] = value
                continue
            if normal:
                if emitted:
                    yield b","
                yield _canonical_bytes(normal)[1:-1]
                emitted = True
                normal = {}
            if emitted:
                yield b","
            yield _canonical_bytes(key) + b":"
            if rows and key == "rows":
                yield b"["
                for index, row in enumerate(value):
                    if index:
                        yield b","
                    yield from parts(row)
                yield b"]"
            else:
                yield shared[id(value)]
            emitted = True
        if normal:
            if emitted:
                yield b","
            yield _canonical_bytes(normal)[1:-1]
        yield b"}"

    digest = hashlib.sha256()
    size = 0
    for chunk in parts(payload, rows=True):
        digest.update(chunk)
        size += len(chunk)
    return TaskResultIdentity(result.task_id, digest.hexdigest(), len(result.rows)), size


@dataclass(frozen=True, slots=True)
class DatasetCoverage:
    dataset_id: str
    ranges: tuple[tuple[int, int], ...]
    episode_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "ranges": [list(item) for item in self.ranges],
            "episode_count": self.episode_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetCoverage:
        if set(raw) != {"dataset_id", "ranges", "episode_count"}:
            raise DataInvariantError("result shard Dataset coverage fields differ")
        ranges = raw["ranges"]
        if not isinstance(ranges, list) or any(
            not isinstance(item, list)
            or len(item) != 2
            or any(not isinstance(value, int) or isinstance(value, bool) for value in item)
            for item in ranges
        ):
            raise DataInvariantError("result shard Dataset ranges are invalid")
        coverage = cls(
            raw["dataset_id"],
            tuple((item[0], item[1]) for item in ranges),
            raw["episode_count"],
        )
        coverage.validate()
        return coverage

    def validate(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise DataInvariantError("result shard Dataset identity is invalid")
        if not isinstance(self.episode_count, int) or isinstance(self.episode_count, bool):
            raise DataInvariantError("result shard Dataset episode count is invalid")
        previous_end = -2
        count = 0
        for start, end in self.ranges:
            if start < 0 or end < start or start <= previous_end + 1:
                raise DataInvariantError("result shard Dataset ranges overlap or are not compact")
            count += end - start + 1
            previous_end = end
        if not self.ranges or count != self.episode_count:
            raise DataInvariantError("result shard Dataset coverage count differs")


@dataclass(frozen=True, slots=True)
class ResultShardDescriptor:
    run_id: str
    plan_fingerprint: str
    source_fingerprint: str
    shard_id: str
    relative_path: str
    size_bytes: int
    tasks: tuple[TaskResultIdentity, ...]
    coverage: tuple[DatasetCoverage, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "run_id": self.run_id,
            "plan_fingerprint": self.plan_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "shard_id": self.shard_id,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "tasks": [task.to_dict() for task in self.tasks],
            "coverage": [item.to_dict() for item in self.coverage],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResultShardDescriptor:
        if raw.get("schema_version") != _SCHEMA_VERSION:
            raise DataInvariantError("result shard protocol version differs")
        expected = {
            "schema_version",
            "run_id",
            "plan_fingerprint",
            "source_fingerprint",
            "shard_id",
            "relative_path",
            "size_bytes",
            "tasks",
            "coverage",
        }
        if set(raw) != expected:
            raise DataInvariantError("result shard descriptor fields differ")
        tasks_raw = raw.get("tasks")
        if not isinstance(tasks_raw, list) or not tasks_raw:
            raise DataInvariantError("result shard has no complete Tasks")
        coverage_raw = raw.get("coverage")
        if (
            not isinstance(coverage_raw, list)
            or not coverage_raw
            or any(not isinstance(item, dict) for item in coverage_raw)
        ):
            raise DataInvariantError("result shard Dataset coverage is invalid")
        tasks = []
        for task in tasks_raw:
            if (
                not isinstance(task, dict)
                or set(task) != {"task_id", "digest", "episode_count"}
                or not isinstance(task["task_id"], str)
                or not isinstance(task["digest"], str)
                or not isinstance(task["episode_count"], int)
                or isinstance(task["episode_count"], bool)
            ):
                raise DataInvariantError("result shard Task descriptor is invalid")
            tasks.append(TaskResultIdentity(task["task_id"], task["digest"], task["episode_count"]))
        for name in (
            "run_id",
            "plan_fingerprint",
            "source_fingerprint",
            "shard_id",
            "relative_path",
        ):
            if not isinstance(raw[name], str):
                raise DataInvariantError(f"result shard {name} is invalid")
        if not isinstance(raw["size_bytes"], int) or isinstance(raw["size_bytes"], bool):
            raise DataInvariantError("result shard size is invalid")
        descriptor = cls(
            run_id=raw["run_id"],
            plan_fingerprint=raw["plan_fingerprint"],
            source_fingerprint=raw["source_fingerprint"],
            shard_id=raw["shard_id"],
            relative_path=raw["relative_path"],
            size_bytes=raw["size_bytes"],
            tasks=tuple(tasks),
            coverage=tuple(DatasetCoverage.from_dict(item) for item in coverage_raw),
        )
        descriptor.validate()
        return descriptor

    def validate(self) -> None:
        if not self.run_id or not all(
            len(value) == 64 and all(char in "0123456789abcdef" for char in value)
            for value in (self.plan_fingerprint, self.source_fingerprint, self.shard_id)
        ):
            raise DataInvariantError("result shard identity is invalid")
        if self.relative_path != f"results/{self.shard_id}.parquet" or self.size_bytes <= 0:
            raise DataInvariantError("result shard path or size is invalid")
        task_ids = [task.task_id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)) or any(
            not task.task_id
            or task.episode_count <= 0
            or len(task.digest) != 64
            or any(char not in "0123456789abcdef" for char in task.digest)
            for task in self.tasks
        ):
            raise DataInvariantError("result shard Task coverage is invalid")
        dataset_ids = [item.dataset_id for item in self.coverage]
        if len(dataset_ids) != len(set(dataset_ids)) or dataset_ids != sorted(dataset_ids):
            raise DataInvariantError("result shard Dataset coverage order or identity differs")
        for item in self.coverage:
            item.validate()
        if sum(item.episode_count for item in self.coverage) != sum(
            task.episode_count for task in self.tasks
        ):
            raise DataInvariantError("result shard Task and Dataset coverage counts differ")


@dataclass(slots=True)
class _TaskRows:
    dataset_uri: str
    rows: list[GovernanceRow]
    derivations: list[EpisodeDerivation]
    dataset_outputs: list[tuple[str, tuple[DatasetOutputValue, ...]]]
    aggregate_episodes: list[AggregateEpisodeRecord]
    publication_results: list[EpisodePublicationResult]


def _result_shard_table(
    results: Sequence[GovernanceTaskResult],
    task_identities: Sequence[TaskResultIdentity] | None,
) -> tuple[Any, tuple[TaskResultIdentity, ...], tuple[DatasetCoverage, ...], float]:
    if not results:
        raise ValueError("result shard requires at least one Task")
    import pyarrow as pa

    task_ids = [result.task_id for result in results]
    if len(task_ids) != len(set(task_ids)):
        raise DataInvariantError("result shard contains duplicate Task IDs")
    rows: list[dict[str, object]] = []
    row_encoder = _ResultRowEncoder()
    identities = []
    if task_identities is not None and len(task_identities) != len(results):
        raise DataInvariantError("result shard Task identities differ from results")
    coverage_orders: dict[str, set[int]] = {}
    episode_uids: set[str] = set()
    for index, result in enumerate(results):
        derivations: dict[str, list[dict[str, object]]] = {}
        for item in result.derivations:
            derivations.setdefault(item.parent_episode_uid, []).append(item.to_dict())
        outputs = {
            uid: [item.to_dict() for item in values] for uid, values in result.dataset_outputs
        }
        aggregates = {item.episode_uid: item.to_dict() for item in result.aggregate_episodes}
        publications = {item.episode_uid: item.to_dict() for item in result.publication_results}
        identity = (
            encode_task_result_identity(result)[0]
            if task_identities is None
            else task_identities[index]
        )
        if identity.task_id != result.task_id or identity.episode_count != len(result.rows):
            raise DataInvariantError("result shard Task identity differs from result")
        identities.append(identity)
        for row in result.rows:
            if row.episode_uid in episode_uids:
                raise DataInvariantError("result shard contains duplicate Episode UIDs")
            episode_uids.add(row.episode_uid)
            orders = coverage_orders.setdefault(row.identity.dataset_id, set())
            if row.source_ref.source_order in orders:
                raise DataInvariantError("result shard contains duplicate Dataset source_order")
            orders.add(row.source_ref.source_order)
            rows.append(
                _encode_dynamic_fields(
                    {
                        "dataset_id": row.identity.dataset_id,
                        "dataset_uri": result.dataset_uri,
                        "task_id": result.task_id,
                        "episode_uid": row.episode_uid,
                        "source_order": row.source_ref.source_order,
                        "governance": row_encoder.encode(row),
                        "frozen_source_json": _encode_frozen_source(row.source_ref),
                        "derivations": derivations.get(row.episode_uid, []),
                        "dataset_outputs": outputs.get(row.episode_uid, []),
                        "aggregate_episode": aggregates.get(row.episode_uid),
                        "publication_result_json": (
                            None
                            if row.episode_uid not in publications
                            else _canonical_bytes(publications[row.episode_uid]).decode("utf-8")
                        ),
                    }
                )
            )
    coverage = tuple(
        DatasetCoverage(dataset_id, _compact_ranges(sorted(orders)), len(orders))
        for dataset_id, orders in sorted(coverage_orders.items())
    )
    rows_built = time.monotonic()
    table = pa.Table.from_pylist(
        _arrow_value(rows, shared_values=row_encoder.compute_arrow_contexts())
    )
    return table, tuple(identities), coverage, rows_built


def _write_result_parquet(
    target: Any, table: Any, identities: Sequence[TaskResultIdentity]
) -> None:
    import pyarrow.parquet as pq

    with pq.ParquetWriter(target, table.schema, compression="zstd", use_dictionary=True) as writer:
        offset = 0
        for task in identities:
            writer.write_table(
                table.slice(offset, task.episode_count), row_group_size=task.episode_count
            )
            offset += task.episode_count


class _BoundedResultBuffer(io.BytesIO):
    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self.max_bytes = max_bytes

    def write(self, data: Any) -> int:
        if self.tell() + len(data) > self.max_bytes:
            raise DataInvariantError("encoded result shard exceeds memory buffer budget")
        return super().write(data)


def encode_result_shard(
    results: Sequence[GovernanceTaskResult],
    *,
    run_id: str,
    plan_fingerprint: str,
    source_fingerprint: str,
    max_bytes: int,
    task_identities: Sequence[TaskResultIdentity] | None = None,
) -> tuple[ResultShardDescriptor, bytes]:
    """Encode the existing v1 bytes without creating Worker filesystem state."""
    if not 0 < max_bytes <= DEFAULT_RESULT_SHARD_MAX_BYTES:
        raise ValueError("invalid result shard memory buffer budget")
    table, identities, coverage, _ = _result_shard_table(results, task_identities)
    with _BoundedResultBuffer(max_bytes) as buffer:
        _write_result_parquet(buffer, table, identities)
        payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    descriptor = ResultShardDescriptor(
        run_id,
        plan_fingerprint,
        source_fingerprint,
        digest,
        f"results/{digest}.parquet",
        len(payload),
        identities,
        coverage,
    )
    descriptor.validate()
    return descriptor, payload


class ResultShardFiles:
    """Write and validate one immutable Parquet shard of complete Task results."""

    def __init__(self, checkpoint_path: str | Path, *, run_id: str) -> None:
        self.root = checkpoint_run_directory(checkpoint_path, run_id=run_id)
        self.run_id = run_id
        self._validated_files: dict[str, tuple[int, int, int, int]] = {}
        # Consecutive Tasks can share a shard; retain only its latest identity
        # by default so Driver metadata stays constant as the Run grows.
        self._validation_cache_limit = 1

    def write(
        self,
        results: Sequence[GovernanceTaskResult],
        *,
        plan_fingerprint: str,
        source_fingerprint: str,
        task_identities: Sequence[TaskResultIdentity] | None = None,
    ) -> ResultShardDescriptor:
        started = time.monotonic()
        table, identities, coverage, rows_built = _result_shard_table(results, task_identities)
        arrow_built = time.monotonic()
        directory = self.root / "results"
        temporary_directory = directory / ".tmp"
        temporary_directory.mkdir(parents=True, exist_ok=True)
        fd, temporary_name = tempfile.mkstemp(
            prefix="shard-", suffix=".parquet", dir=temporary_directory
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            _write_result_parquet(temporary, table, identities)
            parquet_written = time.monotonic()
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            size_bytes = temporary.stat().st_size
            digest = _sha256_file(temporary)
            file_hashed = time.monotonic()
            destination = directory / f"{digest}.parquet"
            if destination.exists():
                if destination.stat().st_size != size_bytes or _sha256_file(destination) != digest:
                    # The newly encoded bytes already prove this exact content-addressed identity.
                    os.replace(temporary, destination)
                    fsync_directory(directory)
                else:
                    temporary.unlink()
            else:
                os.replace(temporary, destination)
                fsync_directory(directory)
            descriptor = ResultShardDescriptor(
                self.run_id,
                plan_fingerprint,
                source_fingerprint,
                digest,
                f"results/{digest}.parquet",
                size_bytes,
                tuple(identities),
                coverage,
            )
            descriptor.validate()
            self.validate(descriptor)
            _LOGGER.info(
                "result shard write run_id=%s shard_id=%s tasks=%d rows=%d bytes=%d "
                "rows_seconds=%.3f arrow_seconds=%.3f parquet_seconds=%.3f "
                "hash_seconds=%.3f finalize_seconds=%.3f",
                self.run_id,
                digest,
                len(results),
                table.num_rows,
                size_bytes,
                rows_built - started,
                arrow_built - rows_built,
                parquet_written - arrow_built,
                file_hashed - parquet_written,
                time.monotonic() - file_hashed,
                extra={"event": "checkpoint.result_shard_write", "component": "checkpoint"},
            )
            return descriptor
        finally:
            temporary.unlink(missing_ok=True)

    def import_blocks(self, descriptor: ResultShardDescriptor, blocks: Iterable[bytes]) -> None:
        """Install encoded content only after length and SHA verification; no commit."""
        descriptor.validate()
        if descriptor.run_id != self.run_id:
            raise DataInvariantError("result shard Run identity differs")
        destination = self.root / descriptor.relative_path
        temporary_directory = self.root / "results" / ".tmp"
        temporary_directory.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix="transfer-", dir=temporary_directory)
        temporary = Path(name)
        size = 0
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as stream:
                for block in blocks:
                    if not isinstance(block, bytes) or not block:
                        raise DataInvariantError("invalid result shard transfer block")
                    size += len(block)
                    if size > descriptor.size_bytes:
                        raise DataInvariantError("result shard transfer exceeds declared length")
                    digest.update(block)
                    stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
            if size != descriptor.size_bytes or digest.hexdigest() != descriptor.shard_id:
                raise DataInvariantError("result shard transfer size or SHA-256 differs")
            replace_existing = not destination.exists()
            if not replace_existing:
                try:
                    self.validate(descriptor)
                except DataInvariantError:
                    replace_existing = True
            if replace_existing:
                os.replace(temporary, destination)
                fsync_directory(destination.parent)
            self.validate(descriptor)
        finally:
            temporary.unlink(missing_ok=True)

    def estimate_task_workspace(self, descriptor: ResultShardDescriptor, task_id: str) -> int:
        """Conservative replay lease from the selected row group, before wide decode."""
        import pyarrow.parquet as pq

        self.validate(descriptor)
        matches = [i for i, task in enumerate(descriptor.tasks) if task.task_id == task_id]
        if len(matches) != 1:
            raise DataInvariantError("result shard lacks requested Task")
        parquet = pq.ParquetFile(self.root / descriptor.relative_path)
        if parquet.num_row_groups != len(descriptor.tasks):
            raise DataInvariantError("result shard row groups differ from committed Tasks")
        index = matches[0]
        group = parquet.metadata.row_group(index)
        if group.num_rows != descriptor.tasks[index].episode_count:
            raise DataInvariantError("result shard Task row count differs")
        # Footer sizes describe dictionary-encoded pages, not the repeated values
        # materialized by Arrow and Python. Scan bounded row batches before wide
        # Python decoding; this remains an estimate, not an RSS hard limit.
        expanded_bytes = 0
        for batch in parquet.iter_batches(batch_size=32, row_groups=[index]):
            expanded_bytes += batch.nbytes
        return max(65536, expanded_bytes * 32 + int(group.num_rows) * 65536)

    def validate(self, descriptor: ResultShardDescriptor) -> None:
        descriptor.validate()
        if descriptor.run_id != self.run_id:
            raise DataInvariantError("result shard Run identity differs")
        path = self.root / descriptor.relative_path
        if not path.is_file():
            raise FileNotFoundError(f"required checkpoint result shard is missing: {path}")
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        if stat.st_size != descriptor.size_bytes:
            raise DataInvariantError("committed result shard is missing or has a different size")
        if self._validated_files.get(descriptor.shard_id) == identity:
            return
        if _sha256_file(path) != descriptor.shard_id:
            raise DataInvariantError("committed result shard SHA-256 differs")
        if self._validation_cache_limit:
            while len(self._validated_files) >= self._validation_cache_limit:
                self._validated_files.pop(next(iter(self._validated_files)))
            self._validated_files[descriptor.shard_id] = identity

    def set_validation_cache_limit(self, max_entries: int) -> None:
        """Resize the identity cache; zero disables it, and the default retains one shard."""
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("validation cache limit must be a non-negative integer")
        self._validation_cache_limit = max_entries
        while len(self._validated_files) > max_entries:
            self._validated_files.pop(next(iter(self._validated_files)))

    def iter_results(
        self, descriptor: ResultShardDescriptor, *, task_id: str | None = None
    ) -> Iterator[GovernanceTaskResult]:
        import pyarrow.parquet as pq

        self.validate(descriptor)
        path = self.root / descriptor.relative_path
        by_task: dict[str, _TaskRows] = {}
        coverage_orders: dict[str, set[int]] = {}
        row_decoder = _ResultRowDecoder()
        parquet = pq.ParquetFile(path)
        if parquet.num_row_groups != len(descriptor.tasks):
            raise DataInvariantError("result shard row groups differ from committed Tasks")
        if task_id is None:
            selected_tasks = descriptor.tasks
            row_groups = list(range(len(descriptor.tasks)))
        else:
            selected = [
                index for index, task in enumerate(descriptor.tasks) if task.task_id == task_id
            ]
            if len(selected) != 1:
                raise DataInvariantError("result shard lacks requested Task")
            selected_tasks = (descriptor.tasks[selected[0]],)
            row_groups = selected
        for batch in parquet.iter_batches(batch_size=1024, row_groups=row_groups):
            for record, row in row_decoder.decode_batch(batch):
                orders = coverage_orders.setdefault(record["dataset_id"], set())
                if record["source_order"] in orders:
                    raise DataInvariantError("result shard contains duplicate Dataset source_order")
                orders.add(record["source_order"])
                record_task_id = record["task_id"]
                grouped = by_task.setdefault(
                    record_task_id,
                    _TaskRows(record["dataset_uri"], [], [], [], [], []),
                )
                grouped.rows.append(row)
                grouped.derivations.extend(
                    EpisodeDerivation.from_dict(item) for item in record["derivations"]
                )
                if record["dataset_outputs"]:
                    grouped.dataset_outputs.append(
                        (
                            record["episode_uid"],
                            tuple(
                                DatasetOutputValue.from_dict(item)
                                for item in record["dataset_outputs"]
                            ),
                        )
                    )
                if record["aggregate_episode"] is not None:
                    grouped.aggregate_episodes.append(
                        AggregateEpisodeRecord.from_dict(record["aggregate_episode"])
                    )
                publication_json = record.get("publication_result_json")
                if publication_json is not None:
                    grouped.publication_results.append(
                        EpisodePublicationResult.from_dict(json.loads(publication_json))
                    )
        actual_coverage = tuple(
            DatasetCoverage(dataset_id, _compact_ranges(sorted(orders)), len(orders))
            for dataset_id, orders in sorted(coverage_orders.items())
        )
        if task_id is None and actual_coverage != descriptor.coverage:
            raise DataInvariantError("result shard Dataset coverage differs from descriptor")
        for task in selected_tasks:
            if task.task_id not in by_task:
                raise DataInvariantError("result shard is missing a committed Task")
            grouped = by_task.pop(task.task_id)
            result = GovernanceTaskResult(
                dataset_uri=grouped.dataset_uri,
                task_id=task.task_id,
                rows=tuple(grouped.rows),
                derivations=tuple(grouped.derivations),
                dataset_outputs=tuple(grouped.dataset_outputs),
                aggregate_episodes=tuple(grouped.aggregate_episodes),
                publication_results=tuple(grouped.publication_results),
            )
            if (
                len(result.rows) != task.episode_count
                or encode_task_result_identity(result)[0].digest != task.digest
            ):
                raise DataInvariantError("result shard Task digest or coverage differs")
            yield result
        if by_task:
            raise DataInvariantError("result shard contains uncommitted Tasks")


def _compact_ranges(orders: Sequence[int]) -> tuple[tuple[int, int], ...]:
    if not orders:
        return ()
    ranges: list[tuple[int, int]] = []
    start = end = orders[0]
    for order in orders[1:]:
        if order == end + 1:
            end = order
        else:
            ranges.append((start, end))
            start = end = order
    ranges.append((start, end))
    return tuple(ranges)


class ResultShardCommitStore:
    """Single-writer LMDB index; file durability precedes each atomic commit."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        run_id: str,
        plan_fingerprint: str,
        source_fingerprint: str,
        map_size: int,
        shared_datasets: bool = False,
    ) -> None:
        if type(shared_datasets) is not bool:
            raise ValueError("shared_datasets must be a boolean")
        self.shared_datasets = shared_datasets
        self._frozen_tasks = FrozenTaskVerifier()
        self.files = ResultShardFiles(checkpoint_path, run_id=run_id)
        self.plan_fingerprint = plan_fingerprint
        self.source_fingerprint = source_fingerprint
        self.path = checkpoint_database_path(checkpoint_path, run_id=run_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        initialized = self.path.with_name(f"{self.path.name}.initialized")
        if not self.path.is_file() and (initialized.exists() or Path(f"{self.path}-lock").exists()):
            raise FileNotFoundError(
                f"required Task commit database is missing: run_id={run_id} path={self.path}"
            )
        self._environment = lmdb.open(
            str(self.path), subdir=False, lock=True, max_dbs=3, map_size=map_size, sync=True
        )
        try:
            self._shards = self._environment.open_db(_SHARDS_DB)
            self._tasks = self._environment.open_db(_TASKS_DB)
            with self._environment.begin(write=True) as transaction:
                layout = transaction.get(b"checkpoint-layout")
                expected_layout = _SHARED_LAYOUT if shared_datasets else _SINGLE_LAYOUT
                if layout is not None and layout != expected_layout:
                    raise DataInvariantError("checkpoint shared Dataset layout differs")
                if layout is None and shared_datasets and initialized.exists():
                    raise DataInvariantError(
                        "existing single-source checkpoint cannot become shared"
                    )
                transaction.put(b"checkpoint-layout", expected_layout)
            self._bindings = self._environment.open_db(_BINDINGS_DB) if shared_datasets else None
        except BaseException:
            self._environment.close()
            raise
        if not initialized.exists():
            try:
                self._environment.sync(True)
                # This Run-level fact precedes every Task commit and survives
                # loss of both LMDB files. It contains no duplicated Task state.
                with initialized.open("xb") as stream:
                    stream.write(b"result-shard/v1\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                fsync_directory(self.path.parent)
            except BaseException:
                self._environment.close()
                raise

    def close(self) -> None:
        self._environment.close()

    def __enter__(self) -> ResultShardCommitStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_dataset_binding(self, binding: DatasetCheckpointBinding) -> None:
        if self._bindings is None:
            raise DataInvariantError("Dataset bindings require a shared checkpoint")
        self._frozen_tasks.load_source(binding)
        encoded = _canonical_bytes(binding.to_dict())
        with self._environment.begin(write=True) as transaction:
            key = binding.dataset_id.encode("utf-8")
            existing = transaction.get(key, db=self._bindings)
            if existing is not None and existing != encoded:
                raise DataInvariantError("shared checkpoint Dataset binding conflicts")
            transaction.put(key, encoded, db=self._bindings)

    def get_dataset_binding(self, dataset_id: str) -> DatasetCheckpointBinding | None:
        if self._bindings is None:
            raise DataInvariantError("Dataset bindings require a shared checkpoint")
        with self._environment.begin() as transaction:
            raw = transaction.get(dataset_id.encode("utf-8"), db=self._bindings)
            return None if raw is None else DatasetCheckpointBinding.from_dict(json.loads(raw))

    @staticmethod
    def _publication(transaction: Any, dataset_id: str) -> dict[str, object] | None:
        raw = transaction.get(b"dataset-published:" + dataset_id.encode("utf-8"))
        return None if raw is None else cast(dict[str, object], json.loads(raw))

    def get_dataset_publication(self, dataset_id: str) -> dict[str, object] | None:
        with self._environment.begin() as transaction:
            publication = self._publication(transaction, dataset_id)
            if publication is not None:
                binding = self._load_binding(transaction, dataset_id)
                if publication.get("binding_digest") != binding.digest:
                    raise DataInvariantError("published Dataset binding differs")
            return publication

    def get_aggregate_completion(self, dataset_id: str) -> dict[str, object] | None:
        with self._environment.begin() as txn:
            raw = txn.get(b"aggregate-completion:" + dataset_id.encode("utf-8"))
        return None if raw is None else cast(dict[str, object], json.loads(raw))

    def record_aggregate_completion(
        self, dataset_id: str, completion: Mapping[str, object]
    ) -> None:
        key = b"aggregate-completion:" + dataset_id.encode("utf-8")
        encoded = _canonical_bytes(completion)
        with self._environment.begin(write=True) as txn:
            previous = txn.get(key)
            if previous is not None and previous != encoded:
                raise DataInvariantError(f"Aggregate completion conflicts: dataset_id={dataset_id}")
            txn.put(key, encoded)

    def aggregate_task_digests(self, task_ids: Iterable[str]) -> tuple[str | None, ...]:
        digests: list[str | None] = []
        with self._environment.begin() as txn:
            for task_id in task_ids:
                raw = txn.get(task_id.encode("utf-8"), db=self._tasks)
                if raw is None:
                    digests.append(None)
                else:
                    row = json.loads(raw)
                    digests.append(row["digest"])
        return tuple(digests)

    def record_dataset_output(
        self, dataset_id: str, binding_digest: str, output_summary: Mapping[str, object]
    ) -> None:
        """Retain the prepared-output identity; this does not authorize state cleanup."""
        encoded = _canonical_bytes(
            {"binding_digest": binding_digest, "output_summary": dict(output_summary)}
        )
        with self._environment.begin(write=True) as transaction:
            binding = self._load_binding(transaction, dataset_id)
            if binding.digest != binding_digest:
                raise DataInvariantError("Dataset output binding differs")
            key = b"dataset-output:" + dataset_id.encode("utf-8")
            previous = transaction.get(key)
            if previous is not None and previous != encoded:
                raise DataInvariantError("prepared Dataset output conflicts")
            transaction.put(key, encoded)

    def get_dataset_output(self, dataset_id: str) -> dict[str, object] | None:
        with self._environment.begin() as transaction:
            binding = self._load_binding(transaction, dataset_id)
            raw = transaction.get(b"dataset-output:" + dataset_id.encode("utf-8"))
            if raw is None:
                return None
            value = json.loads(raw)
            if value.get("binding_digest") != binding.digest or not isinstance(
                value.get("output_summary"), dict
            ):
                raise DataInvariantError("prepared Dataset output binding differs")
            return cast(dict[str, object], value["output_summary"])

    def mark_dataset_published(
        self, dataset_id: str, binding_digest: str, completion_digest: str
    ) -> None:
        if len(completion_digest) != 64 or any(
            character not in "0123456789abcdef" for character in completion_digest
        ):
            raise DataInvariantError("Dataset completion digest is invalid")
        with self._environment.begin(write=True) as transaction:
            binding = self._load_binding(transaction, dataset_id)
            if binding.digest != binding_digest:
                raise DataInvariantError("published Dataset binding differs")
            publication = {"binding_digest": binding_digest, "completion_digest": completion_digest}
            existing = self._publication(transaction, dataset_id)
            if existing is not None and existing != publication:
                raise DataInvariantError("published Dataset completion conflicts")
            transaction.put(
                b"dataset-published:" + dataset_id.encode("utf-8"), _canonical_bytes(publication)
            )

    def _load_binding(self, transaction: Any, dataset_id: str) -> DatasetCheckpointBinding:
        if self._bindings is None:
            raise DataInvariantError("Dataset bindings require a shared checkpoint")
        raw = transaction.get(dataset_id.encode("utf-8"), db=self._bindings)
        if raw is None:
            raise DataInvariantError("result shard Dataset has no registered binding")
        binding = DatasetCheckpointBinding.from_dict(json.loads(raw))
        if binding.dataset_id != dataset_id:
            raise DataInvariantError("shared checkpoint Dataset binding key differs")
        self._frozen_tasks.load_source(binding)
        return binding

    def _validate_descriptor_binding(
        self, transaction: Any, descriptor: ResultShardDescriptor
    ) -> DatasetCheckpointBinding | None:
        descriptor.validate()
        if descriptor.run_id != self.files.run_id:
            raise DataInvariantError("committed result shard Run identity differs")
        if not self.shared_datasets:
            if (descriptor.plan_fingerprint, descriptor.source_fingerprint) != (
                self.plan_fingerprint,
                self.source_fingerprint,
            ):
                raise DataInvariantError("committed result shard identity differs")
            return None
        if len(descriptor.coverage) != 1:
            raise DataInvariantError("shared checkpoint shards must contain one Dataset")
        binding = self._load_binding(transaction, descriptor.coverage[0].dataset_id)
        if (descriptor.plan_fingerprint, descriptor.source_fingerprint) != (
            binding.plan_fingerprint,
            binding.source_fingerprint,
        ):
            raise DataInvariantError("shared checkpoint shard Dataset fingerprint differs")
        return binding

    def _validate_task_row(
        self,
        transaction: Any,
        descriptor: ResultShardDescriptor,
        task_id: str,
        identity: Mapping[str, Any],
    ) -> None:
        binding = self._validate_descriptor_binding(transaction, descriptor)
        task = next((task for task in descriptor.tasks if task.task_id == task_id), None)
        if task is None or (identity.get("shard_id"), identity.get("digest")) != (
            descriptor.shard_id,
            task.digest,
        ):
            raise DataInvariantError("Task commit differs from shard coverage")
        if binding is not None:
            if (
                identity.get("dataset_id") != binding.dataset_id
                or identity.get("binding_digest") != binding.digest
                or not isinstance(identity.get("task_binding"), dict)
            ):
                raise DataInvariantError("shared checkpoint Task binding reference differs")
            self._frozen_tasks.load_task(
                binding, task_id, identity["task_binding"], task.episode_count
            )

    def _load_task_descriptor(
        self, transaction: Any, task_id: str, identity: Mapping[str, Any]
    ) -> ResultShardDescriptor:
        raw = transaction.get(str(identity.get("shard_id", "")).encode("ascii"), db=self._shards)
        if raw is None:
            raise DataInvariantError("Task commit lacks result shard descriptor")
        descriptor = ResultShardDescriptor.from_dict(json.loads(raw))
        self._validate_task_row(transaction, descriptor, task_id, identity)
        return descriptor

    def commit(
        self,
        descriptor: ResultShardDescriptor,
        *,
        local_inputs: Mapping[str, Mapping[str, object]] | None = None,
        task_ids: tuple[str, ...] | None = None,
        task_bindings: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        selected, proofs = self._prepare_commit(descriptor, local_inputs, task_ids)
        with self._environment.begin(write=True) as transaction:
            self._write_commit(transaction, descriptor, selected, proofs, task_bindings)

    def commit_many(
        self,
        descriptors: Sequence[ResultShardDescriptor],
        *,
        local_inputs: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        """Atomically commit a bounded set of complete results in one Run checkpoint."""
        if self.shared_datasets:
            raise ValueError("result shard batch commit requires a single-source checkpoint")
        if not 1 <= len(descriptors) <= MAX_RESULT_SHARD_COMMIT_BATCH:
            raise ValueError(
                f"result shard batch must contain 1..{MAX_RESULT_SHARD_COMMIT_BATCH} descriptors"
            )
        task_ids = [task.task_id for descriptor in descriptors for task in descriptor.tasks]
        if len(set(task_ids)) != len(task_ids):
            raise DataInvariantError("result shard batch repeats a Task")
        proofs = {} if local_inputs is None else dict(local_inputs)
        if proofs.keys() - set(task_ids):
            raise DataInvariantError("local input proof contains an unknown Task")
        prepared = [
            (
                descriptor,
                *self._prepare_commit(
                    descriptor,
                    {
                        task.task_id: proofs[task.task_id]
                        for task in descriptor.tasks
                        if task.task_id in proofs
                    },
                    None,
                ),
            )
            for descriptor in descriptors
        ]
        with self._environment.begin(write=True) as transaction:
            for descriptor, selected, descriptor_proofs in prepared:
                self._write_commit(transaction, descriptor, selected, descriptor_proofs, None)

    def _prepare_commit(
        self,
        descriptor: ResultShardDescriptor,
        local_inputs: Mapping[str, Mapping[str, object]] | None,
        task_ids: tuple[str, ...] | None,
    ) -> tuple[tuple[TaskResultIdentity, ...], dict[str, Mapping[str, object]]]:
        if not self.shared_datasets and (
            descriptor.plan_fingerprint,
            descriptor.source_fingerprint,
        ) != (
            self.plan_fingerprint,
            self.source_fingerprint,
        ):
            raise DataInvariantError("result shard plan or source identity differs")
        selected = (
            descriptor.tasks
            if task_ids is None
            else tuple(task for task in descriptor.tasks if task.task_id in task_ids)
        )
        if task_ids is not None and {task.task_id for task in selected} != set(task_ids):
            raise DataInvariantError("selected Task is not in the result shard")
        proofs = {} if local_inputs is None else dict(local_inputs)
        if set(proofs) - {task.task_id for task in descriptor.tasks}:
            raise DataInvariantError("local input proof contains an unknown Task")
        for proof in proofs.values():
            legacy = (
                set(proof) != {"schema_version", "digest"}
                or proof["schema_version"] != "sqlite-publication-inputs/v1"
                or not isinstance(proof["digest"], str)
                or len(proof["digest"]) != 64
                or any(char not in "0123456789abcdef" for char in proof["digest"])
            )
            files = proof.get("files")
            bound = (
                set(proof) == {"schema_version", "files"}
                and proof["schema_version"] == "sqlite-publication-inputs/v2"
                and isinstance(files, dict)
                and bool(files)
                and all(
                    isinstance(path, str)
                    and not Path(path).is_absolute()
                    and ".." not in Path(path).parts
                    and isinstance(token, str)
                    and bool(token)
                    for path, token in files.items()
                )
            )
            if legacy and not bound:
                raise DataInvariantError("invalid local publication input proof")
        self.files.validate(descriptor)
        return selected, proofs

    def _write_commit(
        self,
        transaction: Any,
        descriptor: ResultShardDescriptor,
        selected: tuple[TaskResultIdentity, ...],
        proofs: Mapping[str, Mapping[str, object]],
        task_bindings: Mapping[str, Mapping[str, object]] | None,
    ) -> None:
        encoded = _canonical_bytes(descriptor.to_dict())
        binding = self._validate_descriptor_binding(transaction, descriptor)
        frozen_proofs: dict[str, dict[str, object]] = {}
        if binding is not None:
            supplied = {} if task_bindings is None else task_bindings
            if set(supplied) != {task.task_id for task in selected}:
                raise DataInvariantError("shared checkpoint requires each selected Task binding")
            for task in selected:
                proof = dict(supplied[task.task_id])
                original = self._frozen_tasks.load_task(
                    binding, task.task_id, proof, task.episode_count
                )
                results = tuple(self.files.iter_results(descriptor, task_id=task.task_id))
                if len(results) != 1 or tuple(
                    (row.episode_uid, row.source_ref) for row in results[0].rows
                ) != tuple((ref.episode_uid, ref.source_ref) for ref in original.episode_refs):
                    raise DataInvariantError("shared checkpoint result Task crosses frozen input")
                if any(row.identity.dataset_id != binding.dataset_id for row in results[0].rows):
                    raise DataInvariantError("shared checkpoint result Task crosses Dataset")
                if any(
                    row.identity.run_id != descriptor.run_id
                    or row.identity.governance_plan_fingerprint != binding.plan_fingerprint
                    for row in results[0].rows
                ):
                    raise DataInvariantError("shared checkpoint result Writer identity differs")
                frozen_proofs[task.task_id] = proof
        elif task_bindings is not None:
            raise DataInvariantError("single-source checkpoint does not accept Task bindings")
        shard_key = descriptor.shard_id.encode("ascii")
        previous = transaction.get(shard_key, db=self._shards)
        if previous is not None and previous != encoded:
            raise DataInvariantError("result shard descriptor conflicts with an existing commit")
        for task in selected:
            key = task.task_id.encode("utf-8")
            value = _canonical_bytes({"shard_id": descriptor.shard_id, "digest": task.digest})
            prior = transaction.get(key, db=self._tasks)
            if prior is not None:
                self._validate_task_row(transaction, descriptor, task.task_id, json.loads(prior))
            if (
                binding is not None
                and self._publication(transaction, binding.dataset_id) is not None
                and prior is None
            ):
                raise DataInvariantError("published Dataset cannot accept new Task results")
            if prior is not None and any(
                json.loads(prior).get(field) != json.loads(value)[field]
                for field in ("shard_id", "digest")
            ):
                raise DataInvariantError("Task result conflicts with an existing shard commit")
        transaction.put(shard_key, encoded, db=self._shards)
        for task in selected:
            key = task.task_id.encode("utf-8")
            prior = transaction.get(key, db=self._tasks)
            identity: dict[str, object] = {
                "shard_id": descriptor.shard_id,
                "digest": task.digest,
            }
            if binding is not None:
                identity.update(
                    dataset_id=binding.dataset_id,
                    binding_digest=binding.digest,
                    task_binding=frozen_proofs[task.task_id],
                )
            if prior is not None and "local_inputs" in json.loads(prior):
                identity["local_inputs"] = json.loads(prior)["local_inputs"]
            if task.task_id in proofs:
                identity["local_inputs"] = dict(proofs[task.task_id])
            transaction.put(
                key,
                _canonical_bytes(identity),
                db=self._tasks,
            )
        if any(p.get("schema_version") == "sqlite-publication-inputs/v2" for p in proofs.values()):
            transaction.put(b"local-input-bindings", b"v2")

    def has_input_bindings(self) -> bool:
        with self._environment.begin() as transaction:
            return bool(transaction.get(b"local-input-bindings") == b"v2")

    def invalidate_inputs(self, task_ids: Iterable[str], *, recompute: bool = False) -> None:
        """Invalidate before mutating SQL; retain immutable shards shared by other Tasks."""
        with self._environment.begin(write=True) as transaction:
            for task_id in task_ids:
                key = task_id.encode()
                raw = transaction.get(key, db=self._tasks)
                if raw is None:
                    continue
                identity = json.loads(raw)
                descriptor = self._load_task_descriptor(transaction, task_id, identity)
                if (
                    self.shared_datasets
                    and recompute
                    and self._publication(transaction, descriptor.coverage[0].dataset_id)
                    is not None
                ):
                    raise DataInvariantError("published Dataset Task cannot be recomputed")
                if recompute:
                    transaction.delete(key, db=self._tasks)
                else:
                    identity = json.loads(raw)
                    identity.pop("local_inputs", None)
                    transaction.put(key, _canonical_bytes(identity), db=self._tasks)

    def lookup_local_inputs(self, task_ids: Iterable[str]) -> tuple[dict[str, object] | None, ...]:
        """Read optional capabilities from the existing Task facts, never a second ledger."""
        with self._environment.begin() as transaction:
            values = []
            for task_id in task_ids:
                raw = transaction.get(task_id.encode("utf-8"), db=self._tasks)
                identity = None if raw is None else json.loads(raw)
                if identity is not None:
                    self._load_task_descriptor(transaction, task_id, identity)
                proof = None if identity is None else identity.get("local_inputs")
                values.append(proof if isinstance(proof, dict) else None)
            return tuple(values)

    def reclaim_finalized(self) -> None:
        """Release internal recovery facts after formal output is committed."""

        from recipe.govern.checkpoint.run import load_run_checkpoint

        record = load_run_checkpoint(self.files.root.parent, run_id=self.files.run_id)
        if (
            record is None
            or record.status != "finalized"
            or record.result_protocol != _SCHEMA_VERSION
        ):
            raise DataInvariantError("result shards can be reclaimed only after Run finalization")
        from recipe.govern.result_retention import result_inputs_retained

        if result_inputs_retained(self.files.root):
            return
        with self._environment.begin(write=True) as transaction:
            transaction.drop(self._tasks, delete=False)
            transaction.drop(self._shards, delete=False)
            transaction.delete(b"local-input-bindings")
            prefix = b"aggregate-completion:"
            with transaction.cursor() as cursor:
                while cursor.set_range(prefix) and cursor.key().startswith(prefix):
                    cursor.delete()
        for directory in (self.files.root / "results", self.files.root / "aggregate"):
            if directory.exists():
                shutil.rmtree(directory)
                fsync_directory(self.files.root)

    def lookup_many(
        self, task_ids: Iterable[str], *, validate_files: bool = True
    ) -> tuple[ResultShardDescriptor | None, ...]:
        descriptors: dict[str, ResultShardDescriptor] = {}
        found: list[ResultShardDescriptor | None] = []
        with self._environment.begin() as transaction:
            for task_id in task_ids:
                raw = transaction.get(task_id.encode("utf-8"), db=self._tasks)
                if raw is None:
                    found.append(None)
                    continue
                identity = json.loads(raw)
                shard_id = identity["shard_id"]
                if shard_id not in descriptors:
                    descriptor_raw = transaction.get(shard_id.encode("ascii"), db=self._shards)
                    if descriptor_raw is None:
                        raise DataInvariantError("Task commit lacks result shard descriptor")
                    descriptors[shard_id] = ResultShardDescriptor.from_dict(
                        json.loads(descriptor_raw)
                    )
                descriptor = descriptors[shard_id]
                self._validate_task_row(transaction, descriptor, task_id, identity)
                found.append(descriptor)
        if not validate_files:
            return tuple(found)
        invalid_ids: set[str] = set()
        for descriptor in descriptors.values():
            try:
                self.files.validate(descriptor)
            except DataInvariantError:
                self._revoke_invalid_shard(descriptor)
                invalid_ids.add(descriptor.shard_id)
        return tuple(
            None if item is not None and item.shard_id in invalid_ids else item for item in found
        )

    def _revoke_invalid_shard(self, descriptor: ResultShardDescriptor) -> None:
        """Drop all Task credentials before a damaged shard can be recomputed."""

        shard_key = descriptor.shard_id.encode("ascii")
        with self._environment.begin(write=True) as transaction:
            binding = self._validate_descriptor_binding(transaction, descriptor)
            if (
                binding is not None
                and self._publication(transaction, binding.dataset_id) is not None
            ):
                raise DataInvariantError(
                    "published Dataset result shard is damaged; refusing revocation"
                )
            stored = transaction.get(shard_key, db=self._shards)
            if stored != _canonical_bytes(descriptor.to_dict()):
                raise DataInvariantError("damaged result shard descriptor changed during recovery")
            for task in descriptor.tasks:
                key = task.task_id.encode("utf-8")
                raw = transaction.get(key, db=self._tasks)
                if raw is None or any(
                    json.loads(raw).get(field) != expected
                    for field, expected in (
                        ("shard_id", descriptor.shard_id),
                        ("digest", task.digest),
                    )
                ):
                    raise DataInvariantError("damaged result shard Task index differs")
                self._validate_task_row(transaction, descriptor, task.task_id, json.loads(raw))
                transaction.delete(key, db=self._tasks)
            transaction.delete(shard_key, db=self._shards)
        path = self.files.root / descriptor.relative_path
        if path.exists():
            path.unlink()
            fsync_directory(path.parent)

    def iter_shards(self, *, after_shard_id: str | None = None) -> Iterator[ResultShardDescriptor]:
        with (
            self._environment.begin() as transaction,
            transaction.cursor(db=self._shards) as cursor,
        ):
            if after_shard_id is not None and not cursor.set_range(after_shard_id.encode("ascii")):
                return
            for _, value in cursor:
                descriptor = ResultShardDescriptor.from_dict(json.loads(value))
                self._validate_descriptor_binding(transaction, descriptor)
                for task in descriptor.tasks:
                    raw = transaction.get(task.task_id.encode("utf-8"), db=self._tasks)
                    if raw is not None:
                        self._validate_task_row(
                            transaction, descriptor, task.task_id, json.loads(raw)
                        )
                if after_shard_id is None or descriptor.shard_id > after_shard_id:
                    yield descriptor


def iter_result_shards_from_copy(
    checkpoint_copy: str | Path,
) -> Iterator[ResultShardDescriptor]:
    """Read only descriptors captured by the same compact LMDB snapshot."""

    environment = lmdb.open(
        str(checkpoint_copy), subdir=False, readonly=True, lock=False, max_dbs=3
    )
    try:
        shards = environment.open_db(_SHARDS_DB)
        tasks = environment.open_db(_TASKS_DB)
        with environment.begin() as transaction:
            layout = transaction.get(b"checkpoint-layout")
            if layout not in (None, _SINGLE_LAYOUT, _SHARED_LAYOUT) or (
                layout != _SHARED_LAYOUT and transaction.get(_BINDINGS_DB) is not None
            ):
                raise DataInvariantError("copied checkpoint Dataset layout is invalid")
            shared = layout == _SHARED_LAYOUT
        bindings = environment.open_db(_BINDINGS_DB) if shared else None
        verifier = FrozenTaskVerifier()
        with environment.begin() as transaction, transaction.cursor(db=shards) as cursor:
            for _, raw in cursor:
                descriptor = ResultShardDescriptor.from_dict(json.loads(raw))
                if bindings is not None:
                    if len(descriptor.coverage) != 1:
                        raise DataInvariantError("shared checkpoint shard crosses Datasets")
                    dataset_id = descriptor.coverage[0].dataset_id
                    binding_raw = transaction.get(dataset_id.encode("utf-8"), db=bindings)
                    if binding_raw is None:
                        raise DataInvariantError("copied checkpoint lacks Dataset binding")
                    binding = DatasetCheckpointBinding.from_dict(json.loads(binding_raw))
                    if (descriptor.plan_fingerprint, descriptor.source_fingerprint) != (
                        binding.plan_fingerprint,
                        binding.source_fingerprint,
                    ) or binding.dataset_id != dataset_id:
                        raise DataInvariantError("copied checkpoint Dataset binding differs")
                    verifier.load_source(binding)
                    for task in descriptor.tasks:
                        task_raw = transaction.get(task.task_id.encode("utf-8"), db=tasks)
                        if task_raw is None:
                            continue
                        identity = json.loads(task_raw)
                        if (
                            identity.get("shard_id") != descriptor.shard_id
                            or identity.get("digest") != task.digest
                            or identity.get("dataset_id") != dataset_id
                            or identity.get("binding_digest") != binding.digest
                            or not isinstance(identity.get("task_binding"), dict)
                        ):
                            raise DataInvariantError("copied checkpoint Task binding differs")
                        verifier.load_task(
                            binding, task.task_id, identity["task_binding"], task.episode_count
                        )
                yield descriptor
    finally:
        environment.close()
