"""Local direct-add Faiss index with an immutable publication manifest."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from recipe.common.core.contracts import canonical_text
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import ArtifactRef, ArtifactState, ArtifactStore, StorageRole
from recipe.common.storage._io import compute_file_identity

if TYPE_CHECKING:
    from recipe.common.storage import StoreSet

_SCHEMA_VERSION = "1"
_METRIC = "inner_product"
_INDEX_TYPE = "flat_ip"
EMPTY_FAISS_INDEX_FINGERPRINT = hashlib.sha256(b"empty-faiss-index-v1").hexdigest()
_OPERATOR_METADATA_FIELDS = {
    "model_id",
    "revision",
    "resolved_revision",
    "frame_rate",
    "image_size",
}
_EXTERNAL_OPERATOR_METADATA_FIELDS = {"model_id", "base_url", "frame_rate", "image_size"}
_MANIFEST_FIELDS = {
    "schema_version",
    "dataset_id",
    "dataset_uri",
    "run_id",
    "expected_episode_uids",
    "completed_episode_uids",
    "failed_episode_uids",
    "vector_count",
    "dimension",
    "metric",
    "index_type",
    "operator_fingerprint",
    "operator_metadata",
    "dependency_versions",
    "index_ref",
    "mapping_ref",
}


def _require_non_empty(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_path_segment(value: str, name: str) -> None:
    if value in {".", ".."} or any(separator in value for separator in ("/", "\\", "\0")):
        raise ValueError(f"{name} must be a normalized path segment")


@dataclass(frozen=True, slots=True)
class FaissDatasetPlan:
    dataset_id: str
    dataset_uri: str
    run_id: str
    expected_episode_uids: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("dataset_id", "dataset_uri", "run_id"):
            _require_non_empty(getattr(self, name), name)
        _require_path_segment(self.dataset_id, "dataset_id")
        _require_path_segment(self.run_id, "run_id")
        if not isinstance(self.expected_episode_uids, tuple):
            raise TypeError("expected_episode_uids must be a tuple")
        for episode_uid in self.expected_episode_uids:
            _require_non_empty(episode_uid, "expected episode_uid")
        if len(set(self.expected_episode_uids)) != len(self.expected_episode_uids):
            raise ValueError("duplicate expected episode_uid")


@dataclass(frozen=True, slots=True)
class FaissVectorRecord:
    episode_uid: str
    source_order: int
    stream: str
    vector: tuple[float, ...]

    def __post_init__(self) -> None:
        _require_non_empty(self.episode_uid, "episode_uid")
        _require_non_empty(self.stream, "stream")
        if (
            not isinstance(self.source_order, int)
            or isinstance(self.source_order, bool)
            or self.source_order < 0
        ):
            raise ValueError("source_order must be a non-negative integer")
        if not isinstance(self.vector, tuple):
            raise TypeError("vector must be a tuple")


@dataclass(frozen=True, slots=True)
class FaissIndexManifest:
    dataset_id: str
    dataset_uri: str
    run_id: str
    expected_episode_uids: tuple[str, ...]
    completed_episode_uids: tuple[str, ...]
    failed_episode_uids: tuple[str, ...]
    vector_count: int
    dimension: int
    operator_fingerprint: str
    operator_metadata: Mapping[str, object] | None
    dependency_versions: Mapping[str, str]
    index_ref: ArtifactRef
    mapping_ref: ArtifactRef
    metric: str = _METRIC
    index_type: str = _INDEX_TYPE
    schema_version: str = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("dataset_id", "dataset_uri", "run_id", "operator_fingerprint"):
            _require_non_empty(getattr(self, name), name)
        object.__setattr__(
            self,
            "operator_metadata",
            normalize_faiss_operator_metadata(
                self.operator_metadata,
                operator_fingerprint=self.operator_fingerprint,
                expected_episode_uids=self.expected_episode_uids,
            ),
        )
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        if self.metric != _METRIC:
            raise ValueError(f"metric must be {_METRIC!r}")
        if self.index_type != _INDEX_TYPE:
            raise ValueError(f"index_type must be {_INDEX_TYPE!r}")
        if not isinstance(self.vector_count, int) or isinstance(self.vector_count, bool):
            raise TypeError("vector_count must be an integer")
        if self.vector_count < 0:
            raise ValueError("vector_count must be non-negative")
        if not isinstance(self.dimension, int) or isinstance(self.dimension, bool):
            raise TypeError("dimension must be an integer")
        if self.vector_count and self.dimension <= 0:
            raise ValueError("vector datasets require a positive dimension")
        if not self.vector_count and self.dimension != 0:
            raise ValueError("zero-vector datasets require dimension zero")
        self._validate_coverage()
        versions = dict(self.dependency_versions)
        if set(versions) != {"faiss", "numpy"} or any(
            not isinstance(value, str) or not value.strip() for value in versions.values()
        ):
            raise ValueError("dependency_versions must name non-empty faiss and numpy versions")
        object.__setattr__(
            self,
            "dependency_versions",
            MappingProxyType(dict(sorted(versions.items()))),
        )
        for name in ("index_ref", "mapping_ref"):
            ref = getattr(self, name)
            if not isinstance(ref, ArtifactRef) or ref.state is not ArtifactState.COMMITTED:
                raise ValueError(f"{name} must be a committed ArtifactRef")

    def _validate_coverage(self) -> None:
        groups = (
            ("expected_episode_uids", self.expected_episode_uids),
            ("completed_episode_uids", self.completed_episode_uids),
            ("failed_episode_uids", self.failed_episode_uids),
        )
        for name, values in groups:
            if not isinstance(values, tuple):
                raise TypeError(f"{name} must be a tuple")
            if len(set(values)) != len(values) or any(
                not isinstance(value, str) or not value.strip() for value in values
            ):
                raise ValueError(f"invalid {name} coverage")
        expected = set(self.expected_episode_uids)
        if set(self.completed_episode_uids) != expected:
            raise ValueError("completed episode coverage does not match expected episodes")
        if not set(self.failed_episode_uids) <= expected:
            raise ValueError("failed episode coverage is outside expected episodes")

    def to_dict(self) -> dict[str, object]:
        return {
            "completed_episode_uids": list(self.completed_episode_uids),
            "dataset_id": self.dataset_id,
            "dataset_uri": self.dataset_uri,
            "dependency_versions": dict(self.dependency_versions),
            "dimension": self.dimension,
            "expected_episode_uids": list(self.expected_episode_uids),
            "failed_episode_uids": list(self.failed_episode_uids),
            "index_ref": self.index_ref.to_dict(),
            "index_type": self.index_type,
            "mapping_ref": self.mapping_ref.to_dict(),
            "metric": self.metric,
            "operator_fingerprint": self.operator_fingerprint,
            "operator_metadata": (
                None if self.operator_metadata is None else dict(self.operator_metadata)
            ),
            "run_id": self.run_id,
            "schema_version": self.schema_version,
            "vector_count": self.vector_count,
        }

    def to_json(self) -> str:
        return canonical_text(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> FaissIndexManifest:
        try:
            raw = json.loads(payload)
            if not isinstance(raw, dict) or set(raw) != _MANIFEST_FIELDS:
                raise ValueError("manifest must use the exact schema")
            versions = raw["dependency_versions"]
            if not isinstance(versions, dict):
                raise ValueError("dependency_versions must be an object")
            return cls(
                dataset_id=raw["dataset_id"],
                dataset_uri=raw["dataset_uri"],
                run_id=raw["run_id"],
                expected_episode_uids=_string_tuple(raw["expected_episode_uids"]),
                completed_episode_uids=_string_tuple(raw["completed_episode_uids"]),
                failed_episode_uids=_string_tuple(raw["failed_episode_uids"]),
                vector_count=raw["vector_count"],
                dimension=raw["dimension"],
                metric=raw["metric"],
                index_type=raw["index_type"],
                operator_fingerprint=raw["operator_fingerprint"],
                operator_metadata=raw["operator_metadata"],
                dependency_versions=versions,
                index_ref=_artifact_ref(raw["index_ref"], "index_ref"),
                mapping_ref=_artifact_ref(raw["mapping_ref"], "mapping_ref"),
                schema_version=raw["schema_version"],
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise DataInvariantError(f"invalid Faiss index manifest: {error}") from error


@dataclass(frozen=True, slots=True)
class StagedFaissIndex:
    plan: FaissDatasetPlan
    index_ref: ArtifactRef
    mapping_ref: ArtifactRef
    dimension: int
    vector_count: int
    completed_episode_uids: tuple[str, ...]
    failed_episode_uids: tuple[str, ...]
    operator_fingerprint: str
    operator_metadata: Mapping[str, object] | None
    dependency_versions: Mapping[str, str]
    manifest_key: str

    def __post_init__(self) -> None:
        _require_non_empty(self.operator_fingerprint, "operator_fingerprint")
        object.__setattr__(
            self,
            "operator_metadata",
            normalize_faiss_operator_metadata(
                self.operator_metadata,
                operator_fingerprint=self.operator_fingerprint,
                expected_episode_uids=self.plan.expected_episode_uids,
            ),
        )

    def to_manifest(self) -> FaissIndexManifest:
        return FaissIndexManifest(
            dataset_id=self.plan.dataset_id,
            dataset_uri=self.plan.dataset_uri,
            run_id=self.plan.run_id,
            expected_episode_uids=self.plan.expected_episode_uids,
            completed_episode_uids=self.completed_episode_uids,
            failed_episode_uids=self.failed_episode_uids,
            vector_count=self.vector_count,
            dimension=self.dimension,
            operator_fingerprint=self.operator_fingerprint,
            operator_metadata=self.operator_metadata,
            dependency_versions=self.dependency_versions,
            index_ref=self.index_ref,
            mapping_ref=self.mapping_ref,
        )


@dataclass(frozen=True, slots=True)
class FaissIndexPublication:
    manifest: FaissIndexManifest
    manifest_ref: ArtifactRef


@dataclass(frozen=True, slots=True)
class FaissSearchHit:
    faiss_id: int
    score: float
    dataset_id: str
    dataset_uri: str
    episode_uid: str
    source_order: int
    stream: str
    vector_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_uri": self.dataset_uri,
            "episode_uid": self.episode_uid,
            "faiss_id": self.faiss_id,
            "score": self.score,
            "source_order": self.source_order,
            "stream": self.stream,
            "vector_sha256": self.vector_sha256,
        }


@dataclass(frozen=True, slots=True)
class _NormalizedVector:
    episode_uid: str
    source_order: int
    stream: str
    vector: Any
    faiss_id: int
    vector_sha256: str


def stable_faiss_id(dataset_uri: str, episode_uid: str, stream: str) -> int:
    for name, value in (
        ("dataset_uri", dataset_uri),
        ("episode_uid", episode_uid),
        ("stream", stream),
    ):
        _require_non_empty(value, name)
    payload = json.dumps(
        [dataset_uri, episode_uid, stream],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest_value = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
    return (digest_value & ((1 << 63) - 1)) or 1


class FaissDatasetIndex:
    def __init__(self, plan: FaissDatasetPlan, scratch_root: str | Path) -> None:
        if not isinstance(plan, FaissDatasetPlan):
            raise TypeError("plan must be a FaissDatasetPlan")
        self.plan = plan
        self._scratch_root = Path(scratch_root)
        self._scratch_root.mkdir(parents=True, exist_ok=True)
        try:
            self._faiss = import_module("faiss")
            self._np = import_module("numpy")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "Faiss indexing requires the roboflywheel-recipe[faiss] extra"
            ) from error
        self._dimension = 0
        self._index = self._faiss.IndexIDMap2(self._faiss.IndexFlatIP(0))
        self._database = sqlite3.connect(self._scratch_root / ".mapping.live.sqlite3")
        self._create_mapping_schema()

    def _create_mapping_schema(self) -> None:
        self._database.executescript(
            """
            CREATE TABLE IF NOT EXISTS vectors(
                faiss_id INTEGER PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                dataset_uri TEXT NOT NULL,
                episode_uid TEXT NOT NULL,
                source_order INTEGER NOT NULL,
                stream TEXT NOT NULL,
                vector_sha256 TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS episodes(
                episode_uid TEXT PRIMARY KEY,
                completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0, 1))
            );
            CREATE TABLE IF NOT EXISTS failures(
                episode_uid TEXT NOT NULL,
                stream TEXT NOT NULL,
                error_code TEXT NOT NULL,
                PRIMARY KEY(episode_uid, stream)
            );
            """
        )
        with self._database:
            self._database.executemany(
                "INSERT OR IGNORE INTO episodes(episode_uid, completed) VALUES (?, 0)",
                ((episode_uid,) for episode_uid in self.plan.expected_episode_uids),
            )
        observed = {row[0] for row in self._database.execute("SELECT episode_uid FROM episodes")}
        if observed != set(self.plan.expected_episode_uids):
            self._database.close()
            raise DataInvariantError("scratch mapping does not match the frozen dataset plan")
        has_state = self._database.execute(
            "SELECT EXISTS(SELECT 1 FROM vectors) "
            "OR EXISTS(SELECT 1 FROM failures) "
            "OR EXISTS(SELECT 1 FROM episodes WHERE completed != 0)"
        ).fetchone()
        if has_state != (0,):
            self._database.close()
            raise DataInvariantError("non-empty scratch mapping cannot be resumed")

    def submit_episode(
        self,
        episode_uid: str,
        vectors: Sequence[FaissVectorRecord],
        failures: Mapping[str, str],
    ) -> dict[str, int]:
        normalized = self._validate_submission(episode_uid, vectors, failures)
        existing, pending = self._partition_existing(normalized)
        pending_ids = self._np.asarray([item.faiss_id for item in pending], dtype=self._np.int64)
        previous_dimension = self._dimension
        added = False
        try:
            with self._database:
                self._verify_existing(existing)
                if pending:
                    self._ensure_index_dimension(len(pending[0].vector))
                    matrix = self._np.stack([item.vector for item in pending])
                    self._index.add_with_ids(matrix, pending_ids)
                    added = True
                    self._insert_mapping_rows(pending)
                self._record_episode_completion(episode_uid, failures)
        except BaseException:
            if added:
                self._index.remove_ids(pending_ids)
                if self._index.ntotal == 0 and previous_dimension == 0:
                    self._dimension = 0
                    self._index = self._faiss.IndexIDMap2(self._faiss.IndexFlatIP(0))
            raise
        return {item.stream: item.faiss_id for item in normalized}

    def _validate_submission(
        self,
        episode_uid: str,
        vectors: Sequence[FaissVectorRecord],
        failures: Mapping[str, str],
    ) -> tuple[_NormalizedVector, ...]:
        if episode_uid not in set(self.plan.expected_episode_uids):
            raise DataInvariantError(f"unexpected episode {episode_uid!r}")
        if not isinstance(failures, Mapping):
            raise TypeError("failures must be a mapping")
        streams: set[str] = set()
        normalized: list[_NormalizedVector] = []
        submission_dimension = self._dimension
        for item in vectors:
            if not isinstance(item, FaissVectorRecord):
                raise TypeError("vectors must contain FaissVectorRecord values")
            if item.episode_uid != episode_uid:
                raise DataInvariantError("vector episode identity differs from submission episode")
            if item.stream in streams:
                raise DataInvariantError(f"duplicate stream {item.stream!r}")
            streams.add(item.stream)
            array = self._float32_vector(item.vector)
            if submission_dimension == 0:
                submission_dimension = len(array)
            elif len(array) != submission_dimension:
                raise DataInvariantError(
                    f"vector dimension {len(array)} differs from index dimension "
                    f"{submission_dimension}"
                )
            faiss_id = stable_faiss_id(self.plan.dataset_uri, episode_uid, item.stream)
            normalized.append(
                _NormalizedVector(
                    episode_uid=episode_uid,
                    source_order=item.source_order,
                    stream=item.stream,
                    vector=array,
                    faiss_id=faiss_id,
                    vector_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                )
            )
        seen_ids: dict[int, _NormalizedVector] = {}
        for normalized_item in normalized:
            prior = seen_ids.get(normalized_item.faiss_id)
            if prior is not None and self._identity(prior) != self._identity(normalized_item):
                raise DataInvariantError(
                    f"stable-ID collision for Faiss ID {normalized_item.faiss_id}"
                )
            seen_ids[normalized_item.faiss_id] = normalized_item
        for stream, error_code in failures.items():
            _require_non_empty(stream, "failure stream")
            _require_non_empty(error_code, "failure error_code")
            if stream in streams:
                raise DataInvariantError(f"stream {stream!r} cannot both succeed and fail")
        return tuple(normalized)

    def _float32_vector(self, values: tuple[float, ...]) -> Any:
        if not values:
            raise DataInvariantError("vector must have a positive dimension")
        try:
            array = self._np.asarray(values, dtype=self._np.float32)
        except (TypeError, ValueError, OverflowError) as error:
            raise DataInvariantError("vector values must be finite float32 values") from error
        if array.ndim != 1 or not bool(self._np.isfinite(array).all()):
            raise DataInvariantError("vector values must be finite float32 values")
        norm = math.sqrt(float(self._np.dot(array.astype(self._np.float64), array)))
        if not math.isfinite(norm) or norm == 0:
            raise DataInvariantError("zero vector cannot be L2-normalized")
        return self._np.asarray(array / norm, dtype=self._np.float32)

    def _partition_existing(
        self, items: tuple[_NormalizedVector, ...]
    ) -> tuple[list[tuple[_NormalizedVector, tuple[object, ...]]], list[_NormalizedVector]]:
        existing: list[tuple[_NormalizedVector, tuple[object, ...]]] = []
        pending: list[_NormalizedVector] = []
        for item in items:
            row = self._database.execute(
                "SELECT dataset_id, dataset_uri, episode_uid, source_order, stream, vector_sha256 "
                "FROM vectors WHERE faiss_id = ?",
                (item.faiss_id,),
            ).fetchone()
            if row is None:
                pending.append(item)
            else:
                existing.append((item, row))
        return existing, pending

    def _verify_existing(
        self, items: Sequence[tuple[_NormalizedVector, tuple[object, ...]]]
    ) -> None:
        for item, row in items:
            stable_identity = (row[0], row[1], row[2], row[4])
            expected_stable_identity = (
                self.plan.dataset_id,
                self.plan.dataset_uri,
                item.episode_uid,
                item.stream,
            )
            if stable_identity != expected_stable_identity:
                raise DataInvariantError(f"stable-ID collision for Faiss ID {item.faiss_id}")
            if row[3] != item.source_order:
                raise DataInvariantError(
                    f"Faiss identity conflict for ID {item.faiss_id}: source_order changed"
                )
            if row[5] != item.vector_sha256:
                raise DataInvariantError(
                    f"Faiss identity {item.faiss_id} already has a different vector"
                )

    def _ensure_index_dimension(self, dimension: int) -> None:
        if self._dimension == 0:
            self._dimension = dimension
            self._index = self._faiss.IndexIDMap2(self._faiss.IndexFlatIP(dimension))
        elif self._dimension != dimension:
            raise DataInvariantError(
                f"vector dimension {dimension} differs from index dimension {self._dimension}"
            )

    def _insert_mapping_rows(self, items: Sequence[_NormalizedVector]) -> None:
        self._database.executemany(
            "INSERT INTO vectors VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (
                    item.faiss_id,
                    self.plan.dataset_id,
                    self.plan.dataset_uri,
                    item.episode_uid,
                    item.source_order,
                    item.stream,
                    item.vector_sha256,
                )
                for item in items
            ),
        )

    def _record_episode_completion(self, episode_uid: str, failures: Mapping[str, str]) -> None:
        self._database.execute("DELETE FROM failures WHERE episode_uid = ?", (episode_uid,))
        self._database.executemany(
            "INSERT INTO failures(episode_uid, stream, error_code) VALUES (?, ?, ?)",
            ((episode_uid, stream, error_code) for stream, error_code in failures.items()),
        )
        self._database.execute(
            "UPDATE episodes SET completed = 1 WHERE episode_uid = ?", (episode_uid,)
        )

    @staticmethod
    def _identity(item: _NormalizedVector) -> tuple[object, ...]:
        return (item.episode_uid, item.source_order, item.stream)

    def stage(
        self,
        store: ArtifactStore,
        *,
        operator_fingerprint: str,
        operator_metadata: Mapping[str, object] | None,
    ) -> StagedFaissIndex:
        _require_non_empty(operator_fingerprint, "operator_fingerprint")
        normalized_metadata = normalize_faiss_operator_metadata(
            operator_metadata,
            operator_fingerprint=operator_fingerprint,
            expected_episode_uids=self.plan.expected_episode_uids,
        )
        self._verify_coverage()
        index_path = self._scratch_root / "index.faiss"
        mapping_path = self._scratch_root / "mapping.sqlite3"
        self._faiss.write_index(self._index, str(index_path))
        self._backup_mapping(mapping_path)
        return self._commit_payload_files(
            store,
            index_path,
            mapping_path,
            operator_fingerprint=operator_fingerprint,
            operator_metadata=normalized_metadata,
        )

    def _verify_coverage(self) -> None:
        incomplete = [
            row[0]
            for row in self._database.execute(
                "SELECT episode_uid FROM episodes WHERE completed = 0 ORDER BY episode_uid"
            )
        ]
        if incomplete:
            raise DataInvariantError(f"incomplete episode coverage: {', '.join(incomplete)}")

    def _backup_mapping(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        destination = sqlite3.connect(path)
        try:
            self._database.backup(destination)
        finally:
            destination.close()

    def _commit_payload_files(
        self,
        store: ArtifactStore,
        index_path: Path,
        mapping_path: Path,
        *,
        operator_fingerprint: str,
        operator_metadata: Mapping[str, object] | None,
    ) -> StagedFaissIndex:
        prefix = self._artifact_prefix()
        index_ref = self._commit_file(store, index_path, f"{prefix}/index.faiss", "faiss-index")
        mapping_ref = self._commit_file(
            store, mapping_path, f"{prefix}/mapping.sqlite3", "faiss-index-mapping"
        )
        completed = tuple(
            episode_uid
            for episode_uid in self.plan.expected_episode_uids
            if self._database.execute(
                "SELECT completed FROM episodes WHERE episode_uid = ?", (episode_uid,)
            ).fetchone()
            == (1,)
        )
        failed_set = {
            row[0] for row in self._database.execute("SELECT DISTINCT episode_uid FROM failures")
        }
        return StagedFaissIndex(
            plan=self.plan,
            index_ref=index_ref,
            mapping_ref=mapping_ref,
            dimension=self._dimension,
            vector_count=int(self._index.ntotal),
            completed_episode_uids=completed,
            failed_episode_uids=tuple(
                uid for uid in self.plan.expected_episode_uids if uid in failed_set
            ),
            operator_fingerprint=operator_fingerprint,
            operator_metadata=operator_metadata,
            dependency_versions={
                "faiss": str(getattr(self._faiss, "__version__", "unknown")),
                "numpy": str(getattr(self._np, "__version__", "unknown")),
            },
            manifest_key=f"{prefix}/manifest.json",
        )

    @staticmethod
    def _commit_file(store: ArtifactStore, path: Path, key: str, kind: str) -> ArtifactRef:
        identity = compute_file_identity(path)
        ref = store.commit_file(
            path,
            store.resolve(key, role=StorageRole.ARTIFACT),
            identity,
            kind=kind,
        )
        if ref.state is not ArtifactState.COMMITTED or ref.identity != identity:
            raise DataInvariantError(f"store did not return a committed {kind} identity")
        return ref

    def _artifact_prefix(self) -> str:
        return f"roboflywheel/operators/faiss/{self.plan.dataset_id}/{self.plan.run_id}"


def commit_faiss_manifest(staged: StagedFaissIndex, store: ArtifactStore) -> FaissIndexPublication:
    manifest = staged.to_manifest()
    with tempfile.TemporaryDirectory(prefix="recipe-faiss-manifest-") as directory:
        manifest_path = Path(directory) / "manifest.json"
        manifest_path.write_text(manifest.to_json(), encoding="utf-8")
        identity = compute_file_identity(manifest_path)
        manifest_ref = store.commit_file(
            manifest_path,
            store.resolve(staged.manifest_key, role=StorageRole.ARTIFACT),
            identity,
            kind="faiss-index-manifest",
        )
    if manifest_ref.state is not ArtifactState.COMMITTED or manifest_ref.identity != identity:
        raise DataInvariantError("store did not return a committed Faiss manifest identity")
    return FaissIndexPublication(manifest=manifest, manifest_ref=manifest_ref)


def load_faiss_manifest(ref: ArtifactRef, store: ArtifactStore) -> FaissIndexManifest:
    """Load one immutable manifest referenced by the global shard registry."""

    from recipe.common.media._artifacts import materialize_operator_file

    with materialize_operator_file(
        {"name": "manifest.json", "artifact_ref": ref.to_dict()}, store
    ) as path:
        return FaissIndexManifest.from_json(path.read_text(encoding="utf-8"))


class FaissIndexReader:
    """Open one immutable shard once for exact queries and vector replay."""

    def __init__(self, manifest: FaissIndexManifest, store: ArtifactStore) -> None:
        self.manifest = manifest
        self.store = store
        self._stack: ExitStack | None = None
        self._index: Any = None
        self._mapping_path: Path | None = None
        self._np: Any = None

    def __enter__(self) -> FaissIndexReader:
        from recipe.common.media._artifacts import materialize_operator_file

        try:
            faiss = import_module("faiss")
            self._np = import_module("numpy")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "Faiss query requires the roboflywheel-recipe[faiss] extra"
            ) from error
        stack = ExitStack()
        try:
            index_path = stack.enter_context(
                materialize_operator_file(
                    {
                        "name": "index.faiss",
                        "artifact_ref": self.manifest.index_ref.to_dict(),
                    },
                    self.store,
                )
            )
            mapping_path = stack.enter_context(
                materialize_operator_file(
                    {
                        "name": "mapping.sqlite3",
                        "artifact_ref": self.manifest.mapping_ref.to_dict(),
                    },
                    self.store,
                )
            )
            self._index = faiss.read_index(str(index_path))
            ids = _validate_faiss_index(self._index, self.manifest, faiss)
            _validate_faiss_mapping(mapping_path, self.manifest, ids)
            self._mapping_path = mapping_path
        except Exception:
            stack.close()
            raise
        self._stack = stack
        return self

    def __exit__(self, *_: object) -> None:
        if self._stack is not None:
            self._stack.close()
        self._stack = None
        self._index = None
        self._mapping_path = None

    def search(self, vector: Sequence[float]) -> tuple[FaissSearchHit, ...]:
        if self._mapping_path is None or self._index is None or self._np is None:
            raise RuntimeError("FaissIndexReader must be opened before search")
        if self.manifest.vector_count == 0:
            return ()
        query = _normalize_query_vector(vector, self.manifest.dimension, self._np)
        scores, ids = self._index.search(query, self.manifest.vector_count)
        return _lookup_faiss_hits(self._mapping_path, scores[0], ids[0])

    def iter_vectors(self) -> Iterator[FaissVectorRecord]:
        if self._mapping_path is None or self._index is None:
            raise RuntimeError("FaissIndexReader must be opened before iter_vectors")
        database = _open_read_only_mapping(self._mapping_path)
        try:
            rows = database.execute(
                "SELECT faiss_id, episode_uid, source_order, stream FROM vectors "
                "ORDER BY source_order, episode_uid, stream"
            )
            for faiss_id, episode_uid, source_order, stream in rows:
                vector = self._index.reconstruct(int(faiss_id))
                yield FaissVectorRecord(
                    episode_uid,
                    source_order,
                    stream,
                    tuple(float(value) for value in vector),
                )
        except Exception as error:
            raise DataInvariantError(f"cannot replay Faiss shard vectors: {error}") from error
        finally:
            database.close()


def query_faiss_index(
    manifest_uri: str,
    vector: Sequence[float],
    *,
    top_k: int,
    stores: StoreSet,
) -> Sequence[FaissSearchHit]:
    """Query one exact, committed dataset index without discovering a latest run."""

    from recipe.common.media._artifacts import materialize_input_file
    from recipe.common.storage import StoreSet

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be a positive integer")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(stores, StoreSet):
        raise TypeError("stores must be a StoreSet")
    try:
        faiss = import_module("faiss")
        np = import_module("numpy")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "Faiss query requires the roboflywheel-recipe[faiss] extra"
        ) from error

    with materialize_input_file(manifest_uri, stores) as manifest_path:
        manifest = FaissIndexManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    with (
        _materialize_manifest_artifact(manifest.index_ref, "index.faiss", stores) as index_path,
        _materialize_manifest_artifact(
            manifest.mapping_ref, "mapping.sqlite3", stores
        ) as mapping_path,
    ):
        try:
            index = faiss.read_index(str(index_path))
        except Exception as error:
            raise DataInvariantError(f"invalid Faiss index artifact: {error}") from error
        faiss_ids = _validate_faiss_index(index, manifest, faiss)
        _validate_faiss_mapping(mapping_path, manifest, faiss_ids)
        if manifest.vector_count == 0:
            return ()
        query = _normalize_query_vector(vector, manifest.dimension, np)
        scores, faiss_ids = index.search(query, top_k)
        return _lookup_faiss_hits(
            mapping_path,
            scores[0],
            faiss_ids[0],
        )


@contextmanager
def _materialize_manifest_artifact(ref: ArtifactRef, name: str, stores: StoreSet) -> Iterator[Path]:
    from recipe.common.media._artifacts import materialize_operator_file

    _, store = stores.select_for_uri(ref.location.uri)
    if store.parse_location(ref.location.uri, role=StorageRole.ARTIFACT) != ref.location:
        raise DataInvariantError(f"{name} storage identity differs from manifest")
    try:
        with materialize_operator_file(
            {"name": name, "artifact_ref": ref.to_dict()}, store
        ) as path:
            yield path
    except ValueError as error:
        if "identity" in str(error):
            raise DataInvariantError(f"{name} identity differs from manifest") from error
        raise


def _normalize_query_vector(vector: Sequence[float], dimension: int, np: Any) -> Any:
    try:
        source = np.asarray(vector)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataInvariantError(
            "query vector must contain finite float-compatible values"
        ) from error
    if bool(np.iscomplexobj(source)):
        raise DataInvariantError("query vector must not contain complex values")
    try:
        array = np.asarray(source, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataInvariantError(
            "query vector must contain finite float-compatible values"
        ) from error
    if array.ndim != 1:
        raise DataInvariantError("query vector must be one-dimensional")
    if len(array) != dimension:
        raise DataInvariantError(
            f"query vector dimension {len(array)} differs from index dimension {dimension}"
        )
    if not bool(np.isfinite(array).all()):
        raise DataInvariantError("query vector values must be finite")
    norm = math.sqrt(float(np.dot(array.astype(np.float64), array)))
    if not math.isfinite(norm) or norm == 0:
        raise DataInvariantError("zero vector cannot be L2-normalized")
    return np.asarray([array / norm], dtype=np.float32)


def _validate_faiss_index(index: Any, manifest: FaissIndexManifest, faiss: Any) -> set[int]:
    if type(index).__name__ != "IndexIDMap2":
        raise DataInvariantError("Faiss index must be an IndexIDMap2")
    try:
        inner = faiss.downcast_index(index.index)
    except Exception as error:
        raise DataInvariantError("Faiss index has an invalid wrapped index") from error
    if type(inner).__name__ != "IndexFlatIP":
        raise DataInvariantError("Faiss IndexIDMap2 must wrap IndexFlatIP")
    if (
        index.metric_type != faiss.METRIC_INNER_PRODUCT
        or inner.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise DataInvariantError("Faiss index metric must be METRIC_INNER_PRODUCT")
    if int(index.d) != manifest.dimension or int(index.ntotal) != manifest.vector_count:
        raise DataInvariantError("Faiss index identity differs from manifest")
    try:
        raw_ids = faiss.vector_to_array(index.id_map)
        faiss_ids = {int(value) for value in raw_ids}
    except Exception as error:
        raise DataInvariantError("Faiss index has an invalid ID map") from error
    if len(raw_ids) != manifest.vector_count or len(faiss_ids) != manifest.vector_count:
        raise DataInvariantError("Faiss index ID map differs from manifest")
    return faiss_ids


def _validate_faiss_mapping(
    mapping_path: Path,
    manifest: FaissIndexManifest,
    faiss_ids: set[int],
) -> None:
    required_columns = {
        "faiss_id",
        "dataset_id",
        "dataset_uri",
        "episode_uid",
        "source_order",
        "stream",
        "vector_sha256",
    }
    database = _open_read_only_mapping(mapping_path)
    try:
        columns = {row[1] for row in database.execute("PRAGMA table_info(vectors)")}
        if not required_columns <= columns:
            raise DataInvariantError("Faiss identity mapping has an invalid schema")
        count = database.execute("SELECT COUNT(*) FROM vectors").fetchone()
        if count != (manifest.vector_count,):
            raise DataInvariantError("Faiss identity mapping count differs from manifest")
        remaining_ids = set(faiss_ids)
        rows = database.execute(
            "SELECT faiss_id, dataset_id, dataset_uri, episode_uid, source_order, stream, "
            "vector_sha256 FROM vectors"
        )
        expected_episodes = set(manifest.expected_episode_uids)
        for row in rows:
            faiss_id, dataset_id, dataset_uri, episode_uid, source_order, stream, digest = row
            valid_digest = isinstance(digest, str) and len(digest) == 64
            if valid_digest:
                try:
                    valid_digest = digest == digest.lower() and len(bytes.fromhex(digest)) == 32
                except ValueError:
                    valid_digest = False
            if (
                not isinstance(faiss_id, int)
                or isinstance(faiss_id, bool)
                or faiss_id <= 0
                or dataset_id != manifest.dataset_id
                or dataset_uri != manifest.dataset_uri
                or not isinstance(episode_uid, str)
                or not episode_uid
                or episode_uid not in expected_episodes
                or not isinstance(source_order, int)
                or isinstance(source_order, bool)
                or source_order < 0
                or not isinstance(stream, str)
                or not stream
                or not valid_digest
                or stable_faiss_id(dataset_uri, episode_uid, stream) != faiss_id
            ):
                raise DataInvariantError("Faiss mapping identity contains an invalid row")
            if faiss_id not in remaining_ids:
                raise DataInvariantError("Faiss index and mapping ID sets differ")
            remaining_ids.remove(faiss_id)
        if remaining_ids:
            raise DataInvariantError("Faiss index and mapping ID sets differ")
    except sqlite3.Error as error:
        raise DataInvariantError(f"invalid Faiss identity mapping: {error}") from error
    finally:
        database.close()


def _open_read_only_mapping(path: Path) -> sqlite3.Connection:
    database: sqlite3.Connection | None = None
    try:
        database = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        database.execute("PRAGMA query_only = ON")
        return database
    except sqlite3.Error as error:
        if database is not None:
            database.close()
        raise DataInvariantError(f"invalid Faiss identity mapping: {error}") from error


def _lookup_faiss_hits(
    mapping_path: Path,
    scores: Sequence[float],
    faiss_ids: Sequence[int],
) -> tuple[FaissSearchHit, ...]:
    database = _open_read_only_mapping(mapping_path)
    try:
        hits: list[FaissSearchHit] = []
        for score, raw_id in zip(scores, faiss_ids, strict=True):
            faiss_id = int(raw_id)
            if faiss_id == -1:
                continue
            row = database.execute(
                "SELECT dataset_id, dataset_uri, episode_uid, source_order, stream, vector_sha256 "
                "FROM vectors WHERE faiss_id = ?",
                (faiss_id,),
            ).fetchone()
            if row is None:
                raise DataInvariantError(f"Faiss ID {faiss_id} is missing from identity mapping")
            dataset_id, dataset_uri, episode_uid, source_order, stream, vector_sha256 = row
            hits.append(
                FaissSearchHit(
                    faiss_id=faiss_id,
                    score=float(score),
                    dataset_id=dataset_id,
                    dataset_uri=dataset_uri,
                    episode_uid=episode_uid,
                    source_order=source_order,
                    stream=stream,
                    vector_sha256=vector_sha256,
                )
            )
        return tuple(hits)
    except sqlite3.Error as error:
        raise DataInvariantError(f"invalid Faiss identity mapping: {error}") from error
    finally:
        database.close()


def _string_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("episode coverage fields must be string arrays")
    return tuple(value)


def normalize_faiss_operator_metadata(
    value: object,
    *,
    operator_fingerprint: str,
    expected_episode_uids: tuple[str, ...],
) -> Mapping[str, object] | None:
    if value is None:
        if expected_episode_uids:
            raise ValueError("operator_metadata cannot be null for a non-empty dataset plan")
        if operator_fingerprint != EMPTY_FAISS_INDEX_FINGERPRINT:
            raise ValueError("null operator_metadata requires the empty-index fingerprint")
        return None
    if not isinstance(value, Mapping) or set(value) not in (
        _OPERATOR_METADATA_FIELDS,
        _EXTERNAL_OPERATOR_METADATA_FIELDS,
    ):
        raise ValueError("operator_metadata must use the exact schema")
    normalized = dict(value)
    names = (
        ("model_id", "revision", "resolved_revision")
        if "revision" in normalized
        else ("model_id", "base_url")
    )
    for name in names:
        _require_non_empty(normalized[name], f"operator_metadata.{name}")
    if "base_url" in normalized:
        endpoint = urlsplit(str(normalized["base_url"]))
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.netloc
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("operator_metadata.base_url must be an absolute HTTP(S) URL")
    frame_rate = normalized["frame_rate"]
    if (
        not isinstance(frame_rate, (int, float))
        or isinstance(frame_rate, bool)
        or not math.isfinite(frame_rate)
        or frame_rate <= 0
    ):
        raise ValueError("operator_metadata.frame_rate must be a positive finite number")
    image_size = normalized["image_size"]
    if not isinstance(image_size, int) or isinstance(image_size, bool) or image_size <= 0:
        raise ValueError("operator_metadata.image_size must be a positive integer")
    if operator_fingerprint == EMPTY_FAISS_INDEX_FINGERPRINT:
        raise ValueError("the empty-index fingerprint requires null operator_metadata")
    normalized["frame_rate"] = float(frame_rate)
    return MappingProxyType(normalized)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _artifact_ref(value: object, name: str) -> ArtifactRef:
    raw = _mapping(value, name)
    required = {"kind", "location", "size_bytes", "state", "sha256"}
    allowed = required | {"version", "producer", "source_identity"}
    if not required <= set(raw) or not set(raw) <= allowed:
        raise ValueError(f"{name} must use the exact schema")
    location = _mapping(raw["location"], f"{name}.location")
    if set(location) != {"uri", "backend", "scope", "role"}:
        raise ValueError(f"{name}.location must use the exact schema")
    nested_fields = {
        "producer": ({"run_id", "stage_name"}, {"run_id", "stage_name", "task_id", "attempt_id"}),
        "source_identity": ({"size_bytes", "sha256"}, {"size_bytes", "sha256"}),
    }
    for field, (nested_required, nested_allowed) in nested_fields.items():
        if field not in raw:
            continue
        nested = _mapping(raw[field], f"{name}.{field}")
        if not nested_required <= set(nested) or not set(nested) <= nested_allowed:
            raise ValueError(f"{name}.{field} must use the exact schema")
    return ArtifactRef.from_dict(raw)
