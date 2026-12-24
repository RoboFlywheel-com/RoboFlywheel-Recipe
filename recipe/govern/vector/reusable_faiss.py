"""Run-independent vector assets and metadata, queried with optional Faiss FlatIP.

Immutable vector objects are the cache facts; exact-key CAS records hold mutable
reference eligibility. Bucket manifests discover vector assets for Faiss indexing,
not Episode decisions, which remain in committed governance.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ArtifactStore,
    ControlRecordConflictError,
    StorageLocation,
    StorageNotFoundError,
    StorageRole,
    StorageScope,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.artifacts import exclusive_claim


def _encode(value: object) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


class ReusableFaissVectorStore:
    """Backend-independent durable assets with an exact Faiss query implementation."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        store_name: str = "workspace",
        preprocessing_context: Mapping[str, object] | None = None,
    ) -> None:
        if store.scope is StorageScope.NODE_LOCAL:
            raise ConfigurationError("reusable Faiss vectors require a shared durable Store")
        self.store = store
        self.store_name = store_name
        self.mutation_guard: Callable[[], None] | None = None
        self._vector_write_guard: Callable[[], None] | None = None
        self.preprocessing_context = dict(preprocessing_context or {})
        self.metrics = {"fetch_rpc": 0, "query_rpc": 0, "write_rpc": 0, "metadata_rpc": 0}
        self._vectors: dict[str, tuple[str | None, list[float]]] = {}
        self._dataset_ids: dict[str, tuple[str, ...]] = {}
        self._indexes: dict[tuple[str, str, str | None], tuple[tuple[str, ...], Any]] = {}

    @contextmanager
    def writing(self, vector_id: str) -> Iterator[None]:
        deadline = time.monotonic() + 120
        while True:
            claim = exclusive_claim(self.store, f"vector-cache/claims/{vector_id}.json", vector_id)
            try:
                assert_owned = claim.__enter__()
                break
            except (ValueError, ControlRecordConflictError) as error:
                if isinstance(error, ValueError) and "already active" not in str(error):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError("Faiss shared vector writer timed out") from error
                time.sleep(0.05)
        previous_guard = self._vector_write_guard
        try:
            assert_owned()
            self._vector_write_guard = assert_owned
            yield
            assert_owned()
        finally:
            self._vector_write_guard = previous_guard
            claim.__exit__(None, None, None)

    @staticmethod
    def _identity(fields: Mapping[str, object]) -> str:
        values = {key: fields.get(key) for key in ("video_uri", "algorithm_id")}
        if any(not isinstance(v, str) or not v for v in values.values()):
            raise DataInvariantError("Faiss vector requires address and algorithm identity")
        return "vec_" + hashlib.sha256(_encode(values)).hexdigest()

    @staticmethod
    def _validate(fields: Mapping[str, object], vector: Sequence[float]) -> None:
        if fields.get("schema_version") != 2 or type(fields.get("dimension")) is not int:
            raise DataInvariantError("reusable Faiss requires V2 vector metadata")
        if (
            len(vector) != fields["dimension"]
            or not vector
            or any(type(value) not in (float, int) or not math.isfinite(value) for value in vector)
        ):
            raise DataInvariantError("invalid Faiss vector dimension or numeric values")
        if not math.isclose(math.fsum(v * v for v in vector), 1, abs_tol=1e-5):
            raise DataInvariantError("Faiss cosine vectors must be normalized")
        if type(fields.get("episode_index")) is not int or cast(int, fields["episode_index"]) < 0:
            raise DataInvariantError("invalid Faiss source episode index")
        if not isinstance(fields.get("dataset_path"), str) or not fields["dataset_path"]:
            raise DataInvariantError("Faiss source dataset path is missing")
        ReusableFaissVectorStore._validate_status(fields)
        digest = hashlib.sha256(struct.pack("<" + "f" * len(vector), *vector)).hexdigest()
        if digest != fields.get("vector_digest"):
            raise DataInvariantError("Faiss cached vector digest mismatch")

    @staticmethod
    def _validate_status(fields: Mapping[str, object]) -> None:
        status, representative = (
            fields.get("dedup_status"),
            fields.get("duplicate_of_episode_index"),
        )
        if type(status) is not int or status not in (0, 1):
            raise DataInvariantError("dedup_status must be integer 0 or 1")
        if representative is not None and (
            type(representative) is not int or representative < 0 or status != 0
        ):
            raise DataInvariantError("invalid Faiss duplicate representative")

    def _location(self, key: str) -> StorageLocation:
        return self.store.resolve(f"vector-cache/v2/{key}", role=StorageRole.ARTIFACT)

    def _load_control(self, key: str) -> tuple[dict[str, Any], str] | None:
        try:
            record = self.store.read_control_record(self._location(key))
        except StorageNotFoundError:
            return None
        try:
            raw = json.loads(record.payload)
        except (ValueError, UnicodeDecodeError) as error:
            raise DataInvariantError("invalid Faiss vector control record") from error
        if not isinstance(raw, dict):
            raise DataInvariantError("Faiss vector control record must be an object")
        return raw, record.version

    def fetch(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Load cache facts, completing publication from committed orphan blobs."""
        self.metrics["fetch_rpc"] += 1
        documents = {}
        for vector_id in ids:
            record = self._load_control(f"metadata/{vector_id}.json")
            if record is None:
                if not self._recover_committed_vector(vector_id):
                    continue
                record = self._load_control(f"metadata/{vector_id}.json")
                if record is None:
                    raise DataInvariantError("recovered Faiss vector metadata is not visible")
            fields = record[0].get("fields")
            if not isinstance(fields, dict) or vector_id != self._identity(fields):
                raise DataInvariantError("Faiss cached vector identity is damaged")
            ref = ArtifactRef.from_dict(record[0]["vector_ref"])
            cached = self._vectors.get(vector_id)
            if cached is not None and cached[0] == ref.sha256:
                vector = cached[1]
            else:
                with self.store.open_reader(ref.location, expected_version=ref.version) as source:
                    payload = source.read()
                if (
                    len(payload) != ref.size_bytes
                    or hashlib.sha256(payload).hexdigest() != ref.sha256
                ):
                    raise DataInvariantError("Faiss cached vector content is damaged")
                vector = json.loads(payload)["vector"]
                self._vectors[vector_id] = (ref.sha256, vector)
            self._validate(fields, vector)
            documents[vector_id] = {"id": vector_id, "fields": fields, "vector": vector}
        return documents

    def _recover_committed_vector(self, vector_id: str) -> bool:
        location = self._location(f"vectors/{vector_id}.json")
        try:
            stat = self.store.stat(location)
        except StorageNotFoundError:
            return False
        with self.store.open_reader(location, expected_version=stat.version) as source:
            payload = source.read()
        try:
            raw = json.loads(payload)
            fields, vector = raw["fields"], raw["vector"]
        except (ValueError, UnicodeDecodeError, KeyError, TypeError) as error:
            raise DataInvariantError("committed Faiss vector lacks recoverable identity") from error
        if not isinstance(fields, dict) or vector_id != self._identity(fields):
            raise DataInvariantError("committed Faiss vector recovery identity conflicts")
        self._validate(fields, vector)
        ref = ArtifactRef(
            location=location,
            kind="file",
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            version=stat.version,
            state=ArtifactState.COMMITTED,
        )
        self._register(vector_id)
        try:
            self.store.write_control_record(
                self._location(f"metadata/{vector_id}.json"),
                _encode({"fields": fields, "vector_ref": ref.to_dict()}),
            )
        except ControlRecordConflictError as error:
            committed = self._load_control(f"metadata/{vector_id}.json")
            if committed is None or committed[0].get("vector_ref") != ref.to_dict():
                raise DataInvariantError(
                    "concurrent Faiss recovery published a different vector"
                ) from error
        self._dataset_ids.clear()
        return True

    def write(self, fields: Mapping[str, object], vector: Sequence[float]) -> None:
        self._validate(fields, vector)
        vector_id = self._identity(fields)
        if fields.get("vector_id") != vector_id:
            raise DataInvariantError("Faiss vector ID mismatch")
        existing = self.fetch([vector_id]).get(vector_id)
        immutable = {
            k: v
            for k, v in fields.items()
            if k
            not in {
                "vector_id",
                "dedup_status",
                "duplicate_of_episode_index",
                "task_names",
                "is_ego",
            }
            and not k.startswith("meta_")
        }
        if existing is not None:
            if any(existing["fields"].get(k) != v for k, v in immutable.items()):
                raise DataInvariantError("Faiss cached vector identity/source conflict")
            self._register(vector_id)
            return
        self.metrics["write_rpc"] += 1
        with tempfile.TemporaryDirectory(prefix="recipe-vector-cache-") as scratch:
            path = Path(scratch) / "vector.json"
            path.write_bytes(
                _encode(
                    {
                        "vector": list(vector),
                        "fields": {k: v for k, v in fields.items() if k != "vector_id"},
                    }
                )
            )
            ref = self.store.commit_file(
                path, self._location(f"vectors/{vector_id}.json"), compute_file_identity(path)
            )
        record = {
            "fields": {k: v for k, v in fields.items() if k != "vector_id"},
            "vector_ref": ref.to_dict(),
        }
        # Discovery precedes the metadata completion point. A crash may leave an
        # undiscoverable vector blob, never a healthy completed but invisible vector.
        self._register(vector_id)
        try:
            self.store.write_control_record(
                self._location(f"metadata/{vector_id}.json"), _encode(record)
            )
        except ControlRecordConflictError:
            confirmed = self.fetch([vector_id]).get(vector_id)
            if confirmed is None or any(
                confirmed["fields"].get(k) != v for k, v in immutable.items()
            ):
                raise DataInvariantError("concurrent Faiss vector publication conflicts") from None
        self._dataset_ids.clear()

    def _mutate(self, key: str, mutation: Callable[[dict[str, Any]], None]) -> None:
        # CAS contention does not authorize silently skipping a metadata publication.
        for _ in range(32):
            current = self._load_control(key)
            raw, version = ({}, None) if current is None else current
            mutation(raw)
            try:
                for guard in (self._vector_write_guard, self.mutation_guard):
                    if guard is not None:
                        guard()
                self.store.write_control_record(
                    self._location(key), _encode(raw), expected_version=version
                )
                return
            except ControlRecordConflictError:
                continue
        raise RuntimeError("Faiss vector metadata CAS contention exhausted")

    def _register(self, vector_id: str) -> None:
        def add(raw: dict[str, Any]) -> None:
            ids = raw.setdefault("ids", [])
            if not isinstance(ids, list) or any(not isinstance(v, str) for v in ids):
                raise DataInvariantError("Faiss vector discovery bucket is damaged")
            if vector_id not in ids:
                ids.append(vector_id)
                ids.sort()

        self._mutate(f"buckets/{vector_id[4:6]}.json", add)

    def update_metadata(self, vector_id: str, updates: Mapping[str, object]) -> None:
        standard = {
            "dedup_status",
            "duplicate_of_episode_index",
            "task_names",
            "is_ego",
        }
        if not updates or any(
            key not in standard and re.fullmatch(r"meta_[a-z][a-z0-9_]*", key) is None
            for key in updates
        ):
            raise ConfigurationError("Faiss metadata update contains protected fields")
        for key, value in updates.items():
            if key == "task_names" and (
                not isinstance(value, list) or any(not isinstance(v, str) for v in value)
            ):
                raise ConfigurationError("task_names must be a string array")
            if key == "is_ego" and (type(value) not in (bool, int) or value not in {-1, 0, 1}):
                raise ConfigurationError("is_ego must be bool or -1/0/1")
            if key.startswith("meta_") and not (
                type(value) in (str, bool, int)
                or type(value) is float
                and math.isfinite(value)
                or isinstance(value, list)
                and all(isinstance(v, str) for v in value)
            ):
                raise ConfigurationError(
                    "custom vector metadata must be a typed scalar or string array"
                )

        def update(raw: dict[str, Any]) -> None:
            fields = raw.get("fields")
            if not isinstance(fields, dict):
                raise DataInvariantError("cannot update missing Faiss vector")
            self._validate_status({**fields, **updates})
            fields.update(updates)

        self._mutate(f"metadata/{vector_id}.json", update)
        self.metrics["metadata_rpc"] += 1

    def confirm_metadata(
        self, vector_id: str, expected: Mapping[str, object], updates: Mapping[str, object]
    ) -> dict[str, Any]:
        doc = self.fetch([vector_id]).get(vector_id)
        if doc is None or any(
            doc["fields"].get(k) != v for k, v in {**expected, **updates}.items()
        ):
            raise DataInvariantError("Faiss final metadata is not visible")
        return doc

    def iter_documents(
        self, dataset_path: str | None = None, episode_indices: Sequence[int] | None = None
    ) -> Iterable[dict[str, Any]]:
        selected = None if episode_indices is None else set(episode_indices)
        cached = self._dataset_ids.get(dataset_path) if dataset_path is not None else None
        ids: list[str] = list(cached or ())
        if cached is None:
            for bucket in range(256):
                current = self._load_control(f"buckets/{bucket:02x}.json")
                if current is None:
                    continue
                bucket_ids = current[0].get("ids")
                if not isinstance(bucket_ids, list) or any(
                    not isinstance(v, str) for v in bucket_ids
                ):
                    raise DataInvariantError("Faiss discovery bucket is damaged")
                ids.extend(bucket_ids)
        if cached is None and dataset_path is not None:
            # Inspect only small metadata while locating a Dataset. Loading vectors
            # from unrelated Datasets here would turn a local dedup into a corpus read.
            matching = []
            for vector_id in ids:
                current = self._load_control(f"metadata/{vector_id}.json")
                if current is None:
                    continue
                fields = current[0].get("fields")
                if not isinstance(fields, dict):
                    raise DataInvariantError("Faiss vector metadata is damaged")
                if fields.get("dataset_path") == dataset_path:
                    matching.append(vector_id)
            ids = matching
            self._dataset_ids[dataset_path] = tuple(ids)
        if selected is not None:
            selected_ids = []
            for vector_id in ids:
                current = self._load_control(f"metadata/{vector_id}.json")
                if current is not None and current[0]["fields"].get("episode_index") in selected:
                    selected_ids.append(vector_id)
            ids = selected_ids
        documents = self.fetch(ids)
        for doc in documents.values():
            fields = doc["fields"]
            if (dataset_path is None or fields["dataset_path"] == dataset_path) and (
                selected is None or fields["episode_index"] in selected
            ):
                yield doc

    def search(
        self,
        vector: Sequence[float],
        *,
        algorithm_id: str,
        feature_key: str,
        dataset_path: str | None = None,
        final_only: bool = False,
        exclude_ids: Sequence[str] = (),
        limit: int,
        query_filter: Mapping[str, object] | None = None,
    ) -> list[dict[str, Any]]:
        return self._search_documents(
            vector,
            documents=self.iter_documents(dataset_path),
            algorithm_id=algorithm_id,
            feature_key=feature_key,
            dataset_path=dataset_path,
            final_only=final_only,
            exclude_ids=exclude_ids,
            limit=limit,
            query_filter=query_filter,
        )

    def load_dataset_snapshot(self, dataset_path: str) -> FaissDatasetSnapshot:
        """Freeze query metadata for one caller-owned Dataset decision session.

        The caller holds Dataset ownership and discards this view before publication
        or another decision session. Ordinary searches continue reading live metadata.
        """
        self._dataset_ids.pop(dataset_path, None)
        return FaissDatasetSnapshot(self, dataset_path, tuple(self.iter_documents(dataset_path)))

    def _search_documents(
        self,
        vector: Sequence[float],
        *,
        documents: Iterable[dict[str, Any]],
        algorithm_id: str,
        feature_key: str,
        dataset_path: str | None,
        final_only: bool,
        exclude_ids: Sequence[str],
        limit: int,
        query_filter: Mapping[str, object] | None,
    ) -> list[dict[str, Any]]:
        if type(limit) is not int or limit <= 0:
            raise ConfigurationError("Faiss search limit must be a positive integer")
        if not vector or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector):
            raise DataInvariantError("Faiss query must be a finite nonempty vector")
        try:
            faiss, np = import_module("faiss"), import_module("numpy")
        except ModuleNotFoundError as error:
            raise ConfigurationError("Faiss search requires the optional faiss extra") from error
        docs = [
            doc
            for doc in documents
            if doc["fields"]["algorithm_id"] == algorithm_id
            and doc["fields"]["feature_key"] == feature_key
        ]
        self.metrics["query_rpc"] += 1
        if not docs:
            return []
        docs.sort(key=lambda doc: doc["id"])
        if any(doc["fields"]["dimension"] != len(vector) for doc in docs):
            raise DataInvariantError("Faiss query dimension differs from its algorithm vectors")
        ids = tuple(doc["id"] for doc in docs)
        cache_key = (algorithm_id, feature_key, dataset_path)
        cached_index = self._indexes.get(cache_key)
        if cached_index is None or cached_index[0] != ids:
            index = faiss.IndexFlatIP(len(vector))
            index.add(np.asarray([doc["vector"] for doc in docs], dtype="float32"))
            self._indexes[cache_key] = (ids, index)
        else:
            index = cached_index[1]
        count = min(limit, len(docs))
        while True:
            scores, positions = index.search(np.asarray([vector], dtype="float32"), count)
            matches = [
                {
                    "id": docs[int(position)]["id"],
                    "fields": docs[int(position)]["fields"],
                    "score": float(score),
                }
                for score, position in zip(scores[0], positions[0], strict=True)
                if docs[int(position)]["id"] not in exclude_ids
                and (not final_only or docs[int(position)]["fields"]["dedup_status"] == 1)
                and _matches_filter(docs[int(position)]["fields"], query_filter)
            ]
            if len(matches) >= limit or count == len(docs):
                return sorted(matches, key=lambda item: (-item["score"], item["id"]))[:limit]
            count = min(len(docs), count * 2)


class FaissDatasetSnapshot:
    """A local query view; it never serves Global reference eligibility."""

    def __init__(
        self,
        store: ReusableFaissVectorStore,
        dataset_path: str,
        documents: tuple[dict[str, Any], ...],
    ) -> None:
        self._store, self.dataset_path, self._documents = store, dataset_path, documents

    def search(
        self,
        vector: Sequence[float],
        *,
        algorithm_id: str,
        feature_key: str,
        exclude_ids: Sequence[str] = (),
        limit: int,
        query_filter: Mapping[str, object] | None = None,
    ) -> list[dict[str, Any]]:
        return self._store._search_documents(
            vector,
            documents=self._documents,
            algorithm_id=algorithm_id,
            feature_key=feature_key,
            dataset_path=self.dataset_path,
            final_only=False,
            exclude_ids=exclude_ids,
            limit=limit,
            query_filter=query_filter,
        )


def _matches_filter(fields: Mapping[str, object], expression: Mapping[str, object] | None) -> bool:
    if expression is None:
        return True
    for logic in ("all", "any"):
        if logic in expression:
            children = expression[logic]
            if set(expression) != {logic} or not isinstance(children, list) or not children:
                raise ConfigurationError("Faiss query_filter logical groups require conditions")
            values = [_matches_filter(fields, child) for child in children]
            return all(values) if logic == "all" else any(values)
    if set(expression) != {"field", "op", "value"} or not isinstance(expression["field"], str):
        raise ConfigurationError("Faiss query_filter requires field/op/value")
    field, op, wanted = expression["field"], expression["op"], expression["value"]
    if field not in fields:
        raise ConfigurationError(f"Faiss query_filter field is unavailable: {field}")
    actual = fields[field]
    if op in {"in", "not_in", "contains_any"}:
        if not isinstance(wanted, list) or not wanted:
            raise ConfigurationError("Faiss set filter requires a nonempty list")
        if op == "contains_any":
            if not isinstance(actual, list):
                raise ConfigurationError("contains_any requires an array field")
            return any(value in actual for value in wanted)
        return (actual in wanted) if op == "in" else (actual not in wanted)
    if op == "eq":
        return actual == wanted
    if op == "ne":
        return actual != wanted
    if (
        op in {"lt", "le", "gt", "ge"}
        and type(actual) in (int, float)
        and type(wanted) in (int, float)
    ):
        a, b = cast(float, actual), cast(float, wanted)
        return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[op]
    raise ConfigurationError("unsupported Faiss query_filter operation/types")


ReusableFaissFactory = Callable[[], ReusableFaissVectorStore]
