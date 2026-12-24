"""Run-scoped Ray actors for direct per-dataset Faiss indexing."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

try:
    import ray
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "Ray Faiss indexing requires the 'ray' extra: pip install 'roboflywheel-recipe[ray,faiss]'"
    ) from error

from recipe.common.core.errors import ConfigurationError, ContractError, DataInvariantError
from recipe.common.core.tasks import DatasetTaskPlan
from recipe.common.storage import (
    ArtifactRef,
    ArtifactStore,
    ControlRecordConflictError,
    StorageNotFoundError,
    StorageRole,
)
from recipe.govern.vector.faiss_index import (
    EMPTY_FAISS_INDEX_FINGERPRINT,
    FaissDatasetIndex,
    FaissDatasetPlan,
    FaissIndexManifest,
    FaissIndexPublication,
    FaissIndexReader,
    FaissSearchHit,
    FaissVectorRecord,
    StagedFaissIndex,
    commit_faiss_manifest,
    load_faiss_manifest,
    normalize_faiss_operator_metadata,
)

if TYPE_CHECKING:
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource

FAISS_ACTOR_NAMESPACE = "roboflywheel_curator_faiss"

_LOGGER = logging.getLogger(__name__)
_GLOBAL_REGISTRY_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class _GlobalRegistryLease:
    fingerprint: str
    generation: int
    version: str
    manifest_refs: tuple[ArtifactRef, ...]


def faiss_actor_name(run_id: str, dataset_id: str) -> str:
    """Return the stable Ray name for one run/dataset writer."""

    for name, value in (("run_id", run_id), ("dataset_id", dataset_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    digest = hashlib.sha256(f"{run_id}\0{dataset_id}".encode()).hexdigest()[:24]
    return f"faiss-{digest}"


def decode_episode_submission(
    payload: dict[str, object],
) -> tuple[str, tuple[FaissVectorRecord, ...], dict[str, str]]:
    """Decode one JSON-compatible worker submission into Task 1 records."""

    if not isinstance(payload, dict):
        raise TypeError("episode submission must be a dict")
    required = {
        "episode_uid",
        "source_order",
        "vectors",
        "failures",
        "index_fingerprint",
        "index_metadata",
    }
    if set(payload) != required:
        raise ValueError("episode submission must use the exact schema")
    episode_uid = payload["episode_uid"]
    source_order = payload["source_order"]
    vectors = payload["vectors"]
    failures = payload["failures"]
    if not isinstance(episode_uid, str) or not episode_uid.strip():
        raise ValueError("episode_uid must be a non-empty string")
    if not isinstance(source_order, int) or isinstance(source_order, bool) or source_order < 0:
        raise ValueError("source_order must be a non-negative integer")
    if not isinstance(vectors, Mapping):
        raise TypeError("vectors must be a mapping")
    if not isinstance(failures, Mapping):
        raise TypeError("failures must be a mapping")
    records: list[FaissVectorRecord] = []
    for stream, values in vectors.items():
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("vector stream must be a non-empty string")
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            raise TypeError("vector values must be a sequence")
        records.append(FaissVectorRecord(episode_uid, source_order, stream, tuple(values)))
    decoded_failures: dict[str, str] = {}
    for stream, error_code in failures.items():
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("failure stream must be a non-empty string")
        if not isinstance(error_code, str) or not error_code.strip():
            raise ValueError("failure error_code must be a non-empty string")
        decoded_failures[stream] = error_code
    return episode_uid, tuple(records), decoded_failures


def _set_faiss_threads() -> None:
    try:
        faiss = import_module("faiss")
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "Faiss indexing requires the roboflywheel-recipe[faiss] extra"
        ) from error
    faiss.omp_set_num_threads(1)


class _FaissActorImpl:
    def __init__(
        self,
        plan: FaissDatasetPlan,
        artifact_store_factory: Callable[[], ArtifactStore],
    ) -> None:
        _set_faiss_threads()
        self._plan = plan
        self._artifact_store_factory = artifact_store_factory
        self._scratch = tempfile.TemporaryDirectory(prefix="recipe-faiss-")
        self._index: FaissDatasetIndex | None = FaissDatasetIndex(plan, self._scratch.name)
        self._index_fingerprint: str | None = None
        self._index_metadata: Mapping[str, object] | None = None

    def get_plan(self) -> FaissDatasetPlan:
        return self._plan

    def submit_episode(self, payload: dict[str, object]) -> dict[str, int]:
        episode_uid, vectors, failures = decode_episode_submission(payload)
        fingerprint = payload["index_fingerprint"]
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise ValueError("index_fingerprint must be a non-empty string")
        if self._index_fingerprint is not None and fingerprint != self._index_fingerprint:
            raise ConfigurationError("index fingerprint differs from the first submission")
        metadata = normalize_faiss_operator_metadata(
            payload["index_metadata"],
            operator_fingerprint=fingerprint,
            expected_episode_uids=self._plan.expected_episode_uids,
        )
        if self._index_metadata is not None and metadata != self._index_metadata:
            raise ConfigurationError("index metadata differs from the first submission")
        if self._index is None:
            raise ContractError("Faiss actor is closed")
        result = self._index.submit_episode(episode_uid, vectors, failures)
        if self._index_fingerprint is None:
            self._index_fingerprint = fingerprint
            self._index_metadata = metadata
        return result

    def stage(self) -> dict[str, object]:
        if self._index is None:
            raise ContractError("Faiss actor is closed")
        if self._index_fingerprint is None:
            if self._plan.expected_episode_uids:
                raise ContractError("Faiss operator descriptor is not bound")
            fingerprint = EMPTY_FAISS_INDEX_FINGERPRINT
            metadata = None
        else:
            fingerprint = self._index_fingerprint
            metadata = self._index_metadata
        return _encode_staged(
            self._index.stage(
                self._artifact_store_factory(),
                operator_fingerprint=fingerprint,
                operator_metadata=metadata,
            )
        )

    def close(self) -> None:
        if self._index is None:
            return
        self._index = None
        self._scratch.cleanup()


_FaissActor = cast(
    Any,
    cast(Any, ray.remote)(num_cpus=0, max_concurrency=1)(_FaissActorImpl),
)


class FaissIndexCoordinator:
    def __init__(
        self,
        run_id: str,
        artifact_store_factory: Callable[[], ArtifactStore],
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if not callable(artifact_store_factory):
            raise TypeError("artifact_store_factory must be callable")
        self.run_id = run_id
        self._artifact_store_factory = artifact_store_factory
        self._plans: dict[str, FaissDatasetPlan] = {}
        self._actors: dict[str, Any] = {}
        self._global_registry_leases: dict[str, _GlobalRegistryLease] = {}
        self.publications: tuple[FaissIndexPublication, ...] = ()

    @property
    def plans(self) -> tuple[FaissDatasetPlan, ...]:
        return tuple(sorted(self._plans.values(), key=lambda plan: plan.dataset_id))

    def prepare(self, plans: Iterable[DatasetTaskPlan]) -> None:
        self._start(self._prepare_plans(plans))

    def prepare_task_source(self, source: TaskPlanSource) -> None:
        prepared: dict[str, FaissDatasetPlan] = {}
        dataset_ids: set[str] = set()
        for manifest in source.manifests:
            plan = FaissDatasetPlan(
                dataset_id=manifest.dataset_id,
                dataset_uri=manifest.dataset_uri,
                run_id=self.run_id,
                expected_episode_uids=tuple(
                    ref.episode_uid
                    for task in source.iter_dataset_tasks(manifest)
                    for ref in task.episode_refs
                ),
            )
            if plan.dataset_uri in prepared or plan.dataset_id in dataset_ids:
                raise DataInvariantError("dataset plans must have unique identities")
            prepared[plan.dataset_uri] = plan
            dataset_ids.add(plan.dataset_id)
        self._start(prepared)

    def _start(self, prepared: dict[str, FaissDatasetPlan]) -> None:
        if not ray.is_initialized():
            raise ContractError("Faiss coordinator requires an initialized Ray cluster")
        if self._actors and prepared != self._plans:
            raise ConfigurationError("Faiss coordinator is already prepared with a different plan")
        self._plans = prepared
        try:
            for plan in self.plans:
                actor = _FaissActor.options(
                    name=faiss_actor_name(self.run_id, plan.dataset_id),
                    namespace=FAISS_ACTOR_NAMESPACE,
                    lifetime="detached",
                    get_if_exists=True,
                ).remote(plan, self._artifact_store_factory)
                if ray.get(actor.get_plan.remote()) != plan:
                    raise ConfigurationError(
                        f"actor for dataset {plan.dataset_id!r} has a different dataset plan"
                    )
                self._actors[plan.dataset_uri] = actor
        except BaseException:
            self.shutdown()
            raise

    def _prepare_plans(self, plans: Iterable[DatasetTaskPlan]) -> dict[str, FaissDatasetPlan]:
        result: dict[str, FaissDatasetPlan] = {}
        dataset_ids: set[str] = set()
        for item in plans:
            if not isinstance(item, DatasetTaskPlan):
                raise TypeError("plans must contain DatasetTaskPlan values")
            plan = FaissDatasetPlan(
                dataset_id=item.manifest.dataset_id,
                dataset_uri=item.manifest.dataset_uri,
                run_id=self.run_id,
                expected_episode_uids=tuple(ref.episode_uid for ref in item.episode_refs),
            )
            if plan.dataset_uri in result or plan.dataset_id in dataset_ids:
                raise DataInvariantError("dataset plans must have unique identities")
            result[plan.dataset_uri] = plan
            dataset_ids.add(plan.dataset_id)
        return result

    def submit_episode(
        self,
        dataset_uri: str,
        episode_uid: str,
        source_order: int,
        vectors: Mapping[str, Sequence[float]],
        failures: Mapping[str, str],
        index_fingerprint: str,
        index_metadata: Mapping[str, object],
    ) -> dict[str, int]:
        actor = self._actors.get(dataset_uri)
        if actor is None:
            raise ContractError(f"Faiss actor is unavailable for dataset_uri={dataset_uri!r}")
        payload: dict[str, object] = {
            "episode_uid": episode_uid,
            "source_order": source_order,
            "vectors": dict(vectors),
            "failures": dict(failures),
            "index_fingerprint": index_fingerprint,
            "index_metadata": dict(index_metadata),
        }
        return cast(dict[str, int], ray.get(actor.submit_episode.remote(payload)))

    def stage(self) -> tuple[StagedFaissIndex, ...]:
        staged: list[StagedFaissIndex] = []
        for plan in self.plans:
            actor = self._actors.get(plan.dataset_uri)
            if actor is None:
                raise ContractError(f"Faiss actor is missing for dataset {plan.dataset_id!r}")
            item = _decode_staged(ray.get(actor.stage.remote()))
            if item.plan != plan:
                raise DataInvariantError("Faiss actor staged an unexpected dataset plan")
            staged.append(item)
        return tuple(staged)

    def compute_global_dedup(
        self,
        staged: Iterable[StagedFaissIndex],
        *,
        threshold: float,
    ) -> dict[str, dict[str, dict[str, object]]]:
        """Query every registered historical shard and earlier current Episode."""

        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 < float(threshold) <= 1
        ):
            raise ValueError("global dedup threshold must be in (0, 1]")
        ordered = tuple(sorted(staged, key=lambda item: item.plan.dataset_id))
        if tuple(item.plan for item in ordered) != self.plans:
            raise DataInvariantError("staged Faiss indexes do not match the prepared plans")
        store = self._artifact_store_factory()
        manifests = tuple(item.to_manifest() for item in ordered)
        patches = {
            manifest.dataset_uri: {
                episode_uid: _missing_dedup_patch(float(threshold))
                for episode_uid in manifest.expected_episode_uids
            }
            for manifest in manifests
        }
        grouped: dict[str, list[FaissIndexManifest]] = {}
        for manifest in manifests:
            if manifest.vector_count:
                grouped.setdefault(manifest.operator_fingerprint, []).append(manifest)

        for fingerprint, current in sorted(grouped.items()):
            current.sort(key=lambda item: item.dataset_uri)
            lease = self._acquire_global_registry(store, fingerprint)
            historical = tuple(load_faiss_manifest(ref, store) for ref in lease.manifest_refs)
            if any(item.operator_fingerprint != fingerprint for item in historical):
                raise DataInvariantError("global Faiss registry crosses embedding fingerprints")
            all_manifests = (*historical, *current)
            dimensions = {item.dimension for item in all_manifests if item.vector_count}
            if len(dimensions) != 1:
                raise DataInvariantError(
                    "global Faiss registry contains incompatible embedding dimensions"
                )
            with ExitStack() as stack:
                historical_readers = [
                    stack.enter_context(FaissIndexReader(item, store)) for item in historical
                ]
                current_readers = [
                    stack.enter_context(FaissIndexReader(item, store)) for item in current
                ]
                vectors = (
                    (reader.manifest, vector)
                    for reader in current_readers
                    for vector in reader.iter_vectors()
                )
                episode_matches: dict[
                    tuple[str, str],
                    tuple[tuple[object, ...], FaissSearchHit, str],
                ] = {}
                for manifest, vector in vectors:
                    identity = (manifest.dataset_uri, vector.episode_uid)
                    current_order = (
                        manifest.dataset_uri,
                        vector.source_order,
                        vector.episode_uid,
                    )
                    selected: tuple[tuple[object, ...], FaissSearchHit, str] | None = None
                    for shard_index, reader in enumerate((*historical_readers, *current_readers)):
                        is_historical = shard_index < len(historical_readers)
                        for hit in reader.search(vector.vector):
                            if (
                                hit.stream != vector.stream
                                or (
                                    hit.dataset_uri,
                                    hit.episode_uid,
                                )
                                == identity
                            ):
                                continue
                            hit_order = (
                                hit.dataset_uri,
                                hit.source_order,
                                hit.episode_uid,
                            )
                            if not is_historical and hit_order >= current_order:
                                continue
                            if hit.score < float(threshold):
                                continue
                            candidate = (
                                (
                                    0 if is_historical else 1,
                                    shard_index,
                                    *hit_order,
                                    hit.stream,
                                ),
                                hit,
                                reader.manifest.run_id,
                            )
                            if selected is None or candidate[0] < selected[0]:
                                selected = candidate
                    if selected is not None:
                        existing = episode_matches.get(identity)
                        if existing is None or selected[0] < existing[0]:
                            episode_matches[identity] = selected
                    patches[manifest.dataset_uri][vector.episode_uid] = _unique_dedup_patch(
                        float(threshold)
                    )
                for (dataset_uri, episode_uid), (_, hit, run_id) in episode_matches.items():
                    patches[dataset_uri][episode_uid] = _duplicate_dedup_patch(
                        hit,
                        canonical_run_id=run_id,
                        threshold=float(threshold),
                    )
        return patches

    def _acquire_global_registry(
        self,
        store: ArtifactStore,
        fingerprint: str,
    ) -> _GlobalRegistryLease:
        existing = self._global_registry_leases.get(fingerprint)
        if existing is not None:
            return existing
        location = store.resolve(
            f"roboflywheel/operators/faiss/global/{fingerprint}/registry.json",
            role=StorageRole.ARTIFACT,
        )
        try:
            current = store.read_control_record(location)
        except StorageNotFoundError:
            version = None
            generation = 0
            active_run_id = None
            refs: tuple[ArtifactRef, ...] = ()
        else:
            version = current.version
            generation, active_run_id, refs = _decode_global_registry(
                current.payload,
                fingerprint=fingerprint,
            )
        if active_run_id not in (None, self.run_id):
            raise ContractError(
                f"global Faiss dedup is already being finalized by run_id={active_run_id!r}"
            )
        if active_run_id is None:
            payload = _encode_global_registry(
                fingerprint=fingerprint,
                generation=generation,
                active_run_id=self.run_id,
                manifest_refs=refs,
            )
            try:
                next_version = store.write_control_record(
                    location,
                    payload,
                    expected_version=version,
                )
            except ControlRecordConflictError as error:
                raise ContractError(
                    "global Faiss dedup registry changed while acquiring its writer lease"
                ) from error
        else:
            assert version is not None
            next_version = version
        lease = _GlobalRegistryLease(fingerprint, generation, next_version, refs)
        self._global_registry_leases[fingerprint] = lease
        return lease

    def commit(self, staged: Iterable[StagedFaissIndex]) -> tuple[FaissIndexPublication, ...]:
        ordered = tuple(sorted(staged, key=lambda item: item.plan.dataset_id))
        if tuple(item.plan for item in ordered) != self.plans:
            raise DataInvariantError("staged Faiss indexes do not match the prepared plans")
        store = self._artifact_store_factory()
        self.publications = tuple(commit_faiss_manifest(item, store) for item in ordered)
        self._commit_global_registries(store)
        return self.publications

    def _commit_global_registries(self, store: ArtifactStore) -> None:
        for fingerprint, lease in sorted(self._global_registry_leases.items()):
            additions = tuple(
                item.manifest_ref
                for item in self.publications
                if item.manifest.operator_fingerprint == fingerprint and item.manifest.vector_count
            )
            refs = list(lease.manifest_refs)
            seen_uris = {ref.location.uri for ref in refs}
            for ref in additions:
                if ref.location.uri not in seen_uris:
                    refs.append(ref)
                    seen_uris.add(ref.location.uri)
            location = store.resolve(
                f"roboflywheel/operators/faiss/global/{fingerprint}/registry.json",
                role=StorageRole.ARTIFACT,
            )
            payload = _encode_global_registry(
                fingerprint=fingerprint,
                generation=lease.generation + 1,
                active_run_id=None,
                manifest_refs=tuple(refs),
            )
            try:
                store.write_control_record(
                    location,
                    payload,
                    expected_version=lease.version,
                )
            except ControlRecordConflictError as error:
                raise ContractError("global Faiss dedup registry changed before commit") from error
        self._global_registry_leases.clear()

    def shutdown(self) -> None:
        actors = tuple(self._actors.values())
        self._actors.clear()
        for actor in actors:
            try:
                ray.get(actor.close.remote(), timeout=30)
            except Exception:
                _LOGGER.warning("failed to close Faiss actor", exc_info=True)
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                _LOGGER.warning("failed to kill Faiss actor", exc_info=True)


def _missing_dedup_patch(threshold: float) -> dict[str, object]:
    return {
        "attributes": {
            "embedding_dedup_is_duplicate": False,
            "embedding_dedup_threshold": threshold,
        },
        "scores": {},
        "tags": ["embedding_dedup_evaluated", "embedding_dedup_embedding_missing"],
    }


def _unique_dedup_patch(threshold: float) -> dict[str, object]:
    return {
        "attributes": {
            "embedding_dedup_is_duplicate": False,
            "embedding_dedup_threshold": threshold,
        },
        "scores": {},
        "tags": ["embedding_dedup_evaluated", "embedding_dedup_unique"],
    }


def _duplicate_dedup_patch(
    hit: FaissSearchHit,
    *,
    canonical_run_id: str,
    threshold: float,
) -> dict[str, object]:
    return {
        "attributes": {
            "embedding_dedup_is_duplicate": True,
            "embedding_dedup_threshold": threshold,
            "embedding_duplicate_of_dataset_uri": hit.dataset_uri,
            "embedding_duplicate_of_episode_uid": hit.episode_uid,
            "embedding_duplicate_of_run_id": canonical_run_id,
            "embedding_duplicate_stream": hit.stream,
        },
        "scores": {"embedding_duplicate_similarity": hit.score},
        "tags": ["embedding_dedup_evaluated", "embedding_duplicate"],
    }


def _encode_global_registry(
    *,
    fingerprint: str,
    generation: int,
    active_run_id: str | None,
    manifest_refs: tuple[ArtifactRef, ...],
) -> bytes:
    document = {
        "active_run_id": active_run_id,
        "embedding_fingerprint": fingerprint,
        "generation": generation,
        "manifest_refs": [ref.to_dict() for ref in manifest_refs],
        "schema_version": _GLOBAL_REGISTRY_SCHEMA_VERSION,
    }
    return (
        json.dumps(document, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")


def _decode_global_registry(
    payload: bytes,
    *,
    fingerprint: str,
) -> tuple[int, str | None, tuple[ArtifactRef, ...]]:
    try:
        raw = json.loads(payload)
        if not isinstance(raw, dict) or set(raw) != {
            "active_run_id",
            "embedding_fingerprint",
            "generation",
            "manifest_refs",
            "schema_version",
        }:
            raise ValueError("registry fields")
        if raw["schema_version"] != _GLOBAL_REGISTRY_SCHEMA_VERSION:
            raise ValueError("schema_version")
        if raw["embedding_fingerprint"] != fingerprint:
            raise ValueError("embedding_fingerprint")
        generation = raw["generation"]
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise ValueError("generation")
        active_run_id = raw["active_run_id"]
        if active_run_id is not None and (
            not isinstance(active_run_id, str) or not active_run_id.strip()
        ):
            raise ValueError("active_run_id")
        refs = raw["manifest_refs"]
        if not isinstance(refs, list) or any(not isinstance(item, dict) for item in refs):
            raise ValueError("manifest_refs")
        decoded = tuple(ArtifactRef.from_dict(item) for item in refs)
        if len({ref.location.uri for ref in decoded}) != len(decoded):
            raise ValueError("duplicate manifest_refs")
        return generation, active_run_id, decoded
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise DataInvariantError(f"invalid global Faiss registry: {error}") from error


def _encode_staged(staged: StagedFaissIndex) -> dict[str, object]:
    return {
        "plan": staged.plan,
        "index_ref": staged.index_ref.to_dict(),
        "mapping_ref": staged.mapping_ref.to_dict(),
        "dimension": staged.dimension,
        "vector_count": staged.vector_count,
        "completed_episode_uids": list(staged.completed_episode_uids),
        "failed_episode_uids": list(staged.failed_episode_uids),
        "operator_fingerprint": staged.operator_fingerprint,
        "operator_metadata": (
            None if staged.operator_metadata is None else dict(staged.operator_metadata)
        ),
        "dependency_versions": dict(staged.dependency_versions),
        "manifest_key": staged.manifest_key,
    }


def _decode_staged(payload: object) -> StagedFaissIndex:
    if not isinstance(payload, dict):
        raise DataInvariantError("Faiss actor returned an invalid staged index")
    try:
        plan = payload["plan"]
        if not isinstance(plan, FaissDatasetPlan):
            raise TypeError("plan")
        return StagedFaissIndex(
            plan=plan,
            index_ref=ArtifactRef.from_dict(cast(dict[str, object], payload["index_ref"])),
            mapping_ref=ArtifactRef.from_dict(cast(dict[str, object], payload["mapping_ref"])),
            dimension=cast(int, payload["dimension"]),
            vector_count=cast(int, payload["vector_count"]),
            completed_episode_uids=tuple(cast(list[str], payload["completed_episode_uids"])),
            failed_episode_uids=tuple(cast(list[str], payload["failed_episode_uids"])),
            operator_fingerprint=cast(str, payload["operator_fingerprint"]),
            operator_metadata=cast(dict[str, object] | None, payload["operator_metadata"]),
            dependency_versions=cast(dict[str, str], payload["dependency_versions"]),
            manifest_key=cast(str, payload["manifest_key"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise DataInvariantError("Faiss actor returned an invalid staged index") from error
