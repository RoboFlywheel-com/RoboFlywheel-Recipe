"""Framework-owned Episode Dataset publication boundary."""

from __future__ import annotations

import logging
import os
import socket
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from recipe.common.core.dataset_outputs import DatasetOutputValue, EpisodePublicationResult
from recipe.common.core.errors import ContractError, DataInvariantError, DatasetPublicationHardError
from recipe.common.core.fields import EpisodeFields
from recipe.common.core.models import Episode, EpisodeActivity, GovernanceOutcome, GovernanceRecord
from recipe.common.core.stage import Stage, StageRole
from recipe.common.core.tasks import EpisodeTask
from recipe.common.storage import (
    ArtifactConflictError,
    ArtifactRef,
    ArtifactState,
    OutputKind,
    OutputRouter,
    ProducerIdentity,
    RetryableStorageError,
    StorageBackend,
    StorageError,
    StoragePreconditionFailedError,
    StorageProviderRegistry,
    StorageRole,
    StoreSet,
    VerificationLevel,
    join_uri,
)
from recipe.common.storage._io import compute_file_identity
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.common.storage.download import download_frozen_artifact
from recipe.deployment import FrozenDeploymentView, build_worker_stores
from recipe.govern.materialization import (
    DatasetMaterializationFormat,
    DatasetMaterializationPlan,
    MaterializationEpisodePlan,
)

logger = logging.getLogger(__name__)


def _stage_media_outputs(
    outputs: tuple[DatasetOutputValue, ...],
    *,
    root: Path,
    episode_uid: str,
    stores: StoreSet,
) -> tuple[DatasetOutputValue, ...]:
    staged: list[DatasetOutputValue] = []
    for output in outputs:
        ref = output.artifact_ref
        if ref is None or ref.location.backend is StorageBackend.POSIX:
            staged.append(output)
            continue
        _, store = stores.source_set.select_for_uri(ref.location.uri)
        source = store.parse_location(ref.location.uri, role=StorageRole.ARTIFACT)
        observed = store.stat(source)
        if ref.version is not None and ref.version != observed.version:
            raise StoragePreconditionFailedError(
                f"Stage media version changed before publication: {ref.location.uri}"
            )
        if (
            ref.identity is not None or ref.version is not None
        ) and ref.size_bytes != observed.size_bytes:
            raise StoragePreconditionFailedError(
                f"Stage media size changed before publication: {ref.location.uri}"
            )
        if ref.sha256 is not None and observed.sha256 is not None and ref.sha256 != observed.sha256:
            raise StoragePreconditionFailedError(
                f"Stage media checksum changed before publication: {ref.location.uri}"
            )
        frozen = replace(
            ref,
            size_bytes=observed.size_bytes,
            sha256=ref.sha256 or observed.sha256,
            version=ref.version or observed.version,
        )
        suffix = PurePosixPath(unquote(urlsplit(ref.location.uri).path)).suffix
        target = root / "staged-media" / episode_uid / f"{output.key}{suffix}"
        download_frozen_artifact(frozen, source_store=store, target_path=target)
        staged.append(replace(output, media_path=str(target), artifact_ref=None))
    return tuple(staged)


@dataclass(frozen=True, slots=True)
class _DatasetWorkerPlan:
    plan: DatasetMaterializationPlan
    materializer: DatasetMaterializationFormat
    source_info: object


def _commit_worker_file(
    *,
    store: StoreSet,
    target_uri: str,
    relative: PurePosixPath,
    local_path: Path,
    run_id: str,
    stage_name: str,
    episode_uid: str,
    kind: str = "dataset_file",
    max_attempts: int = 3,
) -> ArtifactRef:
    _, target_store = store.select_for_uri(target_uri)
    target = target_store.parse_location(
        join_uri(target_uri, relative.as_posix()), role=StorageRole.ARTIFACT
    )
    identity = compute_file_identity(local_path)
    producer = ProducerIdentity(run_id=run_id, stage_name=stage_name, task_id=episode_uid)
    for attempt in range(1, max_attempts + 1):
        try:
            try:
                ref = target_store.commit_file(
                    local_path, target, identity, kind=kind, producer=producer
                )
            except (ArtifactConflictError, StoragePreconditionFailedError) as error:
                raise DatasetPublicationHardError(
                    f"Dataset payload identity conflicts at {relative.as_posix()}"
                ) from error
            if not target_store.verify(ref, level=VerificationLevel.IDENTITY).valid:
                raise DatasetPublicationHardError(
                    f"Dataset payload identity verification failed: {relative.as_posix()}"
                )
            logger.info(
                "dataset payload committed run_id=%s episode_uid=%s stage=%s uri=%s "
                "size_bytes=%d worker_host=%s worker_pid=%d",
                run_id,
                episode_uid,
                stage_name,
                ref.location.uri,
                ref.size_bytes,
                socket.gethostname(),
                os.getpid(),
            )
            return ref
        except (RetryableStorageError, OSError):
            if attempt == max_attempts:
                raise
            time.sleep(min(0.1 * 2 ** (attempt - 1), 1.0))
    raise AssertionError("Dataset upload retry loop ended without a result")


class EpisodeDatasetSink(Stage[EpisodeTask, EpisodeTask]):
    """Independent physical Stage between business Operators and Governance Writer."""

    def __init__(self, *, name: str = "dataset_sink") -> None:
        super().__init__(name=name, role=StageRole.PROCESSOR, fusion_barrier=True)
        self._configured = False
        self._run_id = ""
        self._plans: dict[str, _DatasetWorkerPlan] = {}
        self._deployment: FrozenDeploymentView | None = None
        self._registry: StorageProviderRegistry | None = None
        self._stores: StoreSet | None = None

    def configure(
        self,
        *,
        run_id: str,
        plans: dict[str, _DatasetWorkerPlan],
        deployment: FrozenDeploymentView,
        registry: StorageProviderRegistry,
    ) -> None:
        if self._configured:
            raise ContractError("Episode Dataset Sink may only be configured once")
        self._run_id = run_id
        self._plans = plans
        self._deployment = deployment
        self._registry = registry
        self._configured = True

    def __getstate__(self) -> dict[str, object]:
        state = dict(self.__dict__)
        state["_stores"] = None
        return state

    def _worker_stores(self) -> StoreSet:
        if self._stores is None:
            if self._deployment is None or self._registry is None:
                raise ContractError("Episode Dataset Sink lacks frozen Worker storage")
            stores = build_worker_stores(self._deployment, storage_registry=self._registry)
            if stores is None:
                raise ContractError("Episode Dataset Sink requires Worker stores")
            self._stores = stores
        return self._stores

    def process(self, task: EpisodeTask) -> EpisodeTask:
        if not self._configured:
            raise ContractError("Episode Dataset Sink has not been configured")
        stores = self._worker_stores()
        results = []
        prior = {item.episode_uid: item for item in task.publication_results}
        for episode in task.episodes:
            worker_plan = self._plans.get(episode.source_ref.dataset_uri)
            if worker_plan is None:
                raise DatasetPublicationHardError(
                    "Episode Dataset Sink lacks a frozen Dataset plan"
                )
            result = prior.get(episode.episode_uid)
            if result is None:
                try:
                    result = self._publish_episode(episode, worker_plan, stores)
                except DataInvariantError as error:
                    raise DatasetPublicationHardError(str(error)) from error
                except StoragePreconditionFailedError as error:
                    raise DatasetPublicationHardError(str(error)) from error
                except (OSError, StorageError) as error:
                    result = self._failure_result(episode, worker_plan, error)
            results.append(result)
            if result.status == "failed":
                episode.activity = EpisodeActivity.INACTIVE
                episode.governance.append(
                    GovernanceRecord(self.name, GovernanceOutcome.FAILED, result.error)
                )
        task.publication_results = tuple(results)
        for episode, result in zip(task.episodes, results, strict=True):
            if result.status == "committed":
                # The terminal Writer consumes receipts and provenance after payload commit.
                episode.fields = EpisodeFields()
                episode.dataset_outputs = {
                    key: output
                    for key, output in episode.dataset_outputs.items()
                    if output.is_media or output.fallback is not None
                }
        return task

    def _failure_result(
        self, episode: Episode, worker_plan: _DatasetWorkerPlan, error: Exception
    ) -> EpisodePublicationResult:
        plan = worker_plan.plan
        episode_plan = worker_plan.materializer.worker_episode_plan(
            plan, episode, source_info=worker_plan.source_info
        )
        expected = self._expected_paths(episode_plan)
        return EpisodePublicationResult(
            run_id=self._run_id,
            dataset_id=plan.dataset_id,
            dataset_uri=plan.dataset_uri,
            episode_uid=episode.episode_uid,
            plan_fingerprint=plan.fingerprint,
            status="failed",
            expected_paths=expected,
            source_objects=self._source_objects(episode),
            error=str(error) or type(error).__name__,
        )

    @staticmethod
    def _expected_paths(episode_plan: MaterializationEpisodePlan) -> tuple[str, ...]:
        return tuple(
            sorted(
                (
                    episode_plan.data_key.as_posix(),
                    *(path.as_posix() for _, path in episode_plan.video_keys),
                )
            )
        )

    @staticmethod
    def _source_objects(
        episode: Episode,
    ) -> tuple[tuple[str, str, int, str | None], ...]:
        source = episode.source_ref
        objects = list(source.media_refs)
        if (
            source.data_path is not None
            and source.data_version is not None
            and source.data_size_bytes is not None
        ):
            objects.append(
                (
                    source.data_path,
                    source.data_version,
                    source.data_size_bytes,
                    source.data_sha256,
                )
            )
        return tuple(sorted(objects))

    def publish_stage_media(self, task: EpisodeTask, *, stage_name: str) -> EpisodeTask:
        """Commit local Stage media before the producing physical Stage returns."""

        if not self._configured:
            raise ContractError("Stage media publisher has not been configured")
        stores = self._worker_stores()
        failures = {item.episode_uid: item for item in task.publication_results}
        for episode in task.episodes:
            if episode.episode_uid in failures:
                continue
            worker_plan = self._plans.get(episode.source_ref.dataset_uri)
            if worker_plan is None:
                raise DatasetPublicationHardError("Stage media publisher lacks Dataset plan")
            episode_plan = worker_plan.materializer.worker_episode_plan(
                worker_plan.plan, episode, source_info=worker_plan.source_info
            )
            expected = self._expected_paths(episode_plan)
            videos = dict(episode_plan.video_keys)
            target_uri = (
                OutputRouter(stores)
                .compile_for_datasets(
                    (episode.source_ref.dataset_uri,), include_dataset=True, run_id=self._run_id
                )
                .for_dataset(episode.source_ref.dataset_uri)
                .require(OutputKind.DATASET)
                .root_uri
            )
            committed: dict[str, ArtifactRef] = {}
            for key, output in tuple(episode.dataset_outputs.items()):
                if output.stage_name != stage_name or output.media_path is None:
                    continue
                if key not in videos:
                    raise DatasetPublicationHardError(
                        f"Stage media key {key!r} is absent from target plan"
                    )
                relative = videos[key]
                try:
                    ref = _commit_worker_file(
                        store=stores,
                        target_uri=target_uri,
                        relative=relative,
                        local_path=Path(output.media_path),
                        run_id=self._run_id,
                        stage_name=stage_name,
                        episode_uid=episode.episode_uid,
                        kind="media",
                    )
                except (OSError, StorageError) as error:
                    failures[episode.episode_uid] = EpisodePublicationResult(
                        run_id=self._run_id,
                        dataset_id=worker_plan.plan.dataset_id,
                        dataset_uri=worker_plan.plan.dataset_uri,
                        episode_uid=episode.episode_uid,
                        plan_fingerprint=worker_plan.plan.fingerprint,
                        status="failed",
                        expected_paths=expected,
                        artifact_refs=tuple(sorted(committed.items())),
                        source_objects=self._source_objects(episode),
                        error=str(error) or type(error).__name__,
                    )
                    break
                committed[relative.as_posix()] = ref
                episode.dataset_outputs[key] = replace(output, media_path=None, artifact_ref=ref)
        task.publication_results = tuple(
            item
            for episode in task.episodes
            if (item := failures.get(episode.episode_uid)) is not None
        )
        return task

    def _publish_episode(
        self,
        episode: Episode,
        worker_plan: _DatasetWorkerPlan,
        stores: StoreSet,
    ) -> EpisodePublicationResult:
        plan = worker_plan.plan
        episode_plan = worker_plan.materializer.worker_episode_plan(
            plan, episode, source_info=worker_plan.source_info
        )
        source_data_key = episode_plan.source_data_key
        video_paths = episode_plan.video_keys
        source_video_paths = episode_plan.source_video_keys
        expected = self._expected_paths(episode_plan)
        target = (
            OutputRouter(stores)
            .compile_for_datasets(
                (episode.source_ref.dataset_uri,), include_dataset=True, run_id=self._run_id
            )
            .for_dataset(episode.source_ref.dataset_uri)
            .require(OutputKind.DATASET)
        )
        target_uri = target.root_uri
        committed: dict[str, ArtifactRef] = {}
        profile = stores.profile
        if profile is None:
            raise ContractError("Episode Dataset Sink requires a Worker storage profile")
        scratch_root = profile.worker_scratch_root
        if scratch_root is None and profile.cache is not None:
            scratch_root = profile.cache.local_root
        if scratch_root is None:
            raise ContractError("Episode Dataset Sink lacks a configured Worker scratch root")
        scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".episode-dataset-sink-", dir=scratch_root
        ) as scratch_name:
            scratch = Path(scratch_name)
            remote_source = urlsplit(episode.source_ref.dataset_uri).scheme not in {"", "file"}
            if not remote_source:
                source_root = Path(unquote(urlsplit(episode.source_ref.dataset_uri).path))
            else:
                cache = OutputRouter(stores).resolve_cache(episode.source_ref.dataset_uri)
                if cache is None:
                    raise ContractError("remote Dataset Sink requires a Dataset cache route")
                source_root = cache.root
            if remote_source and source_data_key is not None:
                source_files = ManifestlessDatasetArtifactFileStore(
                    {episode.source_ref.dataset_uri: source_root}
                )
                frozen_data = self._acquire_source_file(
                    episode, stores, source_data_key, source_files
                )
                episode.ref = replace(
                    episode.ref,
                    source_ref=replace(
                        episode.source_ref,
                        data_version=frozen_data.version,
                        data_size_bytes=frozen_data.size_bytes,
                        data_sha256=frozen_data.sha256,
                    ),
                )
                for key, relative in source_video_paths:
                    if key in episode.dataset_outputs:
                        continue
                    source_media = episode.media.get(key)
                    if source_media is None:
                        raise DataInvariantError(f"source media ref is missing: {key}")
                    _, source_store = stores.source_set.select_for_uri(
                        source_media.source_ref.location.uri
                    )
                    source_ref = source_media.source_ref
                    if source_ref.version is None:
                        observed = source_store.stat(source_ref.location)
                        source_ref = replace(
                            source_ref,
                            size_bytes=observed.size_bytes,
                            version=observed.version,
                            sha256=observed.sha256,
                        )
                    source_files.acquire(source_ref, source_store=source_store)
                    assert source_ref.version is not None
                    episode.media[key] = replace(source_media, source_ref=source_ref)
                    episode.ref = replace(
                        episode.ref,
                        source_ref=replace(
                            episode.source_ref,
                            media_refs=tuple(
                                sorted(
                                    (
                                        *(
                                            item
                                            for item in episode.source_ref.media_refs
                                            if item[0] != relative.as_posix()
                                        ),
                                        (
                                            relative.as_posix(),
                                            source_ref.version,
                                            source_ref.size_bytes,
                                            source_ref.sha256,
                                        ),
                                    )
                                )
                            ),
                        ),
                    )
            output_values = tuple(episode.dataset_outputs.values())
            episode_plan = worker_plan.materializer.worker_complete_episode_plan(
                episode_plan,
                source_root=source_root,
                source_info=worker_plan.source_info,
            )
            for key, relative in video_paths:
                output = episode.dataset_outputs.get(key)
                if output is None or output.artifact_ref is None:
                    continue
                ref = output.artifact_ref
                expected_uri = join_uri(target_uri, relative.as_posix())
                if ref.location.uri != expected_uri:
                    continue
                _, target_store = stores.select_for_uri(expected_uri)
                if not target_store.verify(ref, level=VerificationLevel.IDENTITY).valid:
                    raise DataInvariantError(
                        f"direct Stage media identity verification failed: {relative}"
                    )
                committed[relative.as_posix()] = ref
            required = frozenset(PurePosixPath(path) for path in expected if path not in committed)
            materializer = worker_plan.materializer.worker_for_source_root(source_root)
            committed_output_keys = {
                key for key, relative in video_paths if relative.as_posix() in committed
            }
            source_media_files = {
                episode.media[key].source_ref.location.uri: source_root / relative
                for key, relative in source_video_paths
                if key in episode.media and (source_root / relative).is_file()
            }
            staged = (
                *(output for output in output_values if output.key in committed_output_keys),
                *_stage_media_outputs(
                    tuple(
                        replace(
                            output,
                            media_path=str(source_media_files[output.artifact_ref.location.uri]),
                            artifact_ref=None,
                        )
                        if output.artifact_ref is not None
                        and output.artifact_ref.location.uri in source_media_files
                        else output
                        for output in output_values
                        if output.key not in committed_output_keys
                    ),
                    root=scratch,
                    episode_uid=episode.episode_uid,
                    stores=stores,
                ),
            )
            try:
                files = materializer.materialize_episode(
                    plan, episode_plan, staged, scratch / "target", required_paths=required
                )
                for path in files:
                    relative = PurePosixPath(path.relative_to(scratch / "target").as_posix())
                    committed[relative.as_posix()] = _commit_worker_file(
                        store=stores,
                        target_uri=target_uri,
                        relative=relative,
                        local_path=path,
                        run_id=self._run_id,
                        stage_name=self.name,
                        episode_uid=episode.episode_uid,
                    )
            except StoragePreconditionFailedError:
                raise
            except (OSError, StorageError) as error:
                return EpisodePublicationResult(
                    run_id=self._run_id,
                    dataset_id=plan.dataset_id,
                    dataset_uri=plan.dataset_uri,
                    episode_uid=episode.episode_uid,
                    plan_fingerprint=plan.fingerprint,
                    status="failed",
                    expected_paths=expected,
                    artifact_refs=tuple(sorted(committed.items())),
                    source_objects=self._source_objects(episode),
                    error=str(error) or type(error).__name__,
                )
        if tuple(sorted(committed)) != expected:
            raise DataInvariantError("Dataset Sink committed path coverage differs from plan")
        return EpisodePublicationResult(
            run_id=self._run_id,
            dataset_id=plan.dataset_id,
            dataset_uri=plan.dataset_uri,
            episode_uid=episode.episode_uid,
            plan_fingerprint=plan.fingerprint,
            status="committed",
            expected_paths=expected,
            artifact_refs=tuple(sorted(committed.items())),
            source_objects=self._source_objects(episode),
        )

    @staticmethod
    def _acquire_source_file(
        episode: Episode,
        stores: StoreSet,
        relative: PurePosixPath,
        files: ManifestlessDatasetArtifactFileStore,
    ) -> ArtifactRef:
        source_ref = episode.source_ref
        uri = join_uri(source_ref.dataset_uri, relative.as_posix())
        _, store = stores.source_set.select_for_uri(uri)
        location = store.parse_location(uri, role=StorageRole.ARTIFACT)
        observed = (
            store.stat(location)
            if source_ref.data_version is None or source_ref.data_size_bytes is None
            else None
        )
        size_bytes = observed.size_bytes if observed else source_ref.data_size_bytes
        assert size_bytes is not None
        frozen = ArtifactRef(
            location=location,
            kind="dataset_file",
            size_bytes=size_bytes,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version=observed.version if observed else source_ref.data_version,
            sha256=observed.sha256 if observed else source_ref.data_sha256,
        )
        files.acquire(frozen, source_store=store)
        return frozen
