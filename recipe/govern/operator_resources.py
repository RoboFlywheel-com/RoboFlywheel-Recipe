"""Worker-safe resource factories for built-in Govern operators."""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    ArtifactStore,
    DatasetRouteResolver,
    StorageProviderRegistry,
    StorageRole,
    StoreSet,
    join_uri,
)
from recipe.common.storage.cache.artifacts import ManifestlessDatasetArtifactFileStore
from recipe.deployment import FrozenDeploymentView, build_worker_stores
from recipe.deployment.profiles import OpenSearchProfile
from recipe.govern.vector.service_transport import load_vector_transport

if TYPE_CHECKING:
    from recipe.deployment.worker import WorkerOperatorResources
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource
    from recipe.govern.spec import BoundGovernComponents
    from recipe.govern.stages.operators.opensearch_embedding_similarity import (
        OpenSearchVectorClient,
    )
    from recipe.govern.vector.reusable_faiss import ReusableFaissVectorStore


@dataclass
class OpenSearchResources:
    """Serializable, per-Run binding; node credentials are resolved only by the factory."""

    profile: OpenSearchProfile
    workers: WorkerOperatorResources
    datasets: Mapping[str, Mapping[str, str]] | None = None

    def bind_source(self, source: TaskPlanSource) -> None:
        datasets = {
            seal.manifest.dataset_uri: {
                "dataset_id": seal.manifest.dataset_id,
                "source_version": seal.record_digest,
                "plan_ref": "dataset-task-plan:" + seal.plan_fingerprint,
            }
            for seal in source.collection.datasets
        }
        if self.datasets is not None and self.datasets != datasets:
            raise ValueError("OpenSearch frozen source changed inside an execution")
        self.datasets = datasets

    def __call__(self) -> OpenSearchVectorClient:
        from recipe.executor.ray_client import RayVectorServiceControl
        from recipe.govern.stages.operators.opensearch_embedding_similarity import (
            OpenSearchVectorClient,
        )

        if self.datasets is None:
            raise ConfigurationError("OpenSearch requires a bound frozen Task plan")
        username = password = None
        transport = None
        metadata_updates = True
        query_workers: int | None = 1
        query_block_size = 16
        if self.profile.transport is None:
            username = os.environ.get(self.profile.username_env)
            password = os.environ.get(self.profile.password_env)
            if not username or not password:
                raise ConfigurationError(
                    "OpenSearch credentials are missing from the worker environment"
                )
        else:
            provider = load_vector_transport(self.profile)
            transport = provider.open(self.profile)
            metadata_updates = provider.supports_metadata_updates(self.profile)
            query_workers, query_block_size = provider.query_partitioning(self.profile)
        return OpenSearchVectorClient(
            self.profile,
            username=username,
            password=password,
            transport=transport,
            supports_metadata_updates=metadata_updates,
            query_workers=query_workers,
            query_block_size=query_block_size,
            datasets=self.datasets,
            control=RayVectorServiceControl(
                endpoint=self.profile.endpoint,
                instance_id=self.profile.instance_id,
                table_name=self.profile.table_name,
                generation=self.profile.service_generation,
                qps=self.profile.query_qps,
                timeout=self.profile.timeout,
            ),
            preprocessing_context={
                "video_downsample": {
                    key: value
                    for key, value in self.workers.video_downsample.to_dict().items()
                    if key != "path"
                }
            },
        )


@dataclass(frozen=True)
class ReusableFaissResources:
    workers: WorkerOperatorResources

    def __call__(self) -> ReusableFaissVectorStore:
        from recipe.govern.vector.reusable_faiss import ReusableFaissVectorStore

        store = self.workers.artifact_store()
        profile = self.workers.source_stores().profile
        if profile is None or profile.manifests is None:
            raise ValueError("reusable Faiss requires its manifest Store binding")
        return ReusableFaissVectorStore(
            store,
            store_name=profile.manifests.store,
            preprocessing_context={
                "video_downsample": {
                    key: value
                    for key, value in self.workers.video_downsample.to_dict().items()
                    if key != "path"
                }
            },
        )


@dataclass(frozen=True)
class VectorBackendResources:
    opensearch: OpenSearchResources | None = None
    faiss: ReusableFaissResources | None = None

    def projects_dedup_status(self, configuration: Mapping[str, object]) -> bool:
        backend = configuration.get("backend", configuration.get("output_mode"))
        if backend == "opensearch" and self.opensearch is not None:
            profile = self.opensearch.profile
            if profile.transport is not None:
                return load_vector_transport(profile).supports_metadata_updates(profile)
        return True

    def validate_configuration(
        self, configuration: Mapping[str, object], query_filter: object
    ) -> None:
        from recipe.govern.stages.operators.opensearch_embedding_similarity import (
            compile_query_filter,
        )

        backend = configuration.get("backend", configuration.get("output_mode"))
        if backend == "opensearch":
            if self.opensearch is None:
                raise ConfigurationError("OpenSearch vector backend is not bound")
            profile = self.opensearch.profile
            expression = compile_query_filter(query_filter, profile)
            if profile.transport is not None:
                load_vector_transport(profile).validate_filter(profile, expression)
        elif backend == "faiss":
            if self.faiss is None:
                raise ConfigurationError("Faiss vector backend is not bound")
        else:
            raise ConfigurationError("Converge requires a persistent vector producer")

    def __call__(self, configuration: Mapping[str, object]) -> object:
        from recipe.govern.stages.converge.dataset_embedding_dedup import (
            FaissDedupBackend,
            OpenSearchDedupBackend,
        )

        backend = configuration.get("backend", configuration.get("output_mode"))
        if backend == "opensearch" and self.opensearch is not None:
            return OpenSearchDedupBackend(self.opensearch())
        if backend == "faiss" and self.faiss is not None:
            return FaissDedupBackend(self.faiss())
        raise ConfigurationError(f"vector backend has no host binding: {backend!r}")


def bind_opensearch_source(components: BoundGovernComponents, source: TaskPlanSource) -> None:
    """Reuse sealed Dataset facts rather than maintaining a second Episode membership ledger."""
    for bound in components.pipeline_components:
        factory = getattr(bound.component, "opensearch_client_factory", None)
        if isinstance(factory, OpenSearchResources):
            factory.bind_source(source)


@dataclass(frozen=True)
class OperatorResources:
    deployment: FrozenDeploymentView
    media_cache_root: Path
    storage_registry: StorageProviderRegistry

    def stores(self) -> StoreSet:
        stores = build_worker_stores(self.deployment, storage_registry=self.storage_registry)
        if stores is None:
            raise ValueError("operator resources require deployment.storage")
        return stores

    def artifact_store(self) -> ArtifactStore:
        return self.stores().require("publication")

    def media_accessor(self) -> MediaAccessor:
        node_id = socket.gethostname()
        return MediaAccessor(
            sources=self.stores(),
            files=LocalMediaFileStore(
                self.media_cache_root / node_id,
                store_id="operator-media-cache",
                node_id=node_id,
            ),
        )

    def dataset_root(self, dataset_uri: str) -> Path:
        profile = self.deployment.thaw().storage
        if profile is None:
            raise ValueError("operator resources require deployment.storage")
        return DatasetRouteResolver(profile).resolve(dataset_uri).mirror_root

    def materialize_dataset_artifact(self, dataset_uri: str, relative_key: str) -> Path:
        root = self.dataset_root(dataset_uri)
        uri = join_uri(dataset_uri, relative_key)
        stores = self.stores()
        try:
            _, source = stores.source_set.select_for_uri(uri)
            location = source.parse_location(uri, role=StorageRole.ARTIFACT)
            observed = source.stat(location)
            ref = ArtifactRef(
                location=location,
                kind="dataset-sample",
                size_bytes=observed.size_bytes,
                state=ArtifactState.PRESENT_UNVERIFIED,
                sha256=observed.sha256,
                version=observed.version,
            )
            return (
                ManifestlessDatasetArtifactFileStore({dataset_uri: root})
                .acquire(ref, source_store=source)
                .path
            )
        finally:
            stores.close()
