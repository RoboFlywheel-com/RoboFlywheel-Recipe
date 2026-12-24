"""Worker-side Deployment bootstrap without Driver-local configuration paths."""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path

from recipe.common.core.work import WorkContext
from recipe.common.media import MediaAccessor
from recipe.common.media.downsample import VideoDownsampleConfig
from recipe.common.media.store import LocalMediaFileStore
from recipe.common.media.work import WorkMediaBinding, WorkMediaFileStore
from recipe.common.storage import (
    ArtifactStore,
    CacheMode,
    CredentialResolver,
    NasProbeRecord,
    NodeCredentialResolver,
    PosixArtifactStore,
    StorageFactory,
    StorageProfile,
    StorageProviderRegistry,
    StorageScope,
    StoreSet,
    observe_nas_probe,
)
from recipe.deployment.configuration import FrozenDeploymentView


def worker_storage_profile(storage: StorageProfile, *, multipart_root: Path) -> StorageProfile:
    """Bind provider-local upload state without changing transfer or output policy."""
    stores = {}
    for name, store in storage.stores.items():
        options = dict(store.options)
        if store.provider == "aliyun_oss":
            options["multipart_checkpoint_root"] = str(multipart_root / name)
        stores[name] = replace(store, options=options)
    return replace(storage, stores=stores)


@dataclass
class WorkerOperatorResources:
    """Picklable factories; clients are built only inside the consuming worker."""

    deployment: FrozenDeploymentView
    storage_registry: StorageProviderRegistry
    video_downsample: VideoDownsampleConfig = VideoDownsampleConfig()
    _stores: StoreSet | None = None
    training_target: Mapping[str, object] | None = None
    training_probe: NasProbeRecord | None = None
    _media_work: WorkMediaBinding | None = field(default=None, init=False, repr=False)

    def media_work_binding(self) -> WorkMediaBinding | None:
        profile = self.deployment.thaw()
        storage = profile.storage
        if (
            storage is None
            or storage.cache is None
            or storage.worker_scratch_root is None
            or storage.cache.mode is not CacheMode.RUN_SCOPED
            or storage.cache.scope is not StorageScope.NODE_LOCAL
        ):
            return None
        if self._media_work is None:
            self._media_work = WorkMediaBinding(
                storage.worker_scratch_root, storage.cache.delete_concurrency
            )
        return self._media_work

    def work_scope(self, context: WorkContext) -> AbstractContextManager[None]:
        binding = self.media_work_binding()
        return nullcontext() if binding is None else binding.scope(context)

    def source_stores(self) -> StoreSet:
        if self._stores is None:
            self._stores = build_worker_stores(
                self.deployment,
                storage_registry=self.storage_registry,
                expected_training_target=self.training_target,
            )
        if self._stores is None:
            raise ValueError("operator requires a storage deployment")
        if self.training_target is not None:
            from recipe.common.storage.nas_mount import training_target_identity

            profile = self._stores.profile
            if profile is None or profile.training is None:
                raise ValueError("Training Worker lacks its target profile")
            route = profile.training
            if (
                training_target_identity(self._stores, route.store, nas=route.require_nas_mount)
                != self.training_target
            ):
                raise ValueError("Training Worker target differs from Driver")
            if self.training_probe is not None:
                store = self._stores.require(route.store)
                if not isinstance(store, PosixArtifactStore):
                    raise ValueError("NAS probe requires POSIX")
                observe_nas_probe(store, self.training_probe)
        return self._stores

    def artifact_store(self) -> ArtifactStore:
        stores = self.source_stores()
        profile = stores.profile
        if profile is None or profile.manifests is None:
            raise ValueError("operator requires a manifest artifact store")
        # Immutable operator files use roboflywheel/operators, outside the
        # publication Store's datasets/collections-only write fence.
        return stores.require(profile.manifests.store)

    def media_accessor(self) -> MediaAccessor:
        profile = self.deployment.thaw()
        if profile.storage is None or profile.storage.cache is None:
            raise ValueError("media operator requires storage.cache")
        root = profile.storage.cache.local_root / "operator-media"
        binding = self.media_work_binding()
        files = (
            LocalMediaFileStore(root, store_id="operator-media", node_id=socket.gethostname())
            if binding is None
            else WorkMediaFileStore(binding, root, node_id=socket.gethostname())
        )
        return MediaAccessor(
            sources=self.source_stores(), files=files, video_downsample=self.video_downsample
        )


def build_worker_stores(
    deployment: FrozenDeploymentView,
    *,
    environment: Mapping[str, str] | None = None,
    credentials: CredentialResolver | None = None,
    storage_registry: StorageProviderRegistry,
    expected_training_target: Mapping[str, object] | None = None,
) -> StoreSet | None:
    """Build Worker-local clients with the Run's explicitly frozen registry."""

    if not isinstance(deployment, FrozenDeploymentView):
        raise TypeError("deployment must be a FrozenDeploymentView")
    if not isinstance(storage_registry, StorageProviderRegistry):
        raise TypeError("storage_registry must be a StorageProviderRegistry")
    profile = deployment.thaw()
    if profile.storage is None:
        return None
    storage = profile.storage
    if profile.paths is not None:
        storage = worker_storage_profile(
            storage, multipart_root=profile.paths.worker_root / "oss-multipart"
        )
    resolver = credentials or NodeCredentialResolver(
        os.environ if environment is None else environment
    )
    return StorageFactory(
        storage_registry,
        credentials=resolver,
    ).build(storage, expected_training_target=expected_training_target)
