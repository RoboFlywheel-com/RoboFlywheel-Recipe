"""Episode-facing lazy media acquisition."""

from __future__ import annotations

from dataclasses import replace

from recipe.common.core.errors import EpisodeDataError
from recipe.common.core.models import Episode, EpisodeMedia
from recipe.common.media.downsample import DownsampledMediaFileStore, VideoDownsampleConfig
from recipe.common.media.store import FileLease, LocalMediaFileStore, MediaFileStore
from recipe.common.storage import StorageNotFoundError, StorageRole, StoreSet
from recipe.common.storage.sources import DatasetSource, SourceSet


class MediaAccessor:
    """Resolve native Episode media keys through an injected file layer."""

    def __init__(
        self,
        *,
        sources: SourceSet | StoreSet,
        files: MediaFileStore,
        video_downsample: VideoDownsampleConfig | None = None,
    ) -> None:
        if not isinstance(sources, (SourceSet, StoreSet)):
            raise TypeError("sources must be a SourceSet or StoreSet")
        video_downsample = video_downsample or VideoDownsampleConfig()
        if video_downsample.enabled and not isinstance(files, LocalMediaFileStore):
            raise TypeError("video downsampling requires LocalMediaFileStore")
        self._sources = sources.source_set if isinstance(sources, StoreSet) else sources
        self._source_files = files
        self._files = (
            DownsampledMediaFileStore(files, video_downsample)
            if video_downsample.enabled and isinstance(files, LocalMediaFileStore)
            else files
        )

    def acquire(self, episode: Episode, media_key: str, *, source_only: bool = False) -> FileLease:
        """Materialize one declared native key and persist its association."""

        if not isinstance(episode, Episode):
            raise TypeError("episode must be an Episode")
        if not isinstance(media_key, str) or not media_key.strip():
            raise ValueError("media_key must be a non-empty string")
        try:
            media = episode.media[media_key]
        except KeyError as error:
            raise EpisodeDataError(
                f"episode {episode.episode_uid} does not declare media key {media_key!r}"
            ) from error

        _, source_store = self._sources.select_for_uri(media.source_ref.location.uri)
        media = self._measure_declared_source(
            episode,
            media_key,
            media,
            source_store=source_store,
        )
        files = self._source_files if source_only else self._files
        lease = files.acquire(media.source_ref, source_store=source_store)
        # Invocation-private copies must never be serialized by an output transform.
        episode.media[media_key] = (
            media.with_materialization(lease.materialization)
            if getattr(self._source_files, "retain_materializations", True)
            else media
        )
        return lease

    @staticmethod
    def _measure_declared_source(
        episode: Episode,
        media_key: str,
        media: EpisodeMedia,
        *,
        source_store: DatasetSource,
    ) -> EpisodeMedia:
        """Stat a declared-but-unmeasured media source once, at first access.

        Readers declare media references without touching storage, so identity is
        established here: a missing source raises EpisodeDataError and therefore
        fails only its own Episode instead of the enclosing task.
        """

        source_ref = media.source_ref
        if source_ref.version is not None or source_ref.sha256 is not None:
            return media
        source = source_store.parse_location(source_ref.location.uri, role=StorageRole.ARTIFACT)
        try:
            observed = source_store.stat(source)
        except StorageNotFoundError as error:
            raise EpisodeDataError(
                f"episode {episode.episode_uid} media key {media_key!r} source does not "
                f"exist: {source_ref.location.uri}"
            ) from error
        return EpisodeMedia(
            source_ref=replace(
                source_ref,
                location=observed.location,
                size_bytes=observed.size_bytes,
                sha256=observed.sha256,
                version=observed.version,
            ),
            materializations=media.materializations,
        )
