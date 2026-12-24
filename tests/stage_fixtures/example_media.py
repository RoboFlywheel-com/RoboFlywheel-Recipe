"""Example Operator that lazily materializes one native video and decodes its first frame."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from recipe.common.core import Episode, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import FfmpegVideoDecoder, MediaAccessor, VideoDecoder, VideoWindow


@component(name="example_media", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
class ExampleMediaOperator(Operator):
    """Exercise the framework media path without interpreting native media names.

    The Operator chooses the native media key and requests it through ``MediaAccessor``.
    The accessor/file layer chooses the source store, reuses a valid Local/NAS copy, or
    downloads the frozen source on cache miss. Only one RGB24 frame is decoded and a
    compact summary is retained; compressed video bytes and decoded pixels never enter
    the Ray task payload.
    """

    METADATA_KEY = "example_media"
    _FIRST_FRAME_WINDOW_SECONDS = 1.0

    @staticmethod
    def validate_configuration(
        *,
        media_key: str | None = None,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        video_decoder_factory: Callable[[], VideoDecoder] = FfmpegVideoDecoder,
    ) -> None:
        if media_key is not None:
            if not isinstance(media_key, str) or not media_key:
                raise ValueError("media_key must be a non-empty string or null")
            if media_key != media_key.strip():
                raise ValueError("media_key must not contain surrounding whitespace")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if not callable(video_decoder_factory):
            raise TypeError("video_decoder_factory must be callable")

    def __init__(
        self,
        *,
        media_key: str | None = None,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        video_decoder_factory: Callable[[], VideoDecoder] = FfmpegVideoDecoder,
    ) -> None:
        ExampleMediaOperator.validate_configuration(
            media_key=media_key,
            media_accessor_factory=media_accessor_factory,
            video_decoder_factory=video_decoder_factory,
        )
        super().__init__(
            name="example_media",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=True,
                allows_retry=True,
            ),
            fusion_barrier=True,
        )
        self.media_key = media_key
        self._media_accessor_factory = media_accessor_factory
        self._video_decoder_factory = video_decoder_factory
        self._media_accessor: MediaAccessor | None = None
        self._video_decoder: VideoDecoder | None = None

    def setup_on_node(self) -> None:
        """Create worker-local storage clients and the configured file-layer accessor."""

        if self._media_accessor_factory is None:
            raise RuntimeError(
                "example_media requires a MediaAccessor factory from the deployment runner"
            )
        self._media_accessor = self._media_accessor_factory()

    def setup(self) -> None:
        """Create the worker-local decoder after node-level media setup."""

        self._video_decoder = self._video_decoder_factory()

    def process_episode(self, episode: Episode) -> None:
        """Materialize one video, decode exactly its first frame, and retain a summary."""

        if self._media_accessor is None or self._video_decoder is None:
            raise RuntimeError("example_media dependencies were not initialized")

        selected_key = self._select_media_key(episode)
        source_ref = episode.media[selected_key].source_ref
        if source_ref.kind != "media":
            raise EpisodeDataError(
                f"media key {selected_key!r} references artifact kind {source_ref.kind!r}, "
                "expected 'media'"
            )

        with self._media_accessor.acquire(episode, selected_key) as lease:
            frames = tuple(
                self._video_decoder.iter_frames(
                    lease.path,
                    window=VideoWindow(
                        start_seconds=0,
                        duration_seconds=self._FIRST_FRAME_WINDOW_SECONDS,
                        max_frames=1,
                    ),
                )
            )
            if len(frames) != 1:
                raise EpisodeDataError(
                    f"video for media key {selected_key!r} did not yield a first frame"
                )
            frame = frames[0]
            frame_sha256 = hashlib.sha256(frame.data).hexdigest()
            materialization = lease.materialization

        summary: dict[str, object] = {
            "first_frame_height": frame.height,
            "first_frame_rgb24_bytes": len(frame.data),
            "first_frame_sha256": frame_sha256,
            "first_frame_width": frame.width,
            "materialization": {
                "identity": {
                    "sha256": materialization.identity.sha256,
                    "size_bytes": materialization.identity.size_bytes,
                },
                "locator": materialization.locator,
                "node_id": materialization.node_id,
                "store_id": materialization.store_id,
                "tier": materialization.tier.value,
            },
            "media_key": selected_key,
            "source_uri": source_ref.location.uri,
        }
        episode.metadata[self.METADATA_KEY] = summary
        episode.record_passed(
            self.name,
            json.dumps(summary, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        )

    def _select_media_key(self, episode: Episode) -> str:
        if not episode.media:
            raise EpisodeDataError("episode does not declare any media")
        if self.media_key is None:
            return sorted(episode.media)[0]
        if self.media_key not in episode.media:
            available = ", ".join(sorted(episode.media))
            raise EpisodeDataError(
                f"episode does not declare media key {self.media_key!r}; "
                f"available keys: {available}"
            )
        return self.media_key
