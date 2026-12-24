"""Optional, source-keyed video downsampling in the Worker media cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.models import (
    MaterializationRef,
    MaterializedFileIdentity,
    MediaMaterializationTier,
)
from recipe.common.media.store import (
    FileLease,
    LocalMediaFileStore,
    _load_cached_entry,
    _write_cache_metadata,
)
from recipe.common.storage import ArtifactRef
from recipe.common.storage.sources import DatasetSource
from recipe.common.utils.filesystem import fsync_directory


@dataclass(frozen=True, slots=True)
class VideoDownsampleConfig:
    enabled: bool = False
    threshold: int = 1080
    target_resolution: tuple[int, int] = (640, 480)
    path: str = "downsampled"

    @classmethod
    def from_dict(cls, raw: object) -> VideoDownsampleConfig:
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ConfigurationError("video_downsample must be a mapping")
        unknown = set(raw) - {"enabled", "threshold", "target_resolution", "path"}
        if unknown:
            raise ConfigurationError(
                f"video_downsample has unknown fields: {', '.join(sorted(map(str, unknown)))}"
            )
        enabled = raw.get("enabled", False)
        threshold = raw.get("threshold", 1080)
        resolution = raw.get("target_resolution", [640, 480])
        path = raw.get("path", "downsampled")
        if type(enabled) is not bool:
            raise ConfigurationError("video_downsample.enabled must be a boolean")
        if type(threshold) is not int or threshold <= 0:
            raise ConfigurationError("video_downsample.threshold must be a positive integer")
        if (
            not isinstance(resolution, (list, tuple))
            or len(resolution) != 2
            or any(type(value) is not int or value <= 0 or value % 2 for value in resolution)
        ):
            raise ConfigurationError(
                "video_downsample.target_resolution must be [even width, even height]"
            )
        if (
            not isinstance(path, str)
            or not path
            or "\\" in path
            or "\x00" in path
            or PurePosixPath(path).is_absolute()
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise ConfigurationError("video_downsample.path must be a safe relative cache path")
        return cls(enabled, threshold, (resolution[0], resolution[1]), path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "threshold": self.threshold,
            "target_resolution": list(self.target_resolution),
            "path": self.path,
        }


class DownsampledMediaFileStore:
    """Return a cached video rendition while retaining the original ArtifactRef."""

    def __init__(self, files: LocalMediaFileStore, config: VideoDownsampleConfig) -> None:
        self._files = files
        self._config = config
        if not self._root.resolve(strict=False).is_relative_to(files.root):
            raise ConfigurationError("video_downsample.path escapes the media cache")

    @property
    def _root(self) -> Path:
        return self._files.root / self._config.path

    def acquire(self, source_ref: ArtifactRef, *, source_store: DatasetSource) -> FileLease:
        fingerprint = hashlib.sha256(
            json.dumps(
                {"source": source_ref.to_dict(), "config": self._config.to_dict()},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        relative = Path(self._config.path) / fingerprint[:2] / f"{fingerprint}.mp4"
        target = self._root / fingerprint[:2] / f"{fingerprint}.mp4"
        if not target.resolve(strict=False).is_relative_to(self._files.root):
            raise ConfigurationError("video_downsample.path escapes the media cache")
        metadata = target.with_name(f"{target.name}.json")
        resolution = self._config.target_resolution
        entry = _load_cached_entry(target, metadata, source_fingerprint=fingerprint)
        content_box = (
            _cached_content_box(entry[1].get("video_content_box"), resolution) if entry else None
        )
        if entry is not None and content_box is not None:
            identity = entry[0]
        else:
            original = self._files.acquire(source_ref, source_store=source_store)
            with original:
                try:
                    import av
                except ModuleNotFoundError as error:
                    raise ConfigurationError(
                        "video downsampling requires the media extra"
                    ) from error
                try:
                    with av.open(str(original.path)) as reader:
                        if not reader.streams.video:
                            return original
                        stream = reader.streams.video[0]
                        if stream.width <= 0 or stream.height <= 0:
                            raise EpisodeDataError(f"video has invalid dimensions: {original.path}")
                        if min(stream.width, stream.height) <= self._config.threshold:
                            return original
                        content_box = _content_box(stream.width, stream.height, resolution)
                except av.FFmpegError as error:
                    raise EpisodeDataError(
                        f"cannot inspect video {original.path}: {error}"
                    ) from error
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.parent.resolve(strict=True).is_relative_to(self._files.root):
                    raise ConfigurationError("video_downsample.path escapes the media cache")
                entry = _load_cached_entry(target, metadata, source_fingerprint=fingerprint)
                identity = entry[0] if entry else _transcode(original.path, target, resolution)
                _write_cache_metadata(
                    metadata,
                    source_fingerprint=fingerprint,
                    identity=identity,
                    video_content_box=content_box,
                )
        materialization = MaterializationRef(
            tier=MediaMaterializationTier.LOCAL_FILE,
            store_id=f"{self._files.store_id}-downsampled",
            locator=relative.as_posix(),
            identity=identity,
            node_id=self._files.node_id,
        )
        return FileLease(
            path=target, materialization=materialization, video_content_box=content_box
        )


def _content_box(
    source_width: int, source_height: int, resolution: tuple[int, int]
) -> tuple[int, int, int, int]:
    width, height = resolution
    scale = min(width / source_width, height / source_height)
    scaled_width = min(width, max(1, round(source_width * scale)))
    scaled_height = min(height, max(1, round(source_height * scale)))
    left = (width - scaled_width) // 2
    top = (height - scaled_height) // 2
    return left, top, left + scaled_width, top + scaled_height


def _cached_content_box(
    raw: object, resolution: tuple[int, int]
) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, list) or len(raw) != 4 or any(type(value) is not int for value in raw):
        return None
    left, top, right, bottom = raw
    width, height = resolution
    if 0 <= left < right <= width and 0 <= top < bottom <= height:
        return left, top, right, bottom
    return None


def _transcode(source: Path, target: Path, resolution: tuple[int, int]) -> MaterializedFileIdentity:
    try:
        import av
        import cv2
        import numpy as np
    except ModuleNotFoundError as error:
        raise ConfigurationError("video downsampling requires the media extra") from error

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".mp4", delete=False
        ) as handle:
            temporary = Path(handle.name)
        with av.open(str(source)) as reader, av.open(str(temporary), "w", format="mp4") as writer:
            source_stream = reader.streams.video[0]
            rate = source_stream.average_rate
            if rate is None or rate <= 0:
                raise EpisodeDataError(f"video has no positive frame rate: {source}")
            stream = writer.add_stream("libx264", rate=rate)
            time_base = source_stream.time_base or 1 / rate
            stream.time_base = stream.codec_context.time_base = time_base
            frame_step = max(1, round(1 / rate / time_base))
            width, height = resolution
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "23", "preset": "medium", "threads": "1"}
            scale = min(width / source_stream.width, height / source_stream.height)
            left, top, right, bottom = _content_box(
                source_stream.width, source_stream.height, resolution
            )
            count = 0
            last_pts: int | None = None
            for frame in reader.decode(source_stream):
                pixels = frame.to_ndarray(format="rgb24")
                resized = cv2.resize(
                    pixels,
                    (right - left, bottom - top),
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                )
                canvas = np.zeros((height, width, 3), dtype=np.uint8)
                canvas[top:bottom, left:right] = resized
                output = av.VideoFrame.from_ndarray(canvas, format="rgb24")
                pts = (
                    round(frame.pts * frame.time_base / time_base)
                    if frame.pts is not None and frame.time_base is not None
                    else 0
                    if last_pts is None
                    else last_pts + frame_step
                )
                # Preserve decoder order when source timestamps repeat or move backwards.
                if last_pts is not None and pts <= last_pts:
                    pts = last_pts + frame_step
                output.pts, output.time_base = pts, time_base
                last_pts = pts
                for packet in stream.encode(output):
                    writer.mux(packet)
                count += 1
            if not count:
                raise EpisodeDataError(f"video contains no frames: {source}")
            for packet in stream.encode():
                writer.mux(packet)
        with temporary.open("rb") as handle:
            digest = hashlib.sha256()
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
            size = handle.tell()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        temporary = None
        fsync_directory(target.parent)
        return MaterializedFileIdentity(size_bytes=size, sha256=digest.hexdigest())
    except (IndexError, av.FFmpegError) as error:
        raise EpisodeDataError(f"cannot downsample video {source}: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
