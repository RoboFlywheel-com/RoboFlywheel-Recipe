"""Deterministic topology-preserving video conversion into published Dataset outputs."""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from recipe.common.core import DatasetOutputDescriptor, DatasetOutputKind, DatasetWriteMode, Episode
from recipe.common.core.contracts import mapping, text
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.common.media._artifacts import operator_file_ref, publish_operator_files
from recipe.common.storage import ArtifactStore
from recipe.govern.stages.operators._video import acquire_video_path


def parse_views(raw: object) -> dict[str, Any]:
    views = mapping(raw, "views")
    if not views:
        raise ConfigurationError("views cannot be empty")
    result = {}
    for name, value in views.items():
        text(name, "view")
        spec = mapping(value, name, keys={"width", "height", "crop", "crf", "preset"})
        for dim in ("width", "height"):
            if type(spec.get(dim)) is not int or spec[dim] <= 0 or spec[dim] % 2:
                raise ConfigurationError(f"{name}.{dim} must be a positive even integer for H.264")
        crop = spec.get("crop")
        if crop is not None and (
            not isinstance(crop, (list, tuple))
            or len(crop) != 4
            or any(type(x) is not int for x in crop)
            or min(crop[:2]) < 0
            or min(crop[2:]) <= 0
        ):
            raise ConfigurationError("crop must be [x,y,width,height] within the source image")
        crf = spec.get("crf", 20)
        if type(crf) is not int or not 0 <= crf <= 51:
            raise ConfigurationError("crf must be an integer from 0 to 51")
        preset = spec.get("preset", "medium")
        if preset not in {
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
            "slower",
            "veryslow",
        }:
            raise ConfigurationError("invalid H.264 preset")
        result[name] = {**spec, "crf": crf, "preset": preset}
    return result


def resolve_outputs(parameters: Mapping[str, Any]) -> tuple[DatasetOutputDescriptor, ...]:
    return tuple(
        DatasetOutputDescriptor(
            key=f"{name}_processed",
            schema={
                "dtype": "video",
                "shape": [spec["height"], spec["width"], 3],
                "names": ["height", "width", "channels"],
                "video_info": {
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                },
            },
            kind=DatasetOutputKind.MEDIA,
            write_mode=DatasetWriteMode.ADD,
        )
        for name, spec in sorted(parse_views(parameters.get("views")).items())
    )


@component(
    name="video_resize_encode",
    kind=ComponentKind.OPERATOR,
    inject=("media_accessor_factory", "artifact_store_factory"),
    dataset_output_resolver=resolve_outputs,
)
class VideoResizeEncodeOperator(Operator):
    MATERIALIZE_FILTERED = True

    @staticmethod
    def validate_configuration(*, views: Mapping[str, Any]) -> dict[str, Any]:
        return parse_views(views)

    def __init__(
        self,
        *,
        views: Mapping[str, Any],
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    ) -> None:
        self.views = VideoResizeEncodeOperator.validate_configuration(views=views)
        self._media_factory, self._store_factory = media_accessor_factory, artifact_store_factory
        self._media: MediaAccessor | None = None
        self._store: ArtifactStore | None = None
        super().__init__(
            name="video_resize_encode",
            properties=OperatorProperties(True, True, True, True),
            fusion_barrier=True,
        )

    def setup_on_node(self) -> None:
        self._media = None if self._media_factory is None else self._media_factory()
        self._store = None if self._store_factory is None else self._store_factory()

    def process_episode(self, episode: Episode) -> None:
        import av
        import cv2

        if self._store is None:
            raise ConfigurationError("video_resize_encode requires the runtime ArtifactStore")
        reports = {}
        for view, spec in self.views.items():
            feature = episode.metadata.get("media_metadata", {}).get(view, {})
            if feature.get("video_info", {}).get("video.is_depth_map", False):
                raise EpisodeDataError(f"{view}: video_resize_encode only supports RGB media")
            with (
                acquire_video_path(episode, view, self._media, source_only=True) as source,
                tempfile.TemporaryDirectory(prefix="recipe-resize-") as temporary,
            ):
                target = Path(temporary) / "video.mp4"
                try:
                    with (
                        av.open(str(source)) as reader,
                        av.open(str(target), "w", format="mp4") as writer,
                    ):
                        source_stream = reader.streams.video[0]
                        rate = source_stream.average_rate
                        if rate is None or float(rate) != float(episode.metadata["fps"]):
                            raise ValueError("video fps differs from Episode fps")
                        stream = writer.add_stream("libx264", rate=rate)
                        stream.width, stream.height = spec["width"], spec["height"]
                        stream.pix_fmt = "yuv420p"
                        stream.options = {
                            "crf": str(spec["crf"]),
                            "preset": spec["preset"],
                            "threads": "1",
                        }
                        width, height = source_stream.width, source_stream.height
                        x, y, w, h = spec.get("crop", [0, 0, width, height])
                        if x + w > width or y + h > height:
                            raise ValueError("crop exceeds source bounds")
                        count = 0
                        for frame in reader.decode(source_stream):
                            rgb = frame.to_ndarray(format="rgb24")[y : y + h, x : x + w]
                            rgb = cv2.resize(
                                rgb, (spec["width"], spec["height"]), interpolation=cv2.INTER_LINEAR
                            )
                            output = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                            output.pts = count
                            for packet in stream.encode(output):
                                writer.mux(packet)
                            count += 1
                        for packet in stream.encode():
                            writer.mux(packet)
                        if count != episode.ref.frame_count:
                            raise ValueError(
                                f"decoded frames {count} != "
                                f"Episode frames {episode.ref.frame_count}"
                            )
                    refs = publish_operator_files({"video.mp4": target}, self._store, kind="media")
                    episode.set_dataset_output(
                        f"{view}_processed",
                        stage_name=self.name,
                        artifact_ref=operator_file_ref(refs[0]),
                    )
                    sx, sy = spec["width"] / w, spec["height"] / h
                    reports[view] = {
                        "output_key": f"{view}_processed",
                        "frame_count": count,
                        "fps": float(rate),
                        "pixel_transform": [[sx, 0, -sx * x], [0, sy, -sy * y], [0, 0, 1]],
                        "pixel_coordinates": "image_edges; pixel centers at (x+0.5,y+0.5)",
                        "calibration": "not_provided",
                        **spec,
                    }
                except (ValueError, IndexError, av.error.FFmpegError) as error:
                    raise EpisodeDataError(f"cannot resize {view}: {error}") from error
        store_operator_result(episode, self.name, {"views": reports})
