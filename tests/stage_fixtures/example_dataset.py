"""Executable standard-Dataset output example for ADR 0039."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlsplit

from recipe.common.core import (
    DatasetOutputDescriptor,
    DatasetOutputFallback,
    DatasetOutputKind,
    DatasetWriteMode,
    Episode,
    EpisodeDataError,
)
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.storage import StorageBackend

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev1,<0.2"}


@component(name="example_dataset_output", kind=ComponentKind.OPERATOR)
class ExampleDatasetOutputOperator(Operator):
    """Add a field, replace a compatible field, and add one self-contained video."""

    # Ordered candidates; exactly one must match each source Dataset's video keys.
    MEDIA_SOURCE_KEYS = (
        "observation.images.cam_high",
        "observation.image",
        "observation.images.head_rgb",
        "observation.images.ego",
        "observation.images.camera0",
        "observation.images.cam_head_ego_left",
    )

    DATASET_OUTPUTS = (
        DatasetOutputDescriptor(
            key="roboflywheel.stage_added",
            schema={"dtype": "int64", "shape": [1], "names": None},
            kind=DatasetOutputKind.NON_MEDIA,
            write_mode=DatasetWriteMode.ADD,
            fallback=DatasetOutputFallback.constant(-1),
        ),
        DatasetOutputDescriptor(
            key="timestamp",
            schema={"dtype": "float32", "shape": [1], "names": None},
            kind=DatasetOutputKind.NON_MEDIA,
            write_mode=DatasetWriteMode.REPLACE,
            fallback=DatasetOutputFallback.source("timestamp"),
        ),
        DatasetOutputDescriptor(
            key="observation.images.roboflywheel_derived",
            schema={
                "dtype": "video",
                "source_feature_candidates": list(MEDIA_SOURCE_KEYS),
            },
            kind=DatasetOutputKind.MEDIA,
            write_mode=DatasetWriteMode.ADD,
            fallback=DatasetOutputFallback.source(*MEDIA_SOURCE_KEYS),
        ),
    )

    @staticmethod
    def validate_configuration(
        *,
        timestamp_offset_seconds: float = 0.25,
        stage_added_scale: int = 1,
        local_media_output: bool = False,
    ) -> None:
        if not isinstance(timestamp_offset_seconds, (int, float)) or isinstance(
            timestamp_offset_seconds, bool
        ):
            raise TypeError("timestamp_offset_seconds must be numeric")
        if not isinstance(stage_added_scale, int) or isinstance(stage_added_scale, bool):
            raise TypeError("stage_added_scale must be an integer")
        if not isinstance(local_media_output, bool):
            raise TypeError("local_media_output must be a boolean")

    def __init__(
        self,
        *,
        timestamp_offset_seconds: float = 0.25,
        stage_added_scale: int = 1,
        local_media_output: bool = False,
    ) -> None:
        ExampleDatasetOutputOperator.validate_configuration(
            timestamp_offset_seconds=timestamp_offset_seconds,
            stage_added_scale=stage_added_scale,
            local_media_output=local_media_output,
        )
        self.timestamp_offset_seconds = float(timestamp_offset_seconds)
        self.stage_added_scale = stage_added_scale
        self.local_media_output = local_media_output
        super().__init__(
            name="example_dataset_output",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
            fusion_barrier=True,
        )

    def process_episode(self, episode: Episode) -> None:
        frame_count = episode.ref.frame_count
        if frame_count is None:
            raise EpisodeDataError("Dataset output example requires frame_count")
        try:
            timestamps = list(episode.fields["timestamp"])
        except KeyError as error:
            raise EpisodeDataError("Dataset output example requires timestamp") from error
        if len(timestamps) != frame_count:
            raise EpisodeDataError("timestamp cardinality differs from frame_count")
        if not episode.media:
            raise EpisodeDataError("Dataset output example requires source video")
        source_key = next((key for key in self.MEDIA_SOURCE_KEYS if key in episode.media), None)
        if source_key is None:
            raise EpisodeDataError(
                "Dataset output example source video does not match its frozen candidates"
            )
        source_media = episode.media[source_key].source_ref
        episode.set_dataset_output(
            "roboflywheel.stage_added",
            stage_name=self.name,
            value=[episode.source_ref.source_order * self.stage_added_scale] * frame_count,
        )
        episode.set_dataset_output(
            "timestamp",
            stage_name=self.name,
            value=[float(value) + self.timestamp_offset_seconds for value in timestamps],
        )
        if self.local_media_output:
            if source_media.location.backend is not StorageBackend.POSIX:
                raise EpisodeDataError("local_media_output requires POSIX source media")
            source_path = Path(unquote(urlsplit(source_media.location.uri).path))
            if not source_path.is_file():
                raise EpisodeDataError(f"local source media is missing: {source_path}")
            episode.set_dataset_output(
                "observation.images.roboflywheel_derived",
                stage_name=self.name,
                media_path=str(source_path),
            )
        else:
            episode.set_dataset_output(
                "observation.images.roboflywheel_derived",
                stage_name=self.name,
                artifact_ref=source_media,
            )


__all__ = ["ExampleDatasetOutputOperator"]
