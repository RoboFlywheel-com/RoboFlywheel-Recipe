"""Single-file, CPU camera-motion measurements (requires the media extra).

Reference algorithm: https://github.com/egosteer/egosmith/blob/main/src/lib/clip/
heuristic_video_clipper.py#L187 (LK tracks + RANSAC similarity motion).

Recipe entry: ``camera_motion_filter: {skip_frames: 15, large_motion_threshold: 0.02}``.
Built-in discovery loads this module without an __init__.py export. A separately
imported copy can use ComponentRegistry.register_declared(CameraMotionFilterOperator,
dependencies={"media_accessor_factory": factory_or_none}). Framework media helpers
provide local/remote leases and AV1 decoding; all motion logic lives here.

Pairs are consecutive samples at a fixed source-frame stride, independently per
stream. The first sample is only a baseline. Counts are pooled across streams;
motion is measured in resized pixels, thresholded by the larger resized dimension,
not in pixels/second. Changing stride changes the meaning of the threshold.
Low-texture pairs remain unmeasured and do not count as stationary.
camera_motion_low_texture_ratio reports insufficient-corner pairs / all sampled
pairs (zero when no pairs exist); it is diagnostic, not a separate filter gate.
camera_inlier_ratio_mean and camera_motion_ratio_mean average every estimated pair,
including low-inlier pairs, pooled across streams. Motion is normalized by the larger
resized dimension; the ratio can exceed one and is
not clipped. Missing geometry is excluded; no estimates produce null means and no
score records. Their denominator is sampled_pairs minus unestimated_pairs.
Only Episode summaries are retained, without per-pair reports. These means do not
measure frequency. New Recipes use camera_motion_ratio_mean instead of the removed
camera_motion_px_mean and omit camera_motion_report; existing published files retain
their original schema and must not be reinterpreted as normalized values.
camera_motion_unestimated_pairs counts all sampled pairs excluded from the means,
including insufficient corners, lost tracks, and invalid global models.
Inlier mean, low-texture ratio and unestimated count remain internal diagnostics;
they and the evaluated tag are no longer declared governance outputs. Three scores
and one count are published: mean motion, large-motion ratio, reliable coverage,
and sampled pairs. The large-motion threshold defines a pair's motion magnitude;
Episode selection thresholds are applied offline to the published measurements.
This operator never filters Episodes, including when no sampled pairs are available.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, DataInvariantError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import PipelineOutputDeclaration, PipelineOutputs
from recipe.govern.stages.operators._video import (
    _iter_capture_rgb_frames,
    load_media_dependencies,
    open_video_capture,
)


@dataclass(frozen=True)
class MotionSettings:
    """Validated motion-estimation parameters; no model or download required."""

    min_inlier_ratio: float = 0.30
    ransac_reproj_thresh: float = 3.0
    flow_min_tracked: int = 24
    flow_max_corners: int = 128
    flow_quality_level: float = 0.01
    flow_min_distance: float = 7.0
    flow_block_size: int = 7

    def __post_init__(self) -> None:
        for name in ("min_inlier_ratio", "flow_quality_level"):
            _validate_number(name, getattr(self, name), minimum=0, maximum=1)
        if self.flow_quality_level == 0:
            raise ValueError("flow_quality_level must be positive")
        for name in ("ransac_reproj_thresh", "flow_min_distance"):
            _validate_number(name, getattr(self, name), minimum=0)
        if self.ransac_reproj_thresh == 0:
            raise ValueError("ransac_reproj_thresh must be positive")
        for name, minimum in (
            ("flow_min_tracked", 2),
            ("flow_max_corners", 2),
            ("flow_block_size", 2),
        ):
            _validate_integer(name, getattr(self, name), minimum)
        if self.flow_max_corners < self.flow_min_tracked:
            raise ValueError("flow_max_corners must be >= flow_min_tracked")


def _validate_number(
    name: str, value: float, *, minimum: float, maximum: float | None = None
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < minimum
        or (maximum is not None and value > maximum)
    ):
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum or 'inf'}]")


def _validate_integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


_INTERNAL_ONLY_OUTPUTS = frozenset(
    {
        "camera_inlier_ratio_mean",
        "camera_motion_low_texture_ratio",
        "camera_motion_unestimated_pairs",
        "camera_motion_evaluated",
    }
)
_RETIRED_OUTPUTS = frozenset(
    {"camera_stable_ratio", "camera_motion_px_mean", "camera_motion_report"}
)


def compute_motion_signals(
    previous_gray: Any, gray: Any, *, settings: MotionSettings
) -> dict[str, Any]:
    """Score one equal-sized uint8 gray pair; unavailable geometry stays null."""
    cv2, np = load_media_dependencies()
    if (
        previous_gray.ndim != 2
        or previous_gray.shape != gray.shape
        or previous_gray.dtype != np.uint8
        or gray.dtype != np.uint8
        or not previous_gray.size
    ):
        raise EpisodeDataError("camera motion requires equal-sized nonempty uint8 gray frames")
    result: dict[str, Any] = {
        "reason": "insufficient_corners",
        "tracked_points": 0,
        "camera_motion_px": None,
        "inlier_ratio": None,
        "diff_score": float(np.mean(cv2.absdiff(previous_gray, gray))) / 255.0,
    }
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=settings.flow_max_corners,
        qualityLevel=settings.flow_quality_level,
        minDistance=settings.flow_min_distance,
        blockSize=settings.flow_block_size,
    )
    if points is None or len(points) < settings.flow_min_tracked:
        return result
    following, status, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
    result["reason"] = "lost_tracks"
    if following is None or status is None:
        return result
    valid = status.reshape(-1) > 0
    before = points.reshape(-1, 2)
    after = following.reshape(-1, 2)
    valid &= np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
    result["tracked_points"] = int(valid.sum())
    if result["tracked_points"] < settings.flow_min_tracked:
        return result
    before = before[valid].astype(np.float32)
    after = after[valid].astype(np.float32)
    model, mask = cv2.estimateAffinePartial2D(
        before, after, method=cv2.RANSAC, ransacReprojThreshold=settings.ransac_reproj_thresh
    )
    result["reason"] = "invalid_global_model"
    if model is None or mask is None or not np.isfinite(model).all():
        return result
    inliers = mask.reshape(-1).astype(bool)
    if not inliers.any():
        return result
    displacement = np.linalg.norm(before @ model[:, :2].T + model[:, 2] - before, axis=1)
    motion = float(np.median(displacement[inliers]))
    ratio = float(inliers.mean())
    result.update(camera_motion_px=motion, inlier_ratio=ratio)
    if ratio < settings.min_inlier_ratio:
        result["reason"] = "incoherent_motion"
    else:
        result["reason"] = "estimated"
    return result


@component(
    name="camera_motion_filter", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",)
)
class CameraMotionFilterOperator(Operator):
    """Publish motion measurements for offline selection without filtering Episodes."""

    GOVERNANCE_OUTPUTS = PipelineOutputs(
        scores=tuple(
            PipelineOutputDeclaration(key=key, physical_name=key, catalog_visible=True)
            for key in (
                "camera_motion_ratio_mean",
                "camera_large_motion_ratio",
                "camera_motion_reliable_ratio",
            )
        ),
        attributes=(
            PipelineOutputDeclaration(
                key="camera_motion_sampled_pairs",
                physical_name="camera_motion_sampled_pairs",
                physical_type=GovernanceOutputType.INT64,
                catalog_visible=True,
            ),
        ),
    )

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, Any], outputs: PipelineOutputs
    ) -> None:
        internal = {item.key for item in (*outputs.scores, *outputs.attributes, *outputs.tags)} & (
            _INTERNAL_ONLY_OUTPUTS | _RETIRED_OUTPUTS
        )
        if internal:
            raise ConfigurationError(
                "camera_motion_filter outputs are retired or internal diagnostics: "
                f"{', '.join(sorted(internal))}; remove their output declarations "
                "and use a new Execution"
            )

    @staticmethod
    def validate_configuration(
        *,
        streams: Sequence[str] | None = None,
        skip_frames: int = 15,
        decode_width: int = 448,
        decode_height: int = 256,
        min_inlier_ratio: float = 0.30,
        ransac_reproj_thresh: float = 3.0,
        flow_min_tracked: int = 24,
        flow_max_corners: int = 128,
        flow_quality_level: float = 0.01,
        flow_min_distance: float = 7.0,
        flow_block_size: int = 7,
        large_motion_threshold: float = 0.02,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        _validate_number("large_motion_threshold", large_motion_threshold, minimum=0)
        if streams is not None and (
            isinstance(streams, str)
            or not isinstance(streams, Sequence)
            or not streams
            or any(not isinstance(s, str) or not s.strip() for s in streams)
            or len(set(streams)) != len(streams)
        ):
            raise ValueError("streams must contain unique nonempty names or be null")
        _validate_integer("skip_frames", skip_frames, 1)
        _validate_integer("decode_width", decode_width, 16)
        _validate_integer("decode_height", decode_height, 16)
        MotionSettings(
            min_inlier_ratio,
            ransac_reproj_thresh,
            flow_min_tracked,
            flow_max_corners,
            flow_quality_level,
            flow_min_distance,
            flow_block_size,
        )
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")

    def __init__(
        self,
        *,
        streams: Sequence[str] | None = None,
        skip_frames: int = 15,
        decode_width: int = 448,
        decode_height: int = 256,
        min_inlier_ratio: float = 0.30,
        ransac_reproj_thresh: float = 3.0,
        flow_min_tracked: int = 24,
        flow_max_corners: int = 128,
        flow_quality_level: float = 0.01,
        flow_min_distance: float = 7.0,
        flow_block_size: int = 7,
        large_motion_threshold: float = 0.02,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        self.validate_configuration(
            streams=streams,
            skip_frames=skip_frames,
            decode_width=decode_width,
            decode_height=decode_height,
            min_inlier_ratio=min_inlier_ratio,
            ransac_reproj_thresh=ransac_reproj_thresh,
            flow_min_tracked=flow_min_tracked,
            flow_max_corners=flow_max_corners,
            flow_quality_level=flow_quality_level,
            flow_min_distance=flow_min_distance,
            flow_block_size=flow_block_size,
            large_motion_threshold=large_motion_threshold,
            media_accessor_factory=media_accessor_factory,
        )
        super().__init__(
            name="camera_motion_filter",
            properties=OperatorProperties(
                deterministic=True, idempotent=True, has_side_effects=False, allows_retry=True
            ),
        )
        self.streams = tuple(streams) if streams is not None else None
        self.skip_frames = skip_frames
        self.decode_size = (decode_width, decode_height)
        self.large_motion_threshold = large_motion_threshold
        self.settings = MotionSettings(
            min_inlier_ratio,
            ransac_reproj_thresh,
            flow_min_tracked,
            flow_max_corners,
            flow_quality_level,
            flow_min_distance,
            flow_block_size,
        )
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None

    def setup(self) -> None:
        selected: frozenset[tuple[str, str]] | None = getattr(
            self, "_selected_governance_outputs", None
        )
        retired = {key for _, key in selected or ()} & _RETIRED_OUTPUTS
        if retired:
            raise ConfigurationError(
                "camera_motion_filter outputs retired: "
                f"{', '.join(sorted(retired))}; remove their declarations and use a new Execution"
            )
        load_media_dependencies()
        if self._media_accessor is None and self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()

    def process_episode(self, episode: Episode) -> None:
        self.setup()
        cv2, _ = load_media_dependencies()
        try:
            self._process_episode(episode)
        except (DataInvariantError, cv2.error) as error:
            raise EpisodeDataError(
                f"episode={episode.episode_uid} stage={self.name}: {error}"
            ) from error

    def _process_episode(self, episode: Episode) -> None:
        cv2, _ = load_media_dependencies()
        streams = self.streams or tuple(sorted(episode.media))
        if not streams:
            raise EpisodeDataError("camera_motion_filter requires at least one video stream")
        sampled_pairs = low_texture_pairs = 0
        motion_estimated_pairs = 0
        inlier_ratio_sum = motion_ratio_sum = 0.0
        reliable_pairs = 0
        large_motion_pairs = 0
        motion_scale = max(self.decode_size)
        for stream in streams:
            if stream not in episode.media:
                raise EpisodeDataError(f"camera_motion_filter media stream {stream!r} is missing")
            with open_video_capture(episode, stream, self._media_accessor) as capture:
                total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if total < 1 or not math.isfinite(fps) or fps <= 0:
                    raise DataInvariantError("episode media reports no frames or usable frame rate")
                previous_gray = None
                for sample in _iter_capture_rgb_frames(
                    capture,
                    frame_indices=range(0, total, self.skip_frames),
                    total_frames=total,
                    fps=fps,
                    stream=stream,
                ):
                    gray = cv2.cvtColor(
                        cv2.resize(sample.frame, self.decode_size), cv2.COLOR_RGB2GRAY
                    )
                    if previous_gray is not None:
                        signals = compute_motion_signals(
                            previous_gray, gray, settings=self.settings
                        )
                        sampled_pairs += 1
                        low_texture_pairs += int(signals["reason"] == "insufficient_corners")
                        r, d = signals["inlier_ratio"], signals["camera_motion_px"]
                        if r is not None and d is not None:
                            motion_estimated_pairs += 1
                            inlier_ratio_sum += r
                            motion_ratio_sum += d / motion_scale
                            if r >= self.settings.min_inlier_ratio:
                                reliable_pairs += 1
                                if d / motion_scale > self.large_motion_threshold:
                                    large_motion_pairs += 1
                    previous_gray = gray
        low_texture_ratio = low_texture_pairs / sampled_pairs if sampled_pairs else 0.0
        values = {
            "camera_motion_low_texture_ratio": low_texture_ratio,
            "camera_motion_sampled_pairs": sampled_pairs,
            "camera_motion_unestimated_pairs": sampled_pairs - motion_estimated_pairs,
            "camera_inlier_ratio_mean": (
                inlier_ratio_sum / motion_estimated_pairs if motion_estimated_pairs else None
            ),
            "camera_motion_ratio_mean": (
                motion_ratio_sum / motion_estimated_pairs if motion_estimated_pairs else None
            ),
            "camera_large_motion_ratio": large_motion_pairs / reliable_pairs
            if reliable_pairs
            else None,
            "camera_motion_reliable_ratio": reliable_pairs / sampled_pairs
            if sampled_pairs
            else None,
        }
        result: dict[str, Any] = {
            **values,
            "motion_support": {
                "large_motion_threshold": self.large_motion_threshold,
                "reliable_pairs": reliable_pairs,
                "large_motion_pairs": large_motion_pairs,
            },
        }
        store_operator_result(episode, self.name, result)
        selected = getattr(self, "_selected_governance_outputs", None)
        declared = self.GOVERNANCE_OUTPUTS
        published_scores = {item.key for item in declared.scores}
        published_attributes = {item.key for item in declared.attributes}
        published_tags = {item.key for item in declared.tags}
        for key, value in values.items():
            if value is None:
                continue
            if key in published_scores:
                source = "scores"
            elif key in published_attributes:
                source = "attributes"
            else:
                continue
            if selected is None or (source, key) in selected:
                if source == "scores":
                    episode.record_score(key, float(value), stage_name=self.name)
                else:
                    episode.record_attribute(key, value, stage_name=self.name)
        if "camera_motion_evaluated" in published_tags and (
            selected is None or ("tags", "camera_motion_evaluated") in selected
        ):
            episode.add_tag("camera_motion_evaluated", stage_name=self.name)
        episode.record_passed(
            self.name,
            f"motion measurements completed; sampled_pairs={sampled_pairs}; "
            f"estimated_pairs={motion_estimated_pairs}; reliable_pairs={reliable_pairs}",
        )
