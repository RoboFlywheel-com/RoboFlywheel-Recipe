"""Single-pass video quality metrics for LeRobot media streams."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, DataInvariantError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.common.observability.common.redaction import sanitize_text
from recipe.common.utils import round_persisted_float
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.stages.operators._dataset_semantics import (
    resolve_source_name,
    semantic_camera_roles,
    semantic_groups,
)
from recipe.govern.stages.operators._frame_detections import frame_bitmap, store_frame_detections
from recipe.govern.stages.operators._video import (
    acquire_video,
    load_media_dependencies,
    video_uri,
)

if TYPE_CHECKING:
    from recipe.govern.spec import PipelineOutputs

BLACK_FRAME_MEAN_THRESHOLD = 8.0
BLACK_FRAME_STD_THRESHOLD = 5.0
SOLID_FRAME_STD_THRESHOLD = 3.0
CORRUPTED_ROW_DUPLICATE_RATIO = 0.4
POSITION_RECORD_LIMIT = 50
FALLBACK_FPS = 30.0
FROZEN_PIXEL_DIFF_THRESHOLD = 1.0
FROZEN_EDGE_RATIO = 0.1
SCENE_CUT_MIN_DIFF_THRESHOLD = 25.0
SCENE_CUT_FORWARD_JUMP_RATIO = 5.0
SCENE_CUT_FORWARD_WINDOW = 5
SCENE_CUT_DENSITY_THRESHOLD = 0.02
TIMESTAMP_JUMP_MULTIPLIER = 3.0
CPBD_BLUR_THRESHOLD = 0.55
EXPOSURE_ERROR_THRESHOLD = 0.4
EXPOSURE_GAUSSIAN_SIGMA = 0.5
LOW_CONTRAST_STD_THRESHOLD = 20.0
BLACK_BORDER_RATIO = 0.1
DUPLICATE_HASH_SIZE = 16
DUPLICATE_MIN_DISTANCE = 20
DUPLICATE_MAX_SEARCH_DISTANCE = 1024
DUPLICATE_SEGMENT_MIN_LENGTH = 3
DUPLICATE_HASH_DISTANCE_THRESHOLD = 30
DUPLICATE_MAD_MULTIPLIER = 1.5
DUPLICATE_VERIFY_THUMB_SIZE = 64
DUPLICATE_SEGMENT_GAP_TOLERANCE = 2
DEFAULT_DECODE_THREADS = 0
DEFAULT_STATIC_DIFF_DOWNSAMPLE_FACTOR = 4
DEFAULT_CORRUPTED_DOWNSAMPLE_FACTOR = 4
DEFAULT_FRAME_CHANGE_THRESHOLD = 50.0
_AUXILIARY_VIDEO_TOKEN = re.compile(r"(?<![a-z0-9])(?:depth|semantic|semantics)(?![a-z0-9])", re.I)
_CAMEL_CASE_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
QC_VIDEO_DETAILS_KEY = "qc_video_details"
_STREAM_SCORES_OUTPUT = "video_quality_stream_scores_json"
_SCORE_RATES = {
    "video_blur_score": ("visual_metrics", "blur_frame_rate"),
    "video_exposure_score": ("visual_metrics", "exposure_abnormal_frame_rate"),
    "video_low_contrast_score": ("visual_metrics", "low_contrast_frame_rate"),
    "video_frozen_frame_score": ("temporal_metrics", "frozen_frame_rate"),
    "video_dropped_frame_score": ("temporal_metrics", "dropped_frame_rate"),
    "video_corrupted_frame_score": ("frame_metrics", "corrupted_frame_rate"),
}


@component(name="video_quality", kind=ComponentKind.OPERATOR, inject=("media_accessor_factory",))
class VideoQualityOperator(Operator):
    """Record classic per-stream video quality metrics without filtering data."""

    @staticmethod
    def resolve_governance_outputs(
        parameters: Mapping[str, Any], outputs: PipelineOutputs
    ) -> PipelineOutputs:
        from recipe.govern.spec import PipelineOutputDeclaration

        if (
            parameters["emit_stream_scores"] is True
            and _STREAM_SCORES_OUTPUT not in outputs.attribute_keys
        ):
            declaration = PipelineOutputDeclaration(
                key=_STREAM_SCORES_OUTPUT,
                physical_name=_STREAM_SCORES_OUTPUT,
                physical_type=GovernanceOutputType.STRING,
            )
            return replace(outputs, attributes=(*outputs.attributes, declaration))
        return outputs

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, Any], outputs: PipelineOutputs
    ) -> None:
        stream_scores = [
            output for output in outputs.attributes if output.key == _STREAM_SCORES_OUTPUT
        ]
        if (
            _STREAM_SCORES_OUTPUT in (*outputs.score_keys, *outputs.tag_keys)
            or len(stream_scores) != int(parameters["emit_stream_scores"])
            or any(
                output.physical_type is not GovernanceOutputType.STRING or output.required
                for output in stream_scores
            )
        ):
            raise ValueError(
                f"{_STREAM_SCORES_OUTPUT} must be a nullable string attribute "
                "declared once when emit_stream_scores is enabled"
            )
        candidate_types = {
            "video_frame_change_candidate_count": GovernanceOutputType.INT64,
            "video_frame_change_candidates_json": GovernanceOutputType.STRING,
        }
        candidate_outputs = {
            output.key: output for output in outputs.attributes if output.key in candidate_types
        }
        wrong_kind = any(
            output.key in candidate_types for output in (*outputs.scores, *outputs.tags)
        )
        enabled = parameters["emit_frame_change_candidates"]
        if (
            wrong_kind
            or enabled != bool(candidate_outputs)
            or candidate_outputs
            and (
                candidate_outputs.keys() != candidate_types.keys()
                or any(
                    output.physical_type is not candidate_types[key] or output.required
                    for key, output in candidate_outputs.items()
                )
            )
        ):
            raise ValueError(
                "video_quality emit_frame_change_candidates requires both nullable "
                "attributes video_frame_change_candidate_count (int64) and "
                "video_frame_change_candidates_json (string); disabled mode must "
                "not declare either attribute"
            )

    @staticmethod
    def validate_configuration(
        *,
        streams: Sequence[str] | None = None,
        main_view_only: bool = False,
        sample_frame_interval: int = 1,
        frozen_frame_min_consecutive: int = 10,
        decode_threads: int = DEFAULT_DECODE_THREADS,
        static_diff_downsample_factor: int = DEFAULT_STATIC_DIFF_DOWNSAMPLE_FACTOR,
        corrupted_downsample_factor: int = DEFAULT_CORRUPTED_DOWNSAMPLE_FACTOR,
        emit_cpbd_score: bool = False,
        emit_stream_scores: bool = True,
        emit_frame_change_candidates: bool = False,
        frame_change_threshold: float = DEFAULT_FRAME_CHANGE_THRESHOLD,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        if not isinstance(main_view_only, bool):
            raise ValueError("main_view_only must be a boolean")
        if main_view_only and streams is not None:
            raise ValueError("main_view_only cannot be combined with streams")
        if isinstance(streams, str) or streams is not None and not isinstance(streams, Sequence):
            raise ValueError("streams must be a sequence of non-empty strings or null")
        if streams is not None and (
            not streams or any(not isinstance(item, str) or not item for item in streams)
        ):
            raise ValueError("streams must contain non-empty strings")
        if (
            not isinstance(sample_frame_interval, int)
            or isinstance(sample_frame_interval, bool)
            or sample_frame_interval < 1
        ):
            raise ValueError("sample_frame_interval must be a positive integer")
        if (
            not isinstance(frozen_frame_min_consecutive, int)
            or isinstance(frozen_frame_min_consecutive, bool)
            or frozen_frame_min_consecutive < 1
        ):
            raise ValueError("frozen_frame_min_consecutive must be a positive integer")
        for name, value, minimum in (
            ("decode_threads", decode_threads, 0),
            ("static_diff_downsample_factor", static_diff_downsample_factor, 1),
            ("corrupted_downsample_factor", corrupted_downsample_factor, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if not isinstance(emit_cpbd_score, bool):
            raise ValueError("emit_cpbd_score must be a boolean")
        if not isinstance(emit_stream_scores, bool):
            raise ValueError("emit_stream_scores must be a boolean")
        if not isinstance(emit_frame_change_candidates, bool):
            raise ValueError("emit_frame_change_candidates must be a boolean")
        if (
            isinstance(frame_change_threshold, bool)
            or not isinstance(frame_change_threshold, (int, float))
            or not 0 <= frame_change_threshold <= 255
            or not math.isfinite(frame_change_threshold)
        ):
            raise ValueError("frame_change_threshold must be a finite number in [0, 255]")

    def __init__(
        self,
        *,
        streams: Sequence[str] | None = None,
        main_view_only: bool = False,
        sample_frame_interval: int = 1,
        frozen_frame_min_consecutive: int = 10,
        decode_threads: int = DEFAULT_DECODE_THREADS,
        static_diff_downsample_factor: int = DEFAULT_STATIC_DIFF_DOWNSAMPLE_FACTOR,
        corrupted_downsample_factor: int = DEFAULT_CORRUPTED_DOWNSAMPLE_FACTOR,
        emit_cpbd_score: bool = False,
        emit_stream_scores: bool = True,
        emit_frame_change_candidates: bool = False,
        frame_change_threshold: float = DEFAULT_FRAME_CHANGE_THRESHOLD,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        VideoQualityOperator.validate_configuration(
            streams=streams,
            main_view_only=main_view_only,
            sample_frame_interval=sample_frame_interval,
            frozen_frame_min_consecutive=frozen_frame_min_consecutive,
            decode_threads=decode_threads,
            static_diff_downsample_factor=static_diff_downsample_factor,
            corrupted_downsample_factor=corrupted_downsample_factor,
            emit_cpbd_score=emit_cpbd_score,
            emit_stream_scores=emit_stream_scores,
            emit_frame_change_candidates=emit_frame_change_candidates,
            frame_change_threshold=frame_change_threshold,
            media_accessor_factory=media_accessor_factory,
        )
        load_media_dependencies()
        try:
            self._av: Any = import_module("av")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "video_quality requires the 'media' extra "
                "(pip install 'roboflywheel-recipe[media]')"
            ) from error
        super().__init__(
            name="video_quality",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.streams = tuple(streams) if streams is not None else None
        if main_view_only:
            warnings.warn(
                "video_quality.main_view_only is deprecated; omit it to evaluate all eligible "
                "streams or set streams to select video keys explicitly",
                DeprecationWarning,
                stacklevel=2,
            )
        self.main_view_only = main_view_only
        self.sample_frame_interval = sample_frame_interval
        self.frozen_frame_min_consecutive = frozen_frame_min_consecutive
        self.decode_threads = decode_threads
        self.static_diff_downsample_factor = static_diff_downsample_factor
        self.corrupted_downsample_factor = corrupted_downsample_factor
        self.emit_cpbd_score = emit_cpbd_score
        self.emit_stream_scores = emit_stream_scores
        self.emit_frame_change_candidates = emit_frame_change_candidates
        self.frame_change_threshold = float(frame_change_threshold)
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None

    def process_episode(self, episode: Episode) -> None:
        streams = self.streams or tuple(sorted(episode.media))
        if self.main_view_only:
            views = semantic_groups(episode, "main_video_view")
            key = views[0].get("key_name") if views else None
            if not isinstance(key, str) or not key:
                raise EpisodeDataError(
                    "video_quality main_view_only requires main_video_view[0].key_name"
                )
            streams = (resolve_source_name(episode, key),)
        if self._media_accessor is None and self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        reports: list[dict[str, Any]] = []
        frame_findings: list[dict[str, Any]] = []
        errors: list[str] = []
        dataset_prefix = episode.source_ref.dataset_uri.rstrip("/") + "/"
        for stream in streams:
            semantic_roles = list(semantic_camera_roles(episode, stream))
            if stream in episode.media:
                media_path = urlsplit(video_uri(episode, stream).removeprefix(dataset_prefix)).path
                identifiers = f"{stream}/{unquote(media_path)}"
                if (
                    "depth" in semantic_roles
                    or _AUXILIARY_VIDEO_TOKEN.search(identifiers)
                    or _AUXILIARY_VIDEO_TOKEN.search(_CAMEL_CASE_BOUNDARY.sub(" ", identifiers))
                ):
                    continue
            try:
                with acquire_video(episode, stream, self._media_accessor) as video:
                    if isinstance(video, Path):
                        report, findings = self._analyze_stream(episode, stream, video)
                    else:
                        report, findings = self._analyze_stream(
                            episode, stream, video.path, video_content_box=video.video_content_box
                        )
                report["semantic_roles"] = semantic_roles
                reports.append(report)
                frame_findings.append(findings)
                if not report["success"]:
                    errors.append(f"{stream}: {report['error_message']}")
            except (DataInvariantError, EpisodeDataError, self._av.error.InvalidDataError) as error:
                message = str(error)
                reports.append(
                    {
                        "success": False,
                        "stream": stream,
                        "semantic_roles": semantic_roles,
                        "video_uri": video_uri(episode, stream) if stream in episode.media else "",
                        "error_message": message,
                    }
                )
                frame_findings.append({"stream": stream, "success": False})
                errors.append(f"{stream}: {message}")
        error_message = "; ".join(errors)
        result: dict[str, Any] = {
            "success": not errors,
            "streams": reports,
            "multi_view_sync": _multi_view_sync(reports),
            "error_message": error_message,
        }
        if self.emit_stream_scores:
            result[QC_VIDEO_DETAILS_KEY] = {
                report["stream"]: {
                    "success": report["success"],
                    "semantic_roles": report["semantic_roles"],
                    **(
                        {"error_message": sanitize_text(report["error_message"], limit=1000)}
                        if not report["success"]
                        else {}
                    ),
                }
                for report in reports
            }
            stream_scores = {
                report["stream"]: {
                    "success": report["success"],
                    "scores": self._stream_scores(report),
                }
                for report in reports
            }
            episode.record_attribute(
                _STREAM_SCORES_OUTPUT,
                json.dumps(
                    stream_scores,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                stage_name=self.name,
            )
        store_operator_result(episode, self.name, result)
        store_frame_detections(
            episode,
            self.name,
            {"streams": frame_findings},
        )
        episode.add_tag("video_quality_evaluated", stage_name=self.name)
        episode.record_attribute("video_quality_stream_count", len(reports), stage_name=self.name)
        if errors:
            episode.add_tag("video_quality_failed", stage_name=self.name)
            episode.mark_failed(self.name, error_message)
            return
        if self.emit_frame_change_candidates and reports:
            candidates = {
                report["stream"]: report["anomaly_positions"]["frame_change_candidates"]
                for report in reports
            }
            episode.record_attribute(
                "video_frame_change_candidate_count",
                sum(len(items) for items in candidates.values()),
                stage_name=self.name,
            )
            episode.record_attribute(
                "video_frame_change_candidates_json",
                json.dumps(
                    {
                        "threshold": self.frame_change_threshold,
                        "static_diff_downsample_factor": self.static_diff_downsample_factor,
                        "streams": candidates,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
                stage_name=self.name,
            )
        episode.add_tag("video_quality_passed", stage_name=self.name)
        for name, (section, key) in _SCORE_RATES.items():
            values = [float(report[section][key]) for report in reports]
            if values:
                worst_rate = max(values)
                episode.record_score(name, 1.0 - worst_rate, stage_name=self.name)
                if worst_rate > 0:
                    episode.add_tag(name.removesuffix("_score") + "_detected", stage_name=self.name)
        if self.emit_cpbd_score:
            cpbd_scores = [
                float(report["visual_metrics"]["avg_cpbd"])
                for report in reports
                if report["visual_metrics"]["sampled_frame_count"] > 0
            ]
            if cpbd_scores:
                episode.record_score("video_cpbd_score", min(cpbd_scores), stage_name=self.name)
        episode.record_score(
            "video_multiview_sync_offset_seconds",
            result["multi_view_sync"]["max_first_pts_offset_seconds"],
            stage_name=self.name,
        )
        episode.record_passed(self.name, f"checked_streams={len(reports)}")

    def _stream_scores(self, report: Mapping[str, Any]) -> dict[str, float | None] | None:
        if not report["success"] or not report["frame_metrics"]["decoded_frame_count"]:
            return None
        scores: dict[str, float | None] = {
            name: round_persisted_float(1.0 - float(report[section][key]))
            for name, (section, key) in _SCORE_RATES.items()
        }
        visual = report["visual_metrics"]
        scores["video_cpbd_score"] = (
            round_persisted_float(float(visual["avg_cpbd"]))
            if self.emit_cpbd_score and visual["sampled_frame_count"]
            else None
        )
        return scores

    def _analyze_stream(
        self,
        episode: Episode,
        stream: str,
        path: Path,
        *,
        video_content_box: tuple[int, int, int, int] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cv2, np = load_media_dependencies()
        container = self._av.open(str(path), options={"threads": str(self.decode_threads)})
        try:
            video_stream = next((item for item in container.streams if item.type == "video"), None)
            if video_stream is None:
                raise EpisodeDataError("media file has no video stream")
            video_stream.codec_context.thread_count = self.decode_threads
            video_stream.codec_context.thread_type = self._av.codec.context.ThreadType.FRAME
            average_rate = _read_stream_fps(video_stream)
            time_base = _as_float(video_stream.time_base)
            result = _empty_stream_report(
                stream=stream,
                uri=video_uri(episode, stream),
                container_name=str(getattr(container.format, "name", "")),
                codec_name=str(getattr(video_stream.codec_context, "name", "")),
                pixel_format=str(
                    getattr(getattr(video_stream.codec_context, "format", None), "name", "")
                ),
                fps=average_rate,
            )
            codec_context = video_stream.codec_context
            result["encoding"]["bit_depth"] = _bit_depth(codec_context)
            result["encoding"]["has_audio_track"] = any(
                item.type == "audio" for item in container.streams
            )
            frame_metrics = result["frame_metrics"]
            anomaly_positions = result["anomaly_positions"]
            frame_change_candidates: list[dict[str, Any]] = []
            if self.emit_frame_change_candidates:
                result["frame_change_threshold"] = self.frame_change_threshold
                anomaly_positions["frame_change_candidates"] = frame_change_candidates
            visual = result["visual_metrics"]
            metadata_fps = _as_float(episode.metadata.get("fps"))
            effective_fps = (
                average_rate
                if average_rate > 0
                else metadata_fps
                if metadata_fps > 0
                else FALLBACK_FPS
            )
            expected_interval = 1.0 / effective_fps
            previous_small_gray: Any | None = None
            previous_time: float | None = None
            exposure = _ExposureDetector(np, video_content_box)
            pixel_diffs: list[float | None] = []
            frame_index = 0
            for frame in _decode_packets(container, video_stream):
                if frame is None:
                    frame_metrics["decode_error_packet_count"] += 1
                    continue
                frame_metrics["decoded_frame_count"] += 1

                current_time = _frame_time_seconds(frame, time_base)
                encoding = result["encoding"]
                if frame_index == 0 and current_time is not None:
                    encoding["first_pts_seconds"] = current_time
                if current_time is not None:
                    encoding["last_pts_seconds"] = current_time
                if previous_time is not None and current_time is not None:
                    pts_gap = current_time - previous_time
                    temporal = result["temporal_metrics"]
                    if pts_gap > expected_interval * 1.5:
                        temporal["dropped_frame_count"] += max(
                            0, round(pts_gap / expected_interval) - 1
                        )
                    if pts_gap > expected_interval * TIMESTAMP_JUMP_MULTIPLIER:
                        anomaly_positions["timestamp_jumps"].append(frame_index)

                is_sample_frame = frame_index % self.sample_frame_interval == 0
                try:
                    gray = frame.to_ndarray(format="gray")
                except Exception:  # noqa: BLE001 - malformed frame is a quality metric
                    frame_metrics["corrupted_frame_count"] += 1
                    anomaly_positions["corrupted_frames"].append(frame_index)
                    if frame_index:
                        pixel_diffs.append(None)
                    previous_small_gray = None
                    previous_time = current_time
                    frame_index += 1
                    continue

                is_black, is_solid, is_corrupted = _classify_invalid_frame(
                    gray, cv2, np, self.corrupted_downsample_factor
                )
                if is_black:
                    frame_metrics["black_frame_count"] += 1
                    anomaly_positions["black_frames"].append(frame_index)
                elif is_solid:
                    frame_metrics["solid_color_frame_count"] += 1
                    anomaly_positions["solid_color_frames"].append(frame_index)
                elif is_corrupted:
                    frame_metrics["corrupted_frame_count"] += 1
                    anomaly_positions["corrupted_frames"].append(frame_index)

                if self.static_diff_downsample_factor > 1:
                    height, width = gray.shape
                    small_gray = cv2.resize(
                        gray,
                        (
                            max(1, width // self.static_diff_downsample_factor),
                            max(1, height // self.static_diff_downsample_factor),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    small_gray = gray
                if previous_small_gray is not None:
                    pixel_diff = float(cv2.mean(cv2.absdiff(small_gray, previous_small_gray))[0])
                    pixel_diffs.append(pixel_diff)
                    if (
                        self.emit_frame_change_candidates
                        and pixel_diff > self.frame_change_threshold
                    ):
                        frame_change_candidates.append(
                            {
                                "before_frame": frame_index - 1,
                                "after_frame": frame_index,
                                "pixel_diff": pixel_diff,
                                "pts_before_seconds": previous_time,
                                "pts_after_seconds": current_time,
                            }
                        )
                elif frame_index:
                    pixel_diffs.append(None)
                previous_small_gray = small_gray

                if is_sample_frame:
                    cpbd = _compute_cpbd(gray, cv2, np)
                    visual["sampled_frame_count"] += 1
                    visual["cpbd_sum"] += cpbd
                    if cpbd < CPBD_BLUR_THRESHOLD:
                        visual["blur_frame_count"] += 1
                if is_sample_frame:
                    if exposure.is_abnormal(gray):
                        visual["exposure_abnormal_frame_count"] += 1
                    if float(gray.std()) < LOW_CONTRAST_STD_THRESHOLD:
                        visual["low_contrast_frame_count"] += 1
                    if frame_index == 0:
                        visual["black_border_detected"] = _detect_black_border(gray, np)

                if gray.size:
                    visual["highlight_ratio_sum"] += float(np.count_nonzero(gray > 240)) / gray.size
                    visual["shadow_ratio_sum"] += float(np.count_nonzero(gray < 15)) / gray.size
                    visual["brightness_sum"] += float(gray.mean())
                    visual["histogram_frame_count"] += 1

                previous_time = current_time
                frame_index += 1

            temporal = _temporal_metrics(pixel_diffs, self.frozen_frame_min_consecutive, np)
            if self.emit_frame_change_candidates:
                temporal["frame_change_candidate_count"] = len(frame_change_candidates)
            temporal["dropped_frame_count"] = result["temporal_metrics"]["dropped_frame_count"]
            temporal["timestamp_jump_count"] = len(result["anomaly_positions"]["timestamp_jumps"])
            total_frames = frame_metrics["decoded_frame_count"]
            temporal["dropped_frame_rate"] = _rate(temporal["dropped_frame_count"], total_frames)
            temporal["frozen_frame_rate"] = _rate(temporal["frozen_frame_count"], total_frames)
            result["temporal_metrics"] = temporal
            result["anomaly_positions"]["timestamp_jumps"] = result["anomaly_positions"][
                "timestamp_jumps"
            ][:20]
            result["anomaly_positions"]["scene_cuts"] = temporal.pop("scene_cut_positions")
            frozen_frames = temporal.pop("frozen_frame_positions")
            result["anomaly_positions"]["frozen_frames"] = frozen_frames[:20]
            sampled = visual["sampled_frame_count"]
            visual["avg_cpbd"] = visual.pop("cpbd_sum") / sampled if sampled else 0.0
            visual["blur_frame_rate"] = _rate(visual["blur_frame_count"], total_frames)
            visual["exposure_abnormal_frame_rate"] = _rate(
                visual["exposure_abnormal_frame_count"], total_frames
            )
            visual["low_contrast_frame_rate"] = _rate(
                visual["low_contrast_frame_count"], total_frames
            )
            histogram_frames = visual.pop("histogram_frame_count")
            visual["avg_highlight_ratio"] = (
                visual.pop("highlight_ratio_sum") / histogram_frames if histogram_frames else 0.0
            )
            visual["avg_shadow_ratio"] = (
                visual.pop("shadow_ratio_sum") / histogram_frames if histogram_frames else 0.0
            )
            visual["avg_brightness"] = (
                visual.pop("brightness_sum") / histogram_frames if histogram_frames else 0.0
            )
            black_frames = anomaly_positions["black_frames"]
            for metric in ("black", "solid_color", "corrupted"):
                count = frame_metrics[f"{metric}_frame_count"]
                frame_metrics[f"{metric}_frame_rate"] = _rate(count, total_frames)
                positions = f"{metric}_frames"
                result["anomaly_positions"][positions] = result["anomaly_positions"][positions][
                    :POSITION_RECORD_LIMIT
                ]
            if frame_metrics["decode_error_packet_count"]:
                result["error_message"] = (
                    "InvalidDataError: "
                    f"decode_error_packet_count={frame_metrics['decode_error_packet_count']}, "
                    f"decoded_frame_count={total_frames}"
                )
                return result, {"stream": stream, "success": False}
            result["success"] = True
            return result, {
                "stream": stream,
                "success": True,
                "frame_count": total_frames,
                "black_frames": frame_bitmap(total_frames, black_frames),
                "frozen_frames": frame_bitmap(total_frames, frozen_frames),
            }
        finally:
            container.close()


def _empty_stream_report(
    *,
    stream: str,
    uri: str,
    container_name: str,
    codec_name: str,
    pixel_format: str,
    fps: float,
) -> dict[str, Any]:
    return {
        "success": False,
        "stream": stream,
        "video_uri": uri,
        "encoding": {
            "container_format": container_name,
            "codec": codec_name,
            "pixel_format": pixel_format,
            "fps": fps,
            "first_pts_seconds": None,
            "last_pts_seconds": None,
            "bit_depth": 0,
            "has_audio_track": False,
        },
        "frame_metrics": {
            "decoded_frame_count": 0,
            "black_frame_count": 0,
            "solid_color_frame_count": 0,
            "corrupted_frame_count": 0,
            "decode_error_packet_count": 0,
        },
        "temporal_metrics": {"dropped_frame_count": 0},
        "visual_metrics": {
            "sampled_frame_count": 0,
            "cpbd_sum": 0.0,
            "blur_frame_count": 0,
            "exposure_abnormal_frame_count": 0,
            "low_contrast_frame_count": 0,
            "highlight_ratio_sum": 0.0,
            "shadow_ratio_sum": 0.0,
            "brightness_sum": 0.0,
            "histogram_frame_count": 0,
            "black_border_detected": False,
        },
        "anomaly_positions": {
            "black_frames": [],
            "solid_color_frames": [],
            "corrupted_frames": [],
            "frozen_frames": [],
            "scene_cuts": [],
            "timestamp_jumps": [],
        },
        "error_message": "",
    }


def _temporal_metrics(pixel_diffs: list[float | None], minimum_run: int, np: Any) -> dict[str, Any]:
    static_ranges: list[list[int]] = []
    static_run_start: int | None = None
    for diff_index, diff in enumerate(pixel_diffs):
        if diff is not None and diff < FROZEN_PIXEL_DIFF_THRESHOLD:
            if static_run_start is None:
                static_run_start = diff_index
        elif static_run_start is not None:
            static_ranges.append([static_run_start, diff_index])
            static_run_start = None
    if static_run_start is not None:
        static_ranges.append([static_run_start, len(pixel_diffs)])

    frozen_positions: list[int] = []
    run_start: int | None = None
    max_static_segment_length = 0
    edge_count = int(len(pixel_diffs) * FROZEN_EDGE_RATIO)
    middle_end = len(pixel_diffs) - edge_count
    middle_range = range(edge_count, middle_end) if len(pixel_diffs) > edge_count * 2 else range(0)
    for diff_index in middle_range:
        diff = pixel_diffs[diff_index]
        if diff is not None and diff < FROZEN_PIXEL_DIFF_THRESHOLD:
            if run_start is None:
                run_start = diff_index
            continue
        if run_start is not None:
            run_length = diff_index - run_start
            max_static_segment_length = max(max_static_segment_length, run_length)
            if run_length >= minimum_run:
                frozen_positions.extend(range(run_start + 1, diff_index + 1))
        run_start = None
    if run_start is not None:
        run_length = middle_end - run_start
        max_static_segment_length = max(max_static_segment_length, run_length)
        if run_length >= minimum_run:
            frozen_positions.extend(range(run_start + 1, middle_end + 1))

    scene_cut_positions: list[int] = []
    if len(pixel_diffs) > SCENE_CUT_FORWARD_WINDOW:
        for diff_index in range(SCENE_CUT_FORWARD_WINDOW, len(pixel_diffs)):
            current = pixel_diffs[diff_index]
            window = pixel_diffs[diff_index - SCENE_CUT_FORWARD_WINDOW : diff_index]
            if current is None or any(value is None for value in window):
                continue
            baseline = max(
                float(np.median(window)),
                0.01,
            )
            if (
                current > SCENE_CUT_MIN_DIFF_THRESHOLD
                and current / baseline > SCENE_CUT_FORWARD_JUMP_RATIO
            ):
                scene_cut_positions.append(diff_index + 1)
    scene_cut_density = len(scene_cut_positions) / len(pixel_diffs) if pixel_diffs else 0.0
    if scene_cut_density <= SCENE_CUT_DENSITY_THRESHOLD:
        scene_cut_positions = []
    valid_diffs = [diff for diff in pixel_diffs if diff is not None]
    return {
        "pixel_diff_count": len(valid_diffs),
        "avg_pixel_diff": float(np.mean(valid_diffs)) if valid_diffs else 0.0,
        "frozen_frame_count": len(frozen_positions),
        "max_static_segment_length": max_static_segment_length,
        "static_frame_ranges": static_ranges,
        "scene_cut_count": len(scene_cut_positions),
        "scene_cut_positions": scene_cut_positions[:20],
        "timestamp_jump_count": 0,
        "frozen_frame_positions": frozen_positions,
    }


def _classify_invalid_frame(
    gray: Any,
    cv2: Any,
    np: Any,
    corrupted_downsample_factor: int = DEFAULT_CORRUPTED_DOWNSAMPLE_FACTOR,
) -> tuple[bool, bool, bool]:
    means, stds = cv2.meanStdDev(gray)
    mean = float(means[0, 0])
    std = float(stds[0, 0])
    if mean < BLACK_FRAME_MEAN_THRESHOLD and std < BLACK_FRAME_STD_THRESHOLD:
        return True, False, False
    if std < SOLID_FRAME_STD_THRESHOLD:
        return False, True, False
    gray = gray[::corrupted_downsample_factor, ::corrupted_downsample_factor]
    if gray.shape[0] < 2:
        return False, False, False
    row_diff = np.abs(gray[1:].astype(np.int16) - gray[:-1].astype(np.int16))
    duplicate_ratio = float(np.count_nonzero(row_diff.max(axis=1) == 0)) / row_diff.shape[0]
    return False, False, bool(duplicate_ratio > CORRUPTED_ROW_DUPLICATE_RATIO)


def _decode_packets(container: Any, video_stream: Any) -> Iterator[Any | None]:
    av = import_module("av")
    demux = iter(container.demux(video_stream))
    while True:
        try:
            packet = next(demux)
        except StopIteration:
            return
        except av.error.InvalidDataError:
            yield None
            return
        try:
            yield from packet.decode()
        except av.error.InvalidDataError:
            yield None


def _bit_depth(codec_context: Any) -> int:
    for name in ("bits_per_raw_sample", "bits_per_coded_sample"):
        value = getattr(codec_context, name, 0)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return 0


# Retained for potential future use; video_quality does not run duplicate detection.
def _compute_frame_hash(gray: Any, cv2: Any, np: Any) -> bytes:
    small = cv2.resize(
        gray,
        (DUPLICATE_HASH_SIZE, DUPLICATE_HASH_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    return bytes((small >= float(small.mean())).astype(np.uint8).tobytes())


def _detect_duplicate_segments(
    frame_hashes: list[bytes], frame_thumbs: list[Any], adjacent_diffs: list[float]
) -> list[list[int]]:
    np = import_module("numpy")
    count = len(frame_hashes)
    if count < DUPLICATE_SEGMENT_MIN_LENGTH * 2:
        return []
    median_diff = float(np.median(adjacent_diffs)) if adjacent_diffs else 0.0
    mad_limit = max(3.0, median_diff * DUPLICATE_MAD_MULTIPLIER)
    hash_values = [int.from_bytes(frame_hash, "little") for frame_hash in frame_hashes]
    segments: list[list[int]] = []
    # Stream matching diagonals so repeated frames cannot materialize quadratic pairs.
    for offset in range(DUPLICATE_MIN_DISTANCE, min(count - 2, DUPLICATE_MAX_SEARCH_DISTANCE) + 1):
        run_length = 0
        for source in range(count - 1 - offset):
            duplicate = source + offset
            distance = (hash_values[source] ^ hash_values[duplicate]).bit_count()
            match = False
            if distance <= DUPLICATE_HASH_DISTANCE_THRESHOLD:
                left = frame_thumbs[source]
                right = frame_thumbs[duplicate]
                match = left is right or np.array_equal(left, right)
                if not match:
                    thumb_diff = float(
                        np.abs(left.astype(np.int16) - right.astype(np.int16)).mean()
                    )
                    match = thumb_diff <= mad_limit
            if match:
                run_length += 1
            else:
                if run_length >= DUPLICATE_SEGMENT_MIN_LENGTH:
                    segments.append(
                        [source - run_length, source - 1, duplicate - run_length, duplicate - 1]
                    )
                run_length = 0
        if run_length >= DUPLICATE_SEGMENT_MIN_LENGTH:
            source_end = count - 2 - offset
            segments.append(
                [
                    source_end - run_length + 1,
                    source_end,
                    source_end + offset - run_length + 1,
                    source_end + offset,
                ]
            )
    segments.sort(key=lambda item: (item[0], item[2]))
    merged: list[list[int]] = []
    for segment in segments:
        if merged:
            last = merged[-1]
            adjacent = (
                segment[0] <= last[1] + DUPLICATE_SEGMENT_GAP_TOLERANCE
                or segment[2] <= last[3] + DUPLICATE_SEGMENT_GAP_TOLERANCE
            )
            same_offset = abs((segment[2] - segment[0]) - (last[2] - last[0])) <= 2
            if adjacent and same_offset:
                last[:] = [
                    min(last[0], segment[0]),
                    max(last[1], segment[1]),
                    min(last[2], segment[2]),
                    max(last[3], segment[3]),
                ]
                continue
        merged.append(segment)
    return merged


def _read_stream_fps(video_stream: Any) -> float:
    for attribute in ("average_rate", "guessed_rate", "base_rate"):
        rate = _as_float(getattr(video_stream, attribute, None))
        if rate > 0:
            return rate
    return 0.0


class _ExposureDetector:
    def __init__(self, np: Any, content_box: tuple[int, int, int, int] | None) -> None:
        self._np = np
        self._content_box = content_box
        self._weights: Any | None = None

    def is_abnormal(self, gray: Any) -> bool:
        if self._content_box is not None:
            left, top, right, bottom = self._content_box
            height, width = gray.shape
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise EpisodeDataError(
                    f"video content box {self._content_box} exceeds decoded frame {width}x{height}"
                )
            gray = gray[top:bottom, left:right]
        if self._weights is None or self._weights.shape != gray.shape:
            self._weights = _gaussian_weight_mask(int(gray.shape[0]), int(gray.shape[1]), self._np)
        weighted_mean = float(self._np.sum(gray * self._weights))
        return abs(weighted_mean - 127.5) / 127.5 > EXPOSURE_ERROR_THRESHOLD


def _gaussian_weight_mask(height: int, width: int, np: Any) -> Any:
    x_grid, y_grid = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    mask = np.exp(-(x_grid**2 + y_grid**2) / (2 * EXPOSURE_GAUSSIAN_SIGMA**2))
    return mask / mask.sum()


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _compute_cpbd(gray: Any, cv2: Any, np: Any) -> float:
    gradient_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_rows, edge_cols = np.where(np.sqrt(gradient_x**2 + gradient_y**2) > 20.0)
    valid = (
        (edge_rows >= 5)
        & (edge_rows < gray.shape[0] - 5)
        & (edge_cols >= 5)
        & (edge_cols < gray.shape[1] - 5)
    )
    if not np.any(valid):
        return 1.0
    # max|x-c| over each 11x11 neighborhood equals max(maxN-c, c-minN), so the
    # per-edge sharpness comes from C-speed morphology extrema instead of a
    # per-pixel Python loop; values are bit-identical to the naive loop.
    rows = edge_rows[valid]
    cols = edge_cols[valid]
    kernel = np.ones((11, 11), dtype=np.uint8)
    neighborhood_max = cv2.dilate(gray, kernel)
    neighborhood_min = cv2.erode(gray, kernel)
    center = gray[rows, cols].astype(np.int16)
    sharpness = np.maximum(
        neighborhood_max[rows, cols].astype(np.int16) - center,
        center - neighborhood_min[rows, cols].astype(np.int16),
    ).astype(np.float64)
    return float(np.mean(1.0 - np.exp(-((sharpness / 30.0) ** 2.5))))


def _detect_black_border(gray: Any, np: Any) -> bool:
    border_h = max(1, int(gray.shape[0] * BLACK_BORDER_RATIO))
    border_w = max(1, int(gray.shape[1] * BLACK_BORDER_RATIO))
    return any(
        float(region.mean()) < 10.0
        for region in (
            gray[:border_h, :],
            gray[-border_h:, :],
            gray[:, :border_w],
            gray[:, -border_w:],
        )
    )


def _frame_time_seconds(frame: Any, time_base: float) -> float | None:
    if frame.pts is None or time_base <= 0:
        return None
    return float(frame.pts) * time_base


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _multi_view_sync(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    timestamps = {
        report["stream"]: report["encoding"]["first_pts_seconds"]
        for report in reports
        if report.get("success") and report["encoding"]["first_pts_seconds"] is not None
    }
    values = list(timestamps.values())
    return {
        "max_first_pts_offset_seconds": max(values) - min(values) if len(values) > 1 else 0.0,
        "first_pts_seconds": timestamps,
    }
