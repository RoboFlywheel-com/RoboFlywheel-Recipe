"""Episode-local LeRobot data and media validation."""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

from recipe.common.core import Episode
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.common.observability.common.redaction import sanitize_text
from recipe.govern.stages.operators._dataset_semantics import semantic_camera_roles
from recipe.govern.stages.operators._video import acquire_video_path, video_uri

if TYPE_CHECKING:
    from recipe.govern.spec import PipelineOutputs

_INDEX_FIELDS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
_AUXILIARY_VIDEO_TOKEN = re.compile(r"(?<![a-z0-9])(?:depth|semantic|semantics)(?![a-z0-9])", re.I)
_CAMEL_CASE_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
QC_FORMAT_REPORT_KEY = "qc_format_report"


@component(
    name="episode_format_validation",
    kind=ComponentKind.OPERATOR,
    inject=("media_accessor_factory",),
)
class EpisodeFormatValidationOperator(Operator):
    """Report Episode data/media format issues without filtering or rewriting data."""

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, Any], outputs: PipelineOutputs
    ) -> None:
        if any(
            output.key == "episode_format_report_json"
            for output in (*outputs.attributes, *outputs.scores, *outputs.tags)
        ):
            raise ValueError(
                "remove episode_format_report_json from outputs; "
                "emit_format_report publishes qc-details.jsonl.zst"
            )

    @staticmethod
    def validate_configuration(
        *,
        is_ego: bool | None = None,
        emit_format_report: bool = False,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        if is_ego is not None and not isinstance(is_ego, bool):
            raise TypeError("is_ego must be a boolean or null")
        if not isinstance(emit_format_report, bool):
            raise TypeError("emit_format_report must be a boolean")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")

    def __init__(
        self,
        *,
        is_ego: bool | None = None,
        emit_format_report: bool = False,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
    ) -> None:
        EpisodeFormatValidationOperator.validate_configuration(
            is_ego=is_ego,
            emit_format_report=emit_format_report,
            media_accessor_factory=media_accessor_factory,
        )
        self._np: Any = import_module("numpy")
        super().__init__(
            name="episode_format_validation",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.is_ego = is_ego
        self.emit_format_report = emit_format_report
        self._media_accessor_factory = media_accessor_factory
        self._media_accessor: MediaAccessor | None = None

    def process_episode(self, episode: Episode) -> None:
        expected_frames = episode.metadata.get("frame_count", episode.ref.frame_count)
        issues: list[dict[str, str]] = []
        self._validate_fields(episode, expected_frames, issues)
        media_results = self._validate_media(episode, expected_frames, issues)
        video_fps = {
            stream: probe["fps"] for stream, probe in media_results.items() if probe is not None
        }
        result = {
            "passed": not any(issue["level"] == "error" for issue in issues),
            "expected_frame_count": expected_frames,
            "field_count": len(episode.fields),
            "video_frame_counts": {
                stream: probe.get("frame_count") if probe else None
                for stream, probe in media_results.items()
            },
            "video_resolutions": {
                stream: [probe["height"], probe["width"]]
                for stream, probe in media_results.items()
                if probe is not None
            },
            "video_fps": video_fps,
            "issues": issues,
        }
        if self.emit_format_report:
            result[QC_FORMAT_REPORT_KEY] = {
                **result,
                "schema_version": "episode-format-validation/v1",
                "video_fps": {
                    stream: fps if math.isfinite(fps) else None for stream, fps in video_fps.items()
                },
                "issues": [
                    {**issue, "message": sanitize_text(issue["message"], limit=1000)}
                    for issue in issues
                ],
            }
        store_operator_result(episode, self.name, result)
        errors = sum(issue["level"] == "error" for issue in issues)
        warnings = sum(issue["level"] == "warning" for issue in issues)
        episode.add_tag("format_evaluated", stage_name=self.name)
        if result["passed"]:
            episode.add_tag("format_passed", stage_name=self.name)
        if warnings:
            episode.add_tag("format_has_warning", stage_name=self.name)
        episode.record_attribute("format_issue_count", len(issues), stage_name=self.name)
        episode.record_attribute("format_error_count", errors, stage_name=self.name)
        episode.record_attribute("format_warning_count", warnings, stage_name=self.name)
        episode.record_passed(self.name, f"issues={len(issues)}")

    def _validate_fields(
        self,
        episode: Episode,
        expected_frames: Any,
        issues: list[dict[str, str]],
    ) -> None:
        source_fields = _source_fields(episode)
        missing = [name for name in _INDEX_FIELDS if name not in source_fields]
        if missing:
            _add_issue(issues, "error", "data", f"missing required index fields: {missing}")
        has_observation = any(
            name.startswith("observation.") for name in (*source_fields, *episode.media)
        )
        has_action = any(name.startswith("action") for name in source_fields)
        is_simulation = self._is_simulation(episode)
        if is_simulation and not (has_action or has_observation):
            _add_issue(issues, "error", "data", "simulation episode has no action or observation")
        if not is_simulation and not has_observation:
            _add_issue(issues, "error", "data", "missing observation.* field")
        if not is_simulation and self._is_ego(episode):
            if not has_action and not any(
                name.startswith("observation.state") for name in source_fields
            ):
                _add_issue(issues, "warning", "data", "ego episode has no action data")
        elif not is_simulation and not has_action:
            _add_issue(issues, "error", "data", "missing required action.* field")

        for name, values in episode.fields.items():
            if (
                isinstance(values, Sequence)
                and not isinstance(values, (str, bytes))
                and isinstance(expected_frames, int)
                and len(values) != expected_frames
            ):
                _add_issue(
                    issues,
                    "error",
                    "consistency",
                    f"field {name!r} length ({len(values)}) does not match {expected_frames}",
                )
            try:
                numeric = self._np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                continue
            if numeric.size and not bool(self._np.isfinite(numeric).all()):
                _add_issue(issues, "error", "data", f"field {name!r} contains NaN or Inf")

        frame_indices = source_fields.get("frame_index")
        if frame_indices is not None:
            values = list(frame_indices)
            if values != list(range(len(values))):
                _add_issue(
                    issues,
                    "error",
                    "data",
                    f"frame_index is not continuous from 0; first values: {values[:5]}",
                )

        timestamps = source_fields.get("timestamp")
        if timestamps is None:
            return
        values = self._np.asarray(timestamps, dtype=float).reshape(-1)
        if values.size < 2:
            return
        diffs = self._np.diff(values)
        non_monotonic = self._np.flatnonzero(diffs <= 0).tolist()
        if non_monotonic:
            _add_issue(
                issues,
                "error",
                "data",
                f"timestamp is not monotonically increasing; first positions: {non_monotonic[:5]}",
            )
        fps = episode.metadata.get("fps")
        if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0:
            expected_interval = 1.0 / float(fps)
            bad = self._np.flatnonzero(
                self._np.abs(diffs - expected_interval) > 0.1 * expected_interval
            )
            if bad.size:
                _add_issue(
                    issues,
                    "warning",
                    "data",
                    f"{bad.size} frame intervals ({bad.size / diffs.size:.1%}) differ from "
                    f"1/fps={expected_interval:.4f}s by more than 10%",
                )

    def _validate_media(
        self,
        episode: Episode,
        expected_frames: Any,
        issues: list[dict[str, str]],
    ) -> dict[str, dict[str, Any] | None]:
        if self._media_accessor is None and self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        results: dict[str, dict[str, Any] | None] = {}
        media_metadata = episode.metadata.get("media_metadata", {})
        dataset_prefix = episode.source_ref.dataset_uri.rstrip("/") + "/"
        for stream in sorted(episode.media):
            media_path = urlsplit(video_uri(episode, stream).removeprefix(dataset_prefix)).path
            identifiers = f"{stream}/{unquote(media_path)}"
            if (
                "depth" in semantic_camera_roles(episode, stream)
                or _AUXILIARY_VIDEO_TOKEN.search(identifiers)
                or _AUXILIARY_VIDEO_TOKEN.search(_CAMEL_CASE_BOUNDARY.sub(" ", identifiers))
            ):
                continue
            try:
                with acquire_video_path(
                    episode, stream, self._media_accessor, source_only=True
                ) as path:
                    probe = _probe_video(path)
            except Exception as error:  # noqa: BLE001 - external media failures are report facts
                probe = None
                detail = f": {error}"
            else:
                detail = ""
            results[stream] = probe
            if probe is None:
                _add_issue(
                    issues,
                    "error",
                    "video",
                    f"stream {stream!r} cannot be inspected{detail}",
                )
                continue
            if not probe["first_frame_decodable"]:
                _add_issue(
                    issues,
                    "warning",
                    "video",
                    f"stream {stream!r} first frame cannot be decoded",
                )
            frame_count = probe.get("frame_count")
            if (
                isinstance(expected_frames, int)
                and frame_count is not None
                and frame_count != expected_frames
            ):
                _add_issue(
                    issues,
                    "error",
                    "consistency",
                    f"stream {stream!r} frame count ({frame_count}) "
                    f"does not match {expected_frames}",
                )
            definition = (
                media_metadata.get(stream, {}) if isinstance(media_metadata, Mapping) else {}
            )
            expected_shape = _expected_shape(definition)
            if expected_shape and (probe["height"], probe["width"]) != expected_shape:
                _add_issue(
                    issues,
                    "warning",
                    "video",
                    f"stream {stream!r} resolution {(probe['height'], probe['width'])} "
                    f"does not match declared {expected_shape}",
                )
            declared_fps = _expected_fps(definition, episode.metadata.get("fps"))
            if (
                declared_fps is not None
                and probe["fps"] > 0
                and abs(probe["fps"] - declared_fps) > 0.5
            ):
                _add_issue(
                    issues,
                    "error",
                    "video",
                    f"stream {stream!r} fps ({probe['fps']:.2f}) "
                    f"does not match declared {declared_fps}",
                )
        known_counts = {
            probe["frame_count"]
            for probe in results.values()
            if probe is not None and probe.get("frame_count") is not None
        }
        if len(known_counts) > 1:
            _add_issue(issues, "error", "video", "video streams have different frame counts")
        return results

    def _is_ego(self, episode: Episode) -> bool:
        if self.is_ego is not None:
            return self.is_ego
        results = episode.metadata.get("dataset_operator_results", {})
        if isinstance(results, Mapping):
            report = results.get("dataset_format_validation", {})
            if isinstance(report, Mapping) and isinstance(report.get("is_ego"), bool):
                return bool(report["is_ego"])
        return False

    def _is_simulation(self, episode: Episode) -> bool:
        results = episode.metadata.get("dataset_operator_results", {})
        if isinstance(results, Mapping):
            report = results.get("dataset_format_validation", {})
            if isinstance(report, Mapping):
                return report.get("is_simulation") is True
        return False


def _source_fields(episode: Episode) -> dict[str, Any]:
    fields = dict(episode.fields)
    mapping = episode.metadata.get("source_to_episode_fields", {})
    if isinstance(mapping, Mapping):
        for source, target in mapping.items():
            if isinstance(source, str) and isinstance(target, str) and target in episode.fields:
                fields[source] = episode.fields[target]
    return fields


def _expected_shape(definition: Any) -> tuple[int, int] | None:
    if not isinstance(definition, Mapping):
        return None
    shape = definition.get("shape")
    if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes)) or len(shape) < 2:
        return None
    names = definition.get("names", [])
    lowered = [str(name).lower() for name in names] if isinstance(names, Sequence) else []
    if "height" in lowered and "width" in lowered:
        return int(shape[lowered.index("height")]), int(shape[lowered.index("width")])
    return int(shape[0]), int(shape[1])


def _expected_fps(definition: Any, global_fps: Any) -> float | None:
    if isinstance(definition, Mapping):
        video_info = definition.get("video_info", {})
        if isinstance(video_info, Mapping) and video_info.get("video.fps") is not None:
            return float(video_info["video.fps"])
    if isinstance(global_fps, (int, float)) and not isinstance(global_fps, bool):
        return float(global_fps)
    return None


def _probe_video(path: Path) -> dict[str, Any] | None:
    for probe in (_probe_video_pyav, _probe_video_ffprobe, _probe_video_opencv):
        try:
            if result := probe(path):
                return result
        except Exception:  # noqa: BLE001 - every backend has an explicit fallback
            continue
    return None


def _probe_video_pyav(path: Path) -> dict[str, Any] | None:
    av: Any = import_module("av")
    container = av.open(str(path))
    try:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            return None
        context = stream.codec_context
        try:
            first_frame_decodable = next(container.decode(video=0), None) is not None
        except Exception:  # noqa: BLE001 - metadata remains valid when a codec is missing
            first_frame_decodable = False
        rate = stream.average_rate or stream.base_rate
        return {
            "width": int(context.width),
            "height": int(context.height),
            "fps": float(rate) if rate is not None else 0.0,
            "frame_count": int(stream.frames) if stream.frames and stream.frames > 0 else None,
            "first_frame_decodable": first_frame_decodable,
        }
    finally:
        container.close()


def _probe_video_ffprobe(path: Path) -> dict[str, Any] | None:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    document = json.loads(completed.stdout)
    stream = next(
        (item for item in document.get("streams", []) if item.get("codec_type") == "video"),
        None,
    )
    if stream is None:
        return None
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "null", "-"],
        check=False,
        capture_output=True,
    )
    raw_frames = stream.get("nb_frames")
    return {
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": _parse_rate(stream.get("r_frame_rate")),
        "frame_count": int(raw_frames) if raw_frames and int(raw_frames) > 0 else None,
        "first_frame_decodable": decoded.returncode == 0,
    }


def _probe_video_opencv(path: Path) -> dict[str, Any] | None:
    cv2: Any = import_module("cv2")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        decoded, frame = capture.read()
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "frame_count": count if count > 0 else None,
            "first_frame_decodable": bool(decoded and frame is not None),
        }
    finally:
        capture.release()


def _parse_rate(value: Any) -> float:
    if not value:
        return 0.0
    return float(Fraction(str(value)))


def _add_issue(issues: list[dict[str, str]], level: str, category: str, message: str) -> None:
    issues.append({"level": level, "category": category, "message": message})
