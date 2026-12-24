"""SAM3 hand boxes/masks with source-pose comparison on sampled original frames."""

from __future__ import annotations

import itertools
import json
import math
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import EpisodeDataError
from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    store_operator_artifact,
    store_operator_result,
)
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.core.stage_runtime import StageRuntimeSpec
from recipe.common.media import MediaAccessor
from recipe.common.media._artifacts import publish_operator_files
from recipe.common.model_assets.hand_runtime import draw_hand_keypoints
from recipe.common.model_assets.sam3_hand import (
    SAM3_DEPENDENCIES,
    Sam3HandDetector,
    sam3_model_asset,
)
from recipe.common.storage import ArtifactStore
from recipe.govern.stages.operators._dataset_semantics import resolve_source_name
from recipe.govern.stages.operators._video import load_media_dependencies, open_video_capture
from recipe.govern.stages.operators.mano_visualization import project_points, world_joints_to_camera

HAND_EDGES = tuple(
    edge
    for first in (1, 5, 9, 13, 17)
    for edge in itertools.pairwise((0, first, first + 1, first + 2, first + 3))
)
_COLORS = {"left": (20, 255, 20), "right": (255, 20, 255), "unknown": (0, 255, 255)}
SAM3_RUNTIME = StageRuntimeSpec(
    contract_version=1,
    models=(sam3_model_asset(),),
    dependencies=(*SAM3_DEPENDENCIES, "pycocotools==2.0.11"),
    code_dependencies=(Sam3HandDetector, draw_hand_keypoints, world_joints_to_camera),
)


def sample_frame_indices(frame_count: int, fps: float, sample_fps: float | None) -> Iterator[int]:
    """Choose the first source frame at/after each sample time; never duplicate frames."""
    if type(frame_count) is not int or frame_count <= 0:
        raise ValueError("frame_count must be a positive integer")
    _positive_number("fps", fps)
    if sample_fps is not None:
        _positive_number("sample_fps", sample_fps)
    if sample_fps is None or sample_fps >= fps:
        yield from range(frame_count)
        return
    ordinal, index = 0, 0
    while index < frame_count:
        yield index
        ordinal += 1
        next_time = ordinal / sample_fps
        if next_time > (frame_count - 1) / fps + 1e-9:
            break
        index = max(index + 1, math.ceil(next_time * fps - 1e-9))


def _positive_number(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")


def bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    intersection = max(0.0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0.0, min(left[3], right[3]) - max(left[1], right[1])
    )
    union = (
        (left[2] - left[0]) * (left[3] - left[1])
        + (right[2] - right[0]) * (right[3] - right[1])
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def select_hands(
    raw: Sequence[Mapping[str, Any]], threshold: float, width: int, height: int
) -> list[dict[str, Any]]:
    """Keep one distinct pair with maximum score sum; unresolved duplicates are unknown."""
    _, np = load_media_dependencies()
    groups: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
    for candidate in raw:
        side, score = candidate["side"], candidate["confidence"]
        box = np.asarray(candidate["xyxy"], dtype=float)
        if (
            side not in groups
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
            or box.shape != (4,)
            or not np.isfinite(box).all()
        ):
            raise EpisodeDataError("SAM3 returned invalid side, confidence or bbox")
        box = np.clip(box, [0, 0, 0, 0], [width, height, width, height])
        if not (box[2:] > box[:2]).all():
            raise EpisodeDataError("SAM3 returned a non-positive clipped bbox")
        if score > threshold:
            groups[side].append({**candidate, "xyxy": box.tolist()})
    if groups["left"] and groups["right"]:
        pairs = [
            (left, right)
            for left in groups["left"]
            for right in groups["right"]
            if bbox_iou(left["xyxy"], right["xyxy"]) < 0.9
        ]
        if pairs:
            best = max(pairs, key=lambda pair: pair[0]["confidence"] + pair[1]["confidence"])
            return [best[0], best[1]]
        winner = max(groups["left"] + groups["right"], key=lambda item: item["confidence"])
        return [{**winner, "side": "unknown"}]
    return [
        max(candidates, key=lambda item: item["confidence"])
        for candidates in groups.values()
        if candidates
    ]


@component(
    name="hand_bbox",
    kind=ComponentKind.OPERATOR,
    inject=("media_accessor_factory", "artifact_store_factory"),
    runtime=SAM3_RUNTIME,
)
class HandBBoxOperator(Operator):
    """Publish sampled MP4/JSONL through the existing immutable artifact boundary."""

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources(cpus=1, gpu_memory_gb=float(parameters.get("gpu_memory_gb", 8.0)))

    @staticmethod
    def validate_configuration(
        *,
        confidence_threshold: float = 0.5,
        sample_fps: float | None = None,
        streams: Sequence[str] | None = None,
        source_reference: Mapping[str, Any] | None = None,
        gpu_memory_gb: float = 8.0,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    ) -> None:
        _positive_number("confidence_threshold", confidence_threshold)
        if confidence_threshold > 1:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if sample_fps is not None:
            _positive_number("sample_fps", sample_fps)
        _positive_number("gpu_memory_gb", gpu_memory_gb)
        if streams is not None and (
            not isinstance(streams, (list, tuple))
            or not streams
            or any(not isinstance(key, str) or not key.strip() for key in streams)
            or len(set(streams)) != len(streams)
        ):
            raise ValueError("streams must be a nonempty list of unique media keys or null")
        if source_reference is not None:
            if not isinstance(source_reference, Mapping):
                raise ValueError("source_reference must be a mapping or null")
            for stream, spec in source_reference.items():
                if (
                    not isinstance(stream, str)
                    or not stream.strip()
                    or not isinstance(spec, Mapping)
                    or set(spec) != {"left_key", "right_key", "camera_pose_key", "intrinsics"}
                ):
                    raise ValueError(
                        "source_reference entries require left_key, right_key, "
                        "camera_pose_key and intrinsics"
                    )
                if any(
                    not isinstance(spec[key], str) or not spec[key].strip()
                    for key in ("left_key", "right_key", "camera_pose_key")
                ):
                    raise ValueError("source_reference field keys must be nonempty strings")
                values = spec["intrinsics"]
                if (
                    not isinstance(values, (list, tuple))
                    or len(values) != 4
                    or any(
                        isinstance(v, bool)
                        or not isinstance(v, (int, float))
                        or not math.isfinite(v)
                        for v in values
                    )
                    or min(values[:2]) <= 0
                    or min(values[2:]) < 0
                ):
                    raise ValueError(
                        "intrinsics must be finite [fx, fy, cx, cy] with positive focal lengths"
                    )
        for factory in (media_accessor_factory, artifact_store_factory):
            if factory is not None and not callable(factory):
                raise TypeError("resource factories must be callable or null")

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.5,
        sample_fps: float | None = None,
        streams: Sequence[str] | None = None,
        source_reference: Mapping[str, Any] | None = None,
        gpu_memory_gb: float = 8.0,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    ) -> None:
        self.validate_configuration(
            confidence_threshold=confidence_threshold,
            sample_fps=sample_fps,
            streams=streams,
            source_reference=source_reference,
            gpu_memory_gb=gpu_memory_gb,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
        )
        super().__init__(
            name="hand_bbox",
            properties=OperatorProperties(False, True, True, True),
            resources=self.configuration_resources({"gpu_memory_gb": gpu_memory_gb}),
            fusion_barrier=True,
        )
        self.confidence_threshold = float(confidence_threshold)
        self.sample_fps = None if sample_fps is None else float(sample_fps)
        self.streams = None if streams is None else tuple(streams)
        self.source_reference = deepcopy(dict(source_reference or {}))
        self._media_factory, self._store_factory = media_accessor_factory, artifact_store_factory
        self._media_accessor: MediaAccessor | None = None
        self._store: ArtifactStore | None = None
        self._detector: Any = None
        self._model_load_seconds = 0.0

    def setup_on_node(self) -> None:
        self._media_accessor = self._media_factory() if self._media_factory else None
        self._store = self._store_factory() if self._store_factory else None

    def setup(self) -> None:
        started = time.perf_counter()
        self._detector = Sam3HandDetector(
            self.runtime.model_path("sam3", "sam3.pt"), self.confidence_threshold
        )
        self._model_load_seconds = time.perf_counter() - started

    def process_episode(self, episode: Episode) -> None:
        if self._detector is None:
            raise RuntimeError("hand_bbox setup() must run before processing")
        streams = self.streams or tuple(sorted(episode.media))
        if not streams or any(stream not in episode.media for stream in streams):
            raise EpisodeDataError("hand_bbox requires every selected video stream")
        try:
            episode_index = int(episode.source_ref.episode_key)
        except ValueError as error:
            raise EpisodeDataError("hand_bbox requires an integer source episode key") from error
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="recipe-hand-bbox-") as temporary:
            folder = Path(temporary)
            reports, output_files = [], {}
            for ordinal, stream in enumerate(streams):
                prefix = f"view-{ordinal:03d}"
                output = folder / prefix
                output.mkdir()
                report = self._process_stream(episode, stream, episode_index, output)
                reports.append(report)
                output_files[prefix + "/video.mp4"] = output / "video.mp4"
                output_files[prefix + "/parameters.jsonl"] = output / "parameters.jsonl"
            files = publish_operator_files(output_files, self._store)
        count = sum(report["sampled_frame_count"] for report in reports)
        hand_count = sum(report["hand_frame_count"] for report in reports)
        result = {
            "sampled_frame_count": count,
            "hand_frame_count": hand_count,
            "hand_presence_ratio": hand_count / count,
            "confidence_threshold": self.confidence_threshold,
            "sample_fps": self.sample_fps,
            "streams": reports,
            "model_load_seconds": self._model_load_seconds,
            "process_seconds": time.perf_counter() - started,
        }
        store_operator_result(episode, self.name, result)
        store_operator_artifact(
            episode,
            self.name,
            {
                "files": files,
                "streams": [
                    {
                        "stream": stream,
                        "source_ref": episode.media[stream].source_ref.to_dict(),
                        "prefix": f"view-{ordinal:03d}",
                    }
                    for ordinal, stream in enumerate(streams)
                ],
            },
            artifact_store=self._store,
        )
        episode.record_passed(self.name, f"sampled_frames={count}")

    def _source_arrays(self, episode: Episode, stream: str, count: int) -> Any:
        _, np = load_media_dependencies()
        spec = self.source_reference.get(stream)
        if spec is None:
            return None
        try:
            left, right, pose = [
                np.asarray(episode.fields[resolve_source_name(episode, spec[key])], dtype=float)
                for key in ("left_key", "right_key", "camera_pose_key")
            ]
        except KeyError as error:
            raise EpisodeDataError(f"hand_bbox missing source field {error.args[0]!r}") from error
        except (ValueError, TypeError) as error:
            raise EpisodeDataError("source hand/camera fields must be numeric arrays") from error
        for joints in (left, right):
            if joints.shape not in ((count, 63), (count, 21, 3)) or not np.isfinite(joints).all():
                raise EpisodeDataError(
                    "source hand joints must be finite [T,63] or [T,21,3] aligned with video"
                )
        if pose.shape != (count, 7) or not np.isfinite(pose).all():
            raise EpisodeDataError("source camera pose must be finite [T,7] aligned with video")
        if not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1, atol=0.002):
            raise EpisodeDataError("source camera quaternion must have unit norm (xyz,qw,qx,qy,qz)")
        return (
            np.stack((left.reshape(count, 21, 3), right.reshape(count, 21, 3))),
            pose[:, [0, 1, 2, 4, 5, 6, 3]],
            tuple(spec["intrinsics"]),
        )

    def _process_stream(
        self, episode: Episode, stream: str, episode_index: int, output: Path
    ) -> dict[str, Any]:
        cv2, np = load_media_dependencies()
        coco = import_module("pycocotools.mask")
        phases = {
            key: 0.0
            for key in (
                "decode_seconds",
                "inference_seconds",
                "parameter_mask_seconds",
                "render_encode_seconds",
            )
        }
        sampled_count = hand_count = 0
        with open_video_capture(episode, stream, self._media_accessor, source_only=True) as capture:
            count, fps = (
                int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                float(capture.get(cv2.CAP_PROP_FPS)),
            )
            if count <= 0 or not math.isfinite(fps) or fps <= 0:
                raise EpisodeDataError("hand_bbox requires positive video frame count and FPS")
            arrays = self._source_arrays(episode, stream, count)
            timestamp_key = resolve_source_name(episode, "timestamp")
            try:
                timestamps = (
                    np.asarray(episode.fields[timestamp_key], dtype=float).reshape(-1)
                    if timestamp_key in episode.fields
                    else np.arange(count) / fps
                )
            except (ValueError, TypeError) as error:
                raise EpisodeDataError("source timestamps must be numeric") from error
            if (
                timestamps.shape != (count,)
                or not np.isfinite(timestamps).all()
                or (np.diff(timestamps) <= 0).any()
            ):
                raise EpisodeDataError(
                    "source timestamps must be finite, increasing and aligned with video"
                )
            output_fps = min(self.sample_fps, fps) if self.sample_fps is not None else fps
            av = import_module("av")
            encoder = av.open(str(output / "video.mp4"), "w", options={"movflags": "+faststart"})
            video_stream = None
            completed = False
            next_frame = 0
            try:
                with (output / "parameters.jsonl").open("w", encoding="utf-8") as parameters:
                    for index in sample_frame_indices(count, fps, self.sample_fps):
                        before = time.perf_counter()
                        if hasattr(capture, "grab"):
                            while next_frame < index:
                                if not capture.grab():
                                    raise EpisodeDataError(
                                        f"cannot skip {stream} source frame {next_frame}"
                                    )
                                next_frame += 1
                        elif not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                            raise EpisodeDataError(f"cannot seek {stream} source frame {index}")
                        ok, image = capture.read()
                        if not ok or image is None:
                            raise EpisodeDataError(f"cannot decode {stream} source frame {index}")
                        next_frame = index + 1
                        height, width = image.shape[:2]
                        phases["decode_seconds"] += time.perf_counter() - before
                        before = time.perf_counter()
                        try:
                            candidates = self._detector.detect(image)
                        except ValueError as error:
                            raise EpisodeDataError(str(error)) from error
                        selected = select_hands(
                            candidates, self.confidence_threshold, width, height
                        )
                        phases["inference_seconds"] += time.perf_counter() - before
                        before = time.perf_counter()
                        row: dict[str, Any] = {
                            "dataset_path": episode.source_ref.dataset_uri,
                            "episode_index": episode_index,
                            "output_frame_index": sampled_count,
                            "frame_index": index,
                            "timestamp": float(timestamps[index]),
                        }
                        refs = _add_source(row, arrays, index, width, height)
                        masks = {}
                        for side in _COLORS:
                            candidate = next(
                                (item for item in selected if item["side"] == side), None
                            )
                            row[side + "_bbox"] = (
                                (
                                    np.asarray(candidate["xyxy"]) / [width, height, width, height]
                                ).tolist()
                                if candidate
                                else None
                            )
                            row[side + "_confidence"] = (
                                candidate["confidence"] if candidate else None
                            )
                            row[side + "_mask"] = None
                            if candidate:
                                mask = candidate["mask"]
                                if hasattr(mask, "detach"):
                                    mask = mask.detach().cpu().numpy()
                                mask = np.asarray(mask)
                                if mask.shape != (height, width) or not np.isin(mask, [0, 1]).all():
                                    raise EpisodeDataError(
                                        "selected mask must be binary at original resolution"
                                    )
                                masks[side] = mask.astype(bool)
                                encoded = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
                                row[side + "_mask"] = {
                                    "size": list(encoded["size"]),
                                    "counts": encoded["counts"].decode("ascii"),
                                }
                        for side in ("left", "right"):
                            box = row[side + "_bbox"]
                            row[side + "_source_iou"] = (
                                (
                                    bbox_iou(
                                        np.asarray(box) * [width, height, width, height], refs[side]
                                    )
                                    if box is not None
                                    else 0.0
                                )
                                if refs[side] is not None
                                else None
                            )
                        overlaps = [row[side + "_source_iou"] for side in ("left", "right")]
                        row["mean_source_iou"] = (
                            sum(overlaps) / 2
                            if all(value is not None for value in overlaps)
                            else None
                        )
                        parameters.write(
                            json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                        )
                        phases["parameter_mask_seconds"] += time.perf_counter() - before
                        before = time.perf_counter()
                        _draw_overlay(image, row, refs, masks)
                        new_width = min(960, width) // 2 * 2
                        new_height = max(2, round(height * new_width / width / 2) * 2)
                        if new_width < 2:
                            raise EpisodeDataError("video is too narrow for H.264 encoding")
                        if video_stream is None:
                            video_stream = encoder.add_stream(
                                "libx264", rate=Fraction(str(output_fps)).limit_denominator(100000)
                            )
                            video_stream.width, video_stream.height = new_width, new_height
                            video_stream.pix_fmt = "yuv420p"
                            video_stream.options = {"preset": "veryfast", "crf": "24"}
                            video_stream.codec_context.thread_count = 2
                        frame = av.VideoFrame.from_ndarray(
                            cv2.resize(image, (new_width, new_height)), format="bgr24"
                        )
                        for packet in video_stream.encode(frame):
                            encoder.mux(packet)
                        sampled_count += 1
                        hand_count += bool(selected)
                        phases["render_encode_seconds"] += time.perf_counter() - before
                completed = True
            finally:
                before = time.perf_counter()
                try:
                    if completed and video_stream is not None:
                        for packet in video_stream.encode():
                            encoder.mux(packet)
                finally:
                    encoder.close()
                phases["render_encode_seconds"] += time.perf_counter() - before
        return {
            "stream": stream,
            "source_frame_count": count,
            "source_fps": fps,
            "output_fps": output_fps,
            "sampled_frame_count": sampled_count,
            "hand_frame_count": hand_count,
            "hand_presence_ratio": hand_count / sampled_count,
            **phases,
        }


def _add_source(
    row: dict[str, Any], arrays: Any, index: int, width: int, height: int
) -> dict[str, Any]:
    _, np = load_media_dependencies()
    boxes = {"left": None, "right": None}
    row["source_hand_edges"] = HAND_EDGES
    for side in boxes:
        row["source_" + side + "_keypoints"] = None
    if arrays is None:
        return boxes
    joints, pose, intrinsics = arrays
    pixels, valid = project_points(
        world_joints_to_camera(joints[:, index : index + 1], pose[index : index + 1]), intrinsics
    )
    for hand, side in enumerate(boxes):
        uv, forward = pixels[hand, 0], valid[hand, 0]
        inside = forward & (uv >= [0, 0]).all(axis=1) & (uv < [width, height]).all(axis=1)
        row["source_" + side + "_keypoints"] = [
            (point / [width, height]).tolist() if inside[joint] else None
            for joint, point in enumerate(uv)
        ]
        if forward.all():
            box = np.clip(
                np.concatenate((uv.min(axis=0), uv.max(axis=0))),
                [0, 0, 0, 0],
                [width, height, width, height],
            )
            if (box[2:] > box[:2]).all():
                boxes[side] = box.tolist()
    return boxes


def _draw_overlay(
    image: Any, row: Mapping[str, Any], refs: Mapping[str, Any], masks: Mapping[str, Any]
) -> None:
    cv2, np = load_media_dependencies()
    height, width = image.shape[:2]
    for side, mask in masks.items():
        image[mask] = np.rint(0.7 * image[mask] + 0.3 * np.asarray(_COLORS[side])).astype(np.uint8)
    for side in ("left", "right"):
        color = (255, 130, 30) if side == "left" else (30, 130, 255)
        if refs[side] is not None:
            box = np.rint(refs[side]).astype(int)
            cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 3)
            cv2.putText(
                image, "SOURCE " + side, tuple(box[:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
        points = row["source_" + side + "_keypoints"]
        if points is not None:
            valid = np.asarray([point is not None for point in points])
            pixels = np.asarray([point if point is not None else [0, 0] for point in points]) * [
                width,
                height,
            ]
            draw_hand_keypoints(image, pixels, valid, is_right=side == "right")
    for side, color in _COLORS.items():
        if row[side + "_bbox"] is None:
            continue
        box = np.rint(np.asarray(row[side + "_bbox"]) * [width, height, width, height]).astype(int)
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 3)
        overlap = row.get(side + "_source_iou")
        label = f"SAM3 {side} conf={row[side + '_confidence']:.2f} IoU=" + (
            f"{overlap:.2f}" if overlap is not None else "N/A"
        )
        text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        cv2.putText(
            image,
            label,
            (max(0, min(int(box[0]), width - text_width - 2)), max(22, int(box[1]) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
    cv2.putText(
        image,
        f"source frame={row['frame_index']} t={row['timestamp']:.3f}s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
    values = [
        f"{row[side + '_source_iou']:.2f}" if row[side + "_source_iou"] is not None else "N/A"
        for side in ("left", "right")
    ]
    mean = row["mean_source_iou"]
    cv2.putText(
        image,
        f"bbox IoU L={values[0]} R={values[1]} mean="
        + (f"{mean:.2f}" if mean is not None else "N/A"),
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
    )
