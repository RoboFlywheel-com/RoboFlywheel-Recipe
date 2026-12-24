"""Undistort one Episode video stream using explicit or Dataset-calibrated intrinsics."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import DataInvariantError
from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    store_operator_artifact,
    store_operator_result,
)
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media import MediaAccessor
from recipe.common.media._artifacts import materialize_input_file, publish_operator_files
from recipe.common.storage import ArtifactStore, StoreSet
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._video import acquire_video_path


@component(
    name="video_undistortion",
    kind=ComponentKind.OPERATOR,
    inject=("media_accessor_factory", "artifact_store_factory", "source_stores_factory"),
)
class VideoUndistortionOperator(Operator):
    """Produce an H.264 video and projection parameters for one source stream."""

    @staticmethod
    def validate_configuration(
        *,
        intrinsics_path: str | None = None,
        stream: str | None = None,
        output_size: int | tuple[int, int] | list[int] | None = None,
        output_fps: float | None = None,
        fov_degrees: float = 90.0,
        camera_model: str = "seucm",
        rotate_180: bool = False,
        crf: int = 15,
        output_projection: str = "stereographic",
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> int | tuple[int, int] | None:
        if intrinsics_path is not None and (
            not isinstance(intrinsics_path, str) or not intrinsics_path.strip()
        ):
            raise ValueError("intrinsics_path must be a non-empty path or URI or null")
        if stream is not None and (not isinstance(stream, str) or not stream.strip()):
            raise ValueError("stream must be a non-empty string or null")
        if isinstance(output_size, (tuple, list)):
            if len(output_size) != 2 or any(
                type(value) is not int or value <= 0 for value in output_size
            ):
                raise ValueError("output_size must be positive int, (width, height), or null")
            output_size = (output_size[0], output_size[1])
        elif output_size is not None and (type(output_size) is not int or output_size <= 0):
            raise ValueError("output_size must be positive int, (width, height), or null")
        if output_fps is not None and (
            isinstance(output_fps, bool)
            or not isinstance(output_fps, (int, float))
            or not math.isfinite(output_fps)
            or output_fps <= 0
        ):
            raise ValueError("output_fps must be positive or null")
        if (
            isinstance(fov_degrees, bool)
            or not isinstance(fov_degrees, (int, float))
            or not math.isfinite(fov_degrees)
            or not 0 < fov_degrees < 180
        ):
            raise ValueError("fov_degrees must be in (0, 180)")
        if camera_model not in {"seucm", "equidistant", "opencv_fisheye"}:
            raise ValueError(f"Unsupported camera model: {camera_model}")
        if output_projection not in {"rectilinear", "stereographic"}:
            raise ValueError(f"Unsupported output projection: {output_projection}")
        if not isinstance(rotate_180, bool):
            raise ValueError("rotate_180 must be a boolean")
        if type(crf) is not int or not 0 <= crf <= 51:
            raise ValueError("crf must be an integer in [0, 51]")
        for factory, label in (
            (media_accessor_factory, "media_accessor_factory"),
            (artifact_store_factory, "artifact_store_factory"),
            (source_stores_factory, "source_stores_factory"),
        ):
            if factory is not None and not callable(factory):
                raise TypeError(f"{label} must be callable or null")
        return output_size

    def __init__(
        self,
        *,
        intrinsics_path: str | None = None,
        stream: str | None = None,
        output_size: int | tuple[int, int] | list[int] | None = None,
        output_fps: float | None = None,
        fov_degrees: float = 90.0,
        camera_model: str = "seucm",
        rotate_180: bool = False,
        crf: int = 15,
        output_projection: str = "stereographic",
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        output_size = VideoUndistortionOperator.validate_configuration(
            intrinsics_path=intrinsics_path,
            stream=stream,
            output_size=output_size,
            output_fps=output_fps,
            fov_degrees=fov_degrees,
            camera_model=camera_model,
            rotate_180=rotate_180,
            crf=crf,
            output_projection=output_projection,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
            source_stores_factory=source_stores_factory,
        )
        super().__init__(
            name="video_undistortion",
            properties=OperatorProperties(True, True, True, True),
            fusion_barrier=True,
        )
        self.intrinsics_path = intrinsics_path
        self.stream = stream
        self.output_size = output_size
        self.output_fps = float(output_fps) if output_fps is not None else None
        self.fov_degrees = float(fov_degrees)
        self.camera_model = camera_model
        self.rotate_180 = rotate_180
        self.crf = int(crf)
        self.output_projection = output_projection
        self._media_accessor_factory = media_accessor_factory
        self._artifact_store_factory = artifact_store_factory
        self._source_stores_factory = source_stores_factory
        self._media_accessor: MediaAccessor | None = None
        self._artifact_store: ArtifactStore | None = None
        self._source_stores: StoreSet | None = None

    def setup_on_node(self) -> None:
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()
        if self._source_stores_factory is not None:
            self._source_stores = self._source_stores_factory()

    @staticmethod
    def intrinsic_matrix(payload: Mapping[str, Any]) -> Any:
        np = import_module("numpy")
        cx = payload.get("cx")
        cy = payload.get("cy")
        cx = payload.get("u0") if cx is None else cx
        cy = payload.get("v0") if cy is None else cy
        if cx is None or cy is None or payload.get("fx") is None or payload.get("fy") is None:
            raise ValueError("intrinsic.json must contain fx/fy and cx/cy or u0/v0")
        matrix = np.asarray(
            [
                [float(payload["fx"]), 0.0, float(cx)],
                [0.0, float(payload["fy"]), float(cy)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("source intrinsics must have finite, positive focal lengths")
        return matrix

    @staticmethod
    def pinhole_intrinsics(output_size: int | tuple[int, int], fov_degrees: float) -> Any:
        np = import_module("numpy")
        width, height = VideoUndistortionOperator._frame_size(output_size)
        focal = (width / 2.0) / math.tan(math.radians(fov_degrees) / 2.0)
        return np.asarray(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @staticmethod
    def _frame_size(output_size: int | tuple[int, int]) -> tuple[int, int]:
        return output_size if isinstance(output_size, tuple) else (output_size, output_size)

    def _output_dimensions(self, source_width: int, source_height: int) -> tuple[int, int]:
        if self.output_size is None:
            width, height = source_width, source_height
        elif isinstance(self.output_size, tuple):
            width, height = self.output_size
        else:
            scale = self.output_size / min(source_width, source_height)
            width, height = round(source_width * scale), round(source_height * scale)
        return max(2, round(width / 2) * 2), max(2, round(height / 2) * 2)

    @classmethod
    def build_seucm_map(
        cls,
        old_intrinsics: Any,
        alpha: float,
        beta: float,
        output_size: int | tuple[int, int],
        fov_degrees: float,
        output_projection: str = "rectilinear",
    ) -> tuple[Any, Any, Any]:
        np = import_module("numpy")
        width, height = cls._frame_size(output_size)
        center_x, center_y = width / 2.0, height / 2.0
        u_out, v_out = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        if output_projection == "stereographic":
            focal = center_x / (2 * math.tan(math.radians(fov_degrees) / 4))
            rho = np.hypot(u_out - center_x, v_out - center_y)
            theta = 2 * np.arctan(rho / (2 * focal))
            phi = np.arctan2(v_out - center_y, u_out - center_x)
            x_ray = np.sin(theta) * np.cos(phi)
            y_ray = np.sin(theta) * np.sin(phi)
            z_ray = np.cos(theta)
        else:
            focal = center_x / math.tan(math.radians(fov_degrees) / 2)
            x_ray = (u_out - center_x) / focal
            y_ray = (v_out - center_y) / focal
            z_ray = np.ones_like(x_ray)
            norm = np.sqrt(x_ray**2 + y_ray**2 + z_ray**2)
            x_ray, y_ray, z_ray = x_ray / norm, y_ray / norm, z_ray / norm
        new_intrinsics = np.asarray(
            [[focal, 0.0, center_x], [0.0, focal, center_y], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        distance = np.sqrt(beta * (x_ray**2 + y_ray**2) + z_ray**2)
        z_sphere = alpha * distance + (1.0 - alpha) * z_ray
        if np.any(z_sphere <= 0):
            raise ValueError("SEUCM projection crosses the camera singularity")
        map_x = (old_intrinsics[0, 0] * x_ray / z_sphere + old_intrinsics[0, 2]).astype(np.float32)
        map_y = (old_intrinsics[1, 1] * y_ray / z_sphere + old_intrinsics[1, 2]).astype(np.float32)
        return map_x, map_y, new_intrinsics

    @classmethod
    def build_equidistant_map(
        cls,
        old_intrinsics: Any,
        output_size: int | tuple[int, int],
        fov_degrees: float,
    ) -> tuple[Any, Any, Any]:
        cv2 = import_module("cv2")
        np = import_module("numpy")
        new_intrinsics = cls.pinhole_intrinsics(output_size, fov_degrees)
        map_one, map_two = cv2.fisheye.initUndistortRectifyMap(
            old_intrinsics,
            np.zeros((4, 1), dtype=np.float64),
            np.eye(3),
            new_intrinsics,
            cls._frame_size(output_size),
            cv2.CV_16SC2,
        )
        return map_one, map_two, new_intrinsics

    @classmethod
    def build_opencv_fisheye_map(
        cls,
        old_intrinsics: Any,
        distortion: Any,
        output_size: int | tuple[int, int],
        *,
        source_size: tuple[int, int],
    ) -> tuple[Any, Any, Any]:
        cv2 = import_module("cv2")
        np = import_module("numpy")
        width, height = cls._frame_size(output_size)
        source_width, source_height = source_size
        if isinstance(output_size, tuple):
            scale_x, scale_y = width / source_width, height / source_height
        else:
            scale_x = scale_y = width / min(source_width, source_height)
        new_intrinsics = old_intrinsics.copy()
        new_intrinsics[0, (0, 2)] *= scale_x
        new_intrinsics[1, (1, 2)] *= scale_y
        map_one, map_two = cv2.fisheye.initUndistortRectifyMap(
            old_intrinsics,
            np.asarray(distortion, dtype=np.float64).reshape(4, 1),
            np.eye(3),
            new_intrinsics,
            (width, height),
            cv2.CV_16SC2,
        )
        return map_one, map_two, new_intrinsics

    @classmethod
    def _opencv_fisheye_params(cls, payload: Mapping[str, Any]) -> tuple[Any, Any]:
        np = import_module("numpy")
        try:
            matrix = (
                np.asarray(payload["K"], dtype=np.float64)
                if "K" in payload
                else cls.intrinsic_matrix(payload)
            )
            distortion = (
                np.asarray(payload["D"], dtype=np.float64).reshape(-1)
                if "D" in payload
                else np.asarray(
                    [payload[key] for key in ("k1", "k2", "k3", "k4")], dtype=np.float64
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "opencv_fisheye requires finite 3x3 K and four D coefficients"
            ) from error
        if (
            matrix.shape != (3, 3)
            or distortion.shape != (4,)
            or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all()
            or matrix[0, 0] <= 0
            or matrix[1, 1] <= 0
        ):
            raise ValueError("opencv_fisheye requires finite 3x3 K and four D coefficients")
        return matrix, distortion

    def process_episode(self, episode: Episode) -> None:
        stream = self.stream
        if stream is None:
            candidates = semantic_streams(episode, "fisheye")
            stream = candidates[0] if candidates else next(iter(sorted(episode.media)), None)
        if stream is None or stream not in episode.media:
            raise DataInvariantError("video_undistortion requires one input video stream")
        with (
            tempfile.TemporaryDirectory(prefix="recipe-fisheye-") as directory,
            ExitStack() as stack,
        ):
            root = Path(directory)
            video = stack.enter_context(
                acquire_video_path(episode, stream, self._media_accessor, source_only=True)
            )
            calibration_metrics = None
            if self.intrinsics_path is None:
                results = episode.metadata.get("dataset_operator_results", {})
                if not isinstance(results, Mapping):
                    raise DataInvariantError("dataset_operator_results must be a mapping")
                calibration_reports = [
                    value
                    for name, value in results.items()
                    if isinstance(name, str)
                    and name.rsplit(".", 1)[-1] == "fisheye_calibration"
                    and isinstance(value, Mapping)
                    and value.get("stream") == stream
                ]
                if len(calibration_reports) > 1:
                    raise DataInvariantError(
                        f"multiple fisheye calibrations match video stream {stream!r}"
                    )
                calibration = calibration_reports[0] if calibration_reports else None
                if (
                    not isinstance(calibration, Mapping)
                    or calibration.get("success") is not True
                    or self.camera_model != "seucm"
                    or not isinstance(calibration.get("intrinsics"), Mapping)
                    or not isinstance(calibration.get("calibration_metrics"), Mapping)
                    or calibration["calibration_metrics"].get("quality_gate_reasons") != []
                ):
                    raise DataInvariantError(
                        "video_undistortion requires a successful calibration for its video stream"
                    )
                payload = dict(calibration["intrinsics"])
                intrinsic_source = "fisheye_calibration"
                calibration_metrics = dict(calibration["calibration_metrics"])
            else:
                intrinsics = stack.enter_context(
                    materialize_input_file(self.intrinsics_path, self._source_stores)
                )
                payload = json.loads(intrinsics.read_text(encoding="utf-8"))
                intrinsic_source = "intrinsics_path"
            if not isinstance(payload, dict):
                raise ValueError("intrinsic.json must contain an object")
            report = self._undistort(video, payload, root)
            report["source_path"] = episode.media[stream].source_ref.location.uri
            report["intrinsic_source"] = intrinsic_source
            report["source_intrinsics"] = payload
            if calibration_metrics is not None:
                report["calibration_metrics"] = calibration_metrics
            report["success"] = True
            report_path = root / "report.json"
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            files = publish_operator_files(
                {
                    "video.mp4": root / "video.mp4",
                    "intrinsics.txt": root / "intrinsics.txt",
                    "report.json": report_path,
                },
                self._artifact_store,
            )
        store_operator_result(episode, self.name, report)
        store_operator_artifact(
            episode,
            self.name,
            {
                "stream": stream,
                "source_ref": episode.media[stream].source_ref.to_dict(),
                "output_projection": report["output_projection"],
                "video_file": "video.mp4",
                "intrinsics_file": "intrinsics.txt",
                "files": files,
            },
            artifact_store=self._artifact_store,
        )
        episode.record_passed(self.name, f"frames={report['output_frames']}")

    def _undistort(
        self, source_video: Path, payload: dict[str, Any], work_dir: Path
    ) -> dict[str, Any]:
        cv2 = import_module("cv2")
        np = import_module("numpy")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required for H.264 output encoding")
        probe = cv2.VideoCapture(str(source_video))
        if not probe.isOpened():
            raise RuntimeError(f"Cannot open source video: {source_video}")
        source_width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        probe.release()
        if source_width <= 0 or source_height <= 0:
            raise ValueError(f"Invalid source resolution {source_width}x{source_height}")
        width, height = self._output_dimensions(source_width, source_height)
        output_size = (width, height)
        actual_model = self.camera_model
        actual_projection = "rectilinear"
        if self.camera_model == "opencv_fisheye":
            old_intrinsics, distortion = self._opencv_fisheye_params(payload)
            map_one, map_two, new_intrinsics = self.build_opencv_fisheye_map(
                old_intrinsics,
                distortion,
                output_size,
                source_size=(source_width, source_height),
            )
        elif self.camera_model == "seucm" and all(
            payload.get(name) is not None for name in ("alpha", "beta")
        ):
            old_intrinsics = self.intrinsic_matrix(payload)
            alpha, beta = float(payload["alpha"]), float(payload["beta"])
            if not (math.isfinite(alpha) and 0 < alpha < 1 and math.isfinite(beta) and beta > 0):
                raise ValueError("source SEUCM alpha/beta must be finite and valid")
            actual_projection = self.output_projection
            map_one, map_two, new_intrinsics = self.build_seucm_map(
                old_intrinsics,
                alpha,
                beta,
                output_size,
                self.fov_degrees,
                actual_projection,
            )
        else:
            old_intrinsics = self.intrinsic_matrix(payload)
            if self.camera_model == "seucm":
                actual_model = "equidistant(fallback)"
            map_one, map_two, new_intrinsics = self.build_equidistant_map(
                old_intrinsics, output_size, self.fov_degrees
            )
        capture = cv2.VideoCapture(str(source_video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open source video: {source_video}")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0:
            capture.release()
            raise ValueError(f"Invalid source FPS {source_fps}: {source_video}")
        output_fps = self.output_fps if self.output_fps is not None else source_fps
        temporary = work_dir / "stage.mp4v.mp4"
        destination = work_dir / "video.mp4"
        writer = cv2.VideoWriter(
            str(temporary),
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            output_size,
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open output video writer: {temporary}")
        input_frames = output_frames = 0
        next_output_time = 0.0
        try:
            while True:
                decoded, frame = capture.read()
                if not decoded:
                    break
                frame_time = input_frames / source_fps
                if frame_time + 1e-9 >= next_output_time:
                    undistorted = cv2.remap(
                        frame,
                        map_one,
                        map_two,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                    )
                    if self.rotate_180:
                        undistorted = cv2.rotate(undistorted, cv2.ROTATE_180)
                    writer.write(undistorted)
                    output_frames += 1
                    next_output_time = output_frames / output_fps
                input_frames += 1
        finally:
            capture.release()
            writer.release()
        if output_frames == 0:
            raise RuntimeError(f"No frames decoded from {source_video}")
        completed = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(temporary),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(self.crf),
                "-movflags",
                "+faststart",
                str(destination),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        temporary.unlink(missing_ok=True)
        if completed.returncode:
            raise RuntimeError(
                f"ffmpeg failed ({completed.returncode}): {completed.stderr[-1000:]}"
            )
        (work_dir / "intrinsics.txt").write_text(
            f"{new_intrinsics[0, 0]:.6f} {new_intrinsics[1, 1]:.6f} "
            f"{new_intrinsics[0, 2]:.6f} {new_intrinsics[1, 2]:.6f}\n",
            encoding="utf-8",
        )
        return {
            "input_frames": input_frames,
            "output_frames": output_frames,
            "source_fps": source_fps,
            "output_fps": output_fps,
            "width": width,
            "height": height,
            "camera_model": actual_model,
            "output_projection": actual_projection,
        }
