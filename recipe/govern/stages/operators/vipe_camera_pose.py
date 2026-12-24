"""Camera intrinsics and camera-to-world poses from public nv-tlabs/vipe."""

from __future__ import annotations

import gc
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any, TypeAlias, TypeVar, cast

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    store_operator_artifact,
    store_operator_result,
)
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.media import MediaAccessor
from recipe.common.storage import ArtifactStore
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._video import acquire_video_path

VipeInference: TypeAlias = Callable[
    [Path, float, float | None, int | None, Path], Mapping[str, Any]
]
VipeBackendFactory: TypeAlias = Callable[[str, str, bool, bool, bool, Sequence[str]], VipeInference]
_CHUNK_SECONDS = 60
_CHUNK_OVERLAP_SECONDS = 5
_MANAGED_OVERRIDE_PREFIXES = (
    "streams",
    "output",
    "pipeline.output",
    "device",
    "gpu",
    "episode",
    "run",
    "hydra.run.dir",
    "hydra.job.chdir",
)


_Operator = TypeVar("_Operator", bound=Operator)


def log_episode_duration(
    method: Callable[[_Operator, Episode], None],
) -> Callable[[_Operator, Episode], None]:
    logger = logging.getLogger(method.__module__)

    @wraps(method)
    def timed(self: _Operator, episode: Episode) -> None:
        started = time.perf_counter()
        try:
            method(self, episode)
        finally:
            duration = time.perf_counter() - started
            message = (
                f"pose episode timing stage={self.name} "
                f"episode_uid={episode.episode_uid} elapsed_seconds={duration:.3f}"
            )
            if logger.isEnabledFor(logging.INFO):
                logger.info(message)
            else:
                print(f"INFO {message}", file=sys.stderr, flush=True)

    return timed


@component(
    name="vipe_camera_pose",
    kind=ComponentKind.OPERATOR,
    inject=("media_accessor_factory", "artifact_store_factory"),
)
class VipeCameraPoseOperator(Operator):
    """Run a public ViPE backend once per GPU actor and retain verified NPZ files."""

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources(cpus=1, gpu_memory_gb=float(parameters.get("gpu_memory_gb", 8)))

    @staticmethod
    def validate_configuration(
        *,
        streams: Sequence[str] | None = None,
        pipeline: str = "default",
        fps: float | None = 24,
        max_seconds: float | None = None,
        max_long_edge: int | None = 1080,
        execution_mode: str = "python",
        save_viz: bool = False,
        save_slam_map: bool = False,
        save_render_video: bool = False,
        hydra_overrides: Sequence[str] = (),
        gpu_memory_gb: float = 8,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
    ) -> tuple[str, ...]:
        if streams is not None and (
            isinstance(streams, (str, bytes))
            or any(not isinstance(stream, str) or not stream.strip() for stream in streams)
        ):
            raise ValueError("streams must contain non-empty strings")
        if not isinstance(pipeline, str) or not pipeline.strip():
            raise ValueError("pipeline must be a non-empty string")
        _validate_optional_positive_number(fps, "fps")
        _validate_optional_positive_number(max_seconds, "max_seconds")
        if max_long_edge is not None and (
            not isinstance(max_long_edge, int)
            or isinstance(max_long_edge, bool)
            or max_long_edge <= 0
        ):
            raise ValueError("max_long_edge must be a positive integer or null")
        if execution_mode not in {"python", "cli"}:
            raise ValueError("execution_mode must be 'python' or 'cli'")
        for value, name in (
            (save_viz, "save_viz"),
            (save_slam_map, "save_slam_map"),
            (save_render_video, "save_render_video"),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")
        overrides = _validate_hydra_overrides(hydra_overrides)
        if execution_mode == "cli" and (overrides or save_slam_map):
            raise ValueError("VIPE CLI mode does not support hydra_overrides or save_slam_map")
        if (
            isinstance(gpu_memory_gb, bool)
            or not isinstance(gpu_memory_gb, (int, float))
            or gpu_memory_gb <= 0
        ):
            raise ValueError("gpu_memory_gb must be positive")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if artifact_store_factory is not None and not callable(artifact_store_factory):
            raise TypeError("artifact_store_factory must be callable or null")
        return overrides

    def __init__(
        self,
        *,
        streams: Sequence[str] | None = None,
        pipeline: str = "default",
        fps: float | None = 24,
        max_seconds: float | None = None,
        max_long_edge: int | None = 1080,
        execution_mode: str = "python",
        save_viz: bool = False,
        save_slam_map: bool = False,
        save_render_video: bool = False,
        hydra_overrides: Sequence[str] = (),
        gpu_memory_gb: float = 8,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        _backend_factory: VipeBackendFactory | None = None,
    ) -> None:
        overrides = VipeCameraPoseOperator.validate_configuration(
            streams=streams,
            pipeline=pipeline,
            fps=fps,
            max_seconds=max_seconds,
            max_long_edge=max_long_edge,
            execution_mode=execution_mode,
            save_viz=save_viz,
            save_slam_map=save_slam_map,
            save_render_video=save_render_video,
            hydra_overrides=hydra_overrides,
            gpu_memory_gb=gpu_memory_gb,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
        )

        super().__init__(
            name="vipe_camera_pose",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=True,
                allows_retry=True,
            ),
            resources=StageResources(cpus=1, gpu_memory_gb=float(gpu_memory_gb)),
            fusion_barrier=True,
        )
        self.streams = tuple(streams) if streams is not None else None
        self.pipeline = pipeline.strip()
        self.fps = float(fps) if fps is not None else None
        self.max_seconds = float(max_seconds) if max_seconds is not None else None
        self.max_long_edge = max_long_edge
        self.execution_mode = execution_mode
        self.save_viz = save_viz
        self.save_slam_map = save_slam_map
        self.save_render_video = save_render_video
        self.hydra_overrides = overrides
        self._media_accessor_factory = media_accessor_factory
        self._artifact_store_factory = artifact_store_factory
        self._artifact_store: ArtifactStore | None = None
        self._backend_factory = _backend_factory
        self._media_accessor: MediaAccessor | None = None
        self._infer: VipeInference | None = None

    def setup_on_node(self) -> None:
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()

    def setup(self) -> None:
        if self._backend_factory is None and self._artifact_store is None:
            raise ConfigurationError("VIPE requires artifact_store_factory for model outputs")
        factory = self._backend_factory or _create_vipe_backend
        self._infer = factory(
            self.pipeline,
            self.execution_mode,
            self.save_viz,
            self.save_slam_map,
            self.save_render_video,
            self.hydra_overrides,
        )

    @log_episode_duration
    def process_episode(self, episode: Episode) -> None:
        from recipe.common.media._artifacts import publish_operator_files

        if self._infer is None:
            raise RuntimeError("vipe_camera_pose setup() must run before processing")
        streams = self.streams
        if streams is None:
            streams = semantic_streams(episode, "main")
        if not streams and episode.media:
            streams = (sorted(episode.media)[0],)
        actual_fps = self.fps

        files: list[dict[str, object]] = []
        stream_artifacts: list[dict[str, object]] = []
        summaries: list[dict[str, Any]] = []
        runtime_identities: list[Mapping[str, Any]] = []
        errors: list[str] = [] if streams else ["VIPE requires at least one input video stream"]
        for stream in streams or ():
            try:
                with (
                    tempfile.TemporaryDirectory(prefix="recipe-vipe-") as directory,
                    acquire_video_path(
                        episode, stream, self._media_accessor, source_only=True
                    ) as path,
                ):
                    actual_fps = self.fps if self.fps is not None else _episode_fps(episode)
                    raw = self._infer(
                        path,
                        actual_fps,
                        self.max_seconds,
                        self.max_long_edge,
                        Path(directory),
                    )
                    normalized = _normalize_vipe_result(raw)
                    slug = _stream_slug(stream)
                    pose_name = f"camera_poses_{slug}.npz"
                    output_files = _output_files(raw, Path(directory))
                    decoded_prefix = raw.get("decoded_frames_prefix")
                    decoded_count = raw.get("decoded_frame_count", 0)
                    files.extend(
                        publish_operator_files(
                            {
                                pose_name: _encode_pose_npz(normalized),
                                **{
                                    f"{slug}/{name}": content
                                    for name, content in output_files.items()
                                },
                            },
                            self._artifact_store,
                        )
                    )
                frame_count = int(normalized["frame_indices"].shape[0])
                stream_artifacts.append(
                    {
                        "stream": stream,
                        "pose_file": pose_name,
                        "source_ref": episode.media[stream].source_ref.to_dict(),
                        "prepared_video": (
                            f"{slug}/{raw['prepared_video']}" if raw.get("prepared_video") else None
                        ),
                        "decoded_frames_prefix": (
                            f"{slug}/{decoded_prefix}" if isinstance(decoded_prefix, str) else None
                        ),
                        "decoded_frame_count": decoded_count,
                        "fps": float(raw.get("fps", actual_fps)),
                        "camera_type": normalized["camera_type"],
                        "frame_indices": normalized["frame_indices"].tolist(),
                        "expected_frame_count": normalized["expected_frame_count"],
                        "num_frames": frame_count,
                        "observed_frame_count": raw.get("observed_frame_count", frame_count),
                        "chunks": raw.get("chunks", []),
                        "image_height": int(normalized["height"]),
                        "image_width": int(normalized["width"]),
                    }
                )
                summaries.append(
                    {
                        "stream": stream,
                        "success": True,
                        "num_frames": frame_count,
                        "pose_coverage": raw.get("observed_frame_count", frame_count)
                        / normalized["expected_frame_count"],
                        "expected_frame_count": normalized["expected_frame_count"],
                        "error_message": "",
                    }
                )
                runtime_identity = raw.get("runtime_identity", {})
                if isinstance(runtime_identity, Mapping):
                    runtime_identities.append(runtime_identity)
            except (DataInvariantError, OSError, RuntimeError, ValueError) as error:
                message = str(error)
                errors.append(f"{stream}: {message}")
                summaries.append(
                    {
                        "stream": stream,
                        "success": False,
                        "num_frames": 0,
                        "pose_coverage": 0.0,
                        "error_message": message,
                    }
                )

        effective_config: dict[str, Any] = {
            "pipeline": self.pipeline,
            "streams": list(streams or ()),
            "fps": actual_fps,
            "max_seconds": self.max_seconds,
            "chunk_seconds": _CHUNK_SECONDS,
            "chunk_overlap_seconds": _CHUNK_OVERLAP_SECONDS,
            "max_long_edge": self.max_long_edge,
            "execution_mode": self.execution_mode,
            "save_viz": self.save_viz,
            "save_slam_map": self.save_slam_map,
            "save_render_video": self.save_render_video,
            "hydra_overrides": list(self.hydra_overrides),
            "runtime_identity": dict(runtime_identities[0]) if runtime_identities else {},
        }
        digest = hashlib.sha256(
            json.dumps(effective_config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        error_message = "; ".join(errors)
        store_operator_result(
            episode,
            self.name,
            {
                "success": not errors,
                "pipeline": self.pipeline,
                "streams": summaries,
                "effective_config_sha256": digest,
                "error_message": error_message,
            },
        )
        episode.add_tag("vipe_pose_evaluated", stage_name=self.name)
        successful = [summary for summary in summaries if summary["success"]]
        if successful:
            episode.add_tag("vipe_pose_available", stage_name=self.name)
            episode.record_score(
                "vipe_pose_coverage_score",
                min(float(cast(float, summary["pose_coverage"])) for summary in successful),
                stage_name=self.name,
            )
        episode.record_attribute("vipe_pose_stream_count", len(successful), stage_name=self.name)
        if files:
            store_operator_artifact(
                episode,
                self.name,
                {
                    "manifest": {
                        "effective_config": effective_config,
                        "effective_config_sha256": digest,
                    },
                    "streams": stream_artifacts,
                    "files": files,
                },
                artifact_store=self._artifact_store,
            )
        if errors:
            episode.mark_failed(self.name, error_message)
        else:
            episode.record_passed(self.name, f"posed_streams={len(stream_artifacts)}")


def _validate_optional_positive_number(value: float | None, name: str) -> None:
    if value is not None and (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive number or null")


def _validate_hydra_overrides(overrides: Sequence[str]) -> tuple[str, ...]:
    if isinstance(overrides, (str, bytes)):
        raise ValueError("hydra_overrides must be a sequence of strings")
    normalized: list[str] = []
    for override in overrides:
        if not isinstance(override, str) or not override.strip() or "=" not in override:
            raise ValueError("hydra_overrides must contain non-empty key=value strings")
        value = override.strip()
        key = value.split("=", 1)[0].lstrip("+~")
        if re.search(r"password|credential|secret|token|api[_-]?key", key, re.IGNORECASE):
            raise ValueError("Hydra overrides must not contain credentials")
        if "${oc.env:" in value:
            raise ValueError("Hydra overrides must not interpolate environment secrets")
        if any(
            key == prefix or key.startswith(prefix + ".") for prefix in _MANAGED_OVERRIDE_PREFIXES
        ):
            raise ValueError(f"Hydra override {key!r} is managed by Curator")
        normalized.append(value)
    return tuple(normalized)


def _episode_fps(episode: Episode) -> float:
    value = episode.metadata.get("fps")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise DataInvariantError("episode fps must be a positive number when fps is null")
    return float(value)


def _stream_slug(stream: str) -> str:
    slug = "".join(character if character.isalnum() else "_" for character in stream).strip("_")
    return f"{slug or 'video'}_{hashlib.sha256(stream.encode()).hexdigest()[:10]}"


def _normalize_vipe_result(raw: Mapping[str, Any]) -> dict[str, Any]:
    np = import_module("numpy")
    c2w_source = raw.get("c2w", raw.get("camera_extrinsics_c2w"))
    intrins_source = raw.get("intrins", raw.get("camera_intrinsics"))
    if c2w_source is None or intrins_source is None:
        raise ValueError("VIPE result must contain c2w and intrins")
    c2w = np.asarray(c2w_source, dtype=np.float32)
    if c2w.ndim == 3 and c2w.shape[1:] == (3, 4):
        bottom = np.broadcast_to(np.array([0, 0, 0, 1], dtype=np.float32), (len(c2w), 1, 4))
        c2w = np.concatenate((c2w, bottom), axis=1)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) == 0:
        raise ValueError("VIPE c2w must have shape (N, 4, 4)")
    intrins = np.asarray(intrins_source, dtype=np.float32)
    if intrins.ndim == 3 and intrins.shape[1:] == (3, 3):
        intrins = intrins[:, (0, 1, 0, 1), (0, 1, 2, 2)]
    camera_type = str(raw.get("camera_type", "pinhole")).lower()
    dimensions = {"pinhole": 4, "mei": 5, "panorama": 4}
    if camera_type not in dimensions:
        raise ValueError(f"unsupported VIPE camera type: {camera_type}")
    if intrins.shape != (len(c2w), dimensions[camera_type]):
        raise ValueError(f"VIPE intrins shape does not match {camera_type} camera model")
    frame_indices = np.asarray(raw.get("frame_indices", np.arange(len(c2w))))
    if (
        frame_indices.shape != (len(c2w),)
        or frame_indices.dtype.kind not in "iu"
        or (frame_indices < 0).any()
        or (frame_indices[1:] <= frame_indices[:-1]).any()
    ):
        raise ValueError("VIPE frame_indices must be increasing nonnegative integer indices")
    expected_count = raw.get("expected_frame_count", len(c2w))
    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or expected_count <= 0
        or frame_indices[-1] >= expected_count
    ):
        raise ValueError("VIPE frame indices must be inside expected_frame_count")
    if not np.isfinite(c2w).all() or not np.isfinite(intrins).all():
        raise ValueError("VIPE poses and intrinsics must be finite")
    height = raw.get("height", raw.get("image_height"))
    width = raw.get("width", raw.get("image_width"))
    if not isinstance(height, int) or isinstance(height, bool) or height <= 0:
        raise ValueError("VIPE height must be a positive integer")
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError("VIPE width must be a positive integer")
    return {
        "frame_indices": frame_indices,
        "intrins": intrins,
        "c2w": c2w,
        "height": height,
        "width": width,
        "camera_type": camera_type,
        "expected_frame_count": expected_count,
    }


def _encode_pose_npz(result: Mapping[str, Any]) -> bytes:
    np = import_module("numpy")
    payload = io.BytesIO()
    np.savez_compressed(
        payload,
        frame_indices=result["frame_indices"],
        intrins=result["intrins"],
        c2w=result["c2w"],
        height=np.int64(result["height"]),
        width=np.int64(result["width"]),
        camera_type=np.str_(result["camera_type"]),
        expected_frame_count=np.int64(result["expected_frame_count"]),
    )
    return payload.getvalue()


def _interpolate_camera_window(raw: Mapping[str, Any]) -> dict[str, Any]:
    np = import_module("numpy")
    transforms = import_module("scipy.spatial.transform")
    result = _normalize_vipe_result(raw)
    indices = result["frame_indices"]
    frames = np.arange(result["expected_frame_count"])
    poses = np.repeat(np.eye(4)[None], len(frames), axis=0)
    for axis in range(3):
        poses[:, axis, 3] = np.interp(frames, indices, result["c2w"][:, axis, 3])
    rotations = transforms.Rotation.from_matrix(result["c2w"][:, :3, :3])
    if len(indices) == 1:
        poses[:, :3, :3] = rotations.as_matrix()[0]
    else:
        # Endpoint holds avoid inventing motion outside the estimated interval.
        poses[:, :3, :3] = transforms.Slerp(indices, rotations)(
            np.clip(frames, indices[0], indices[-1])
        ).as_matrix()
    intrinsics = np.column_stack(
        [
            np.interp(frames, indices, result["intrins"][:, axis])
            for axis in range(result["intrins"].shape[1])
        ]
    )
    return {**result, "frame_indices": frames, "c2w": poses, "intrins": intrinsics}


def _align_camera_window(
    reference: Any, candidate: Any, overlap: int
) -> tuple[Any, dict[str, Any]]:
    np = import_module("numpy")
    rotation_type = import_module("scipy.spatial.transform").Rotation
    rotation = (
        rotation_type.from_matrix(
            reference[:, :3, :3] @ candidate[:overlap, :3, :3].transpose(0, 2, 1)
        )
        .mean()
        .as_matrix()
    )
    source = candidate[:overlap, :3, 3] @ rotation.T
    target = reference[:, :3, 3]
    centered_source = source - source.mean(axis=0)
    centered_target = target - target.mean(axis=0)
    source_energy = float(np.sum(centered_source**2))
    target_energy = float(np.sum(centered_target**2))
    # Static/pure-rotation overlap cannot identify scale; retain VIPE's metric scale.
    scale = (
        float(np.sum(centered_source * centered_target) / source_energy)
        if min(source_energy, target_energy) > overlap * 1e-8
        else 1.0
    )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("VIPE overlapping camera motion has no positive alignment scale")
    translation = target.mean(axis=0) - scale * source.mean(axis=0)
    aligned = candidate.copy()
    aligned[:, :3, :3] = rotation @ candidate[:, :3, :3]
    aligned[:, :3, 3] = scale * (candidate[:, :3, 3] @ rotation.T) + translation
    return aligned, {
        "scale": scale,
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
    }


def _blend_camera_overlap(first: Any, second: Any) -> Any:
    np = import_module("numpy")
    rotation_type = import_module("scipy.spatial.transform").Rotation
    weights = np.linspace(0, 1, len(first)) if len(first) > 1 else np.array([0.5])
    result = first.copy()
    result[:, :3, 3] = (
        first[:, :3, 3] * (1 - weights[:, None]) + second[:, :3, 3] * weights[:, None]
    )
    first_rotation = rotation_type.from_matrix(first[:, :3, :3])
    relative = first_rotation.inv() * rotation_type.from_matrix(second[:, :3, :3])
    result[:, :3, :3] = (
        first_rotation * rotation_type.from_rotvec(relative.as_rotvec() * weights[:, None])
    ).as_matrix()
    return result


def _output_files(raw: Mapping[str, Any], work_dir: Path) -> dict[str, Path | bytes]:
    values = raw.get("output_file_paths", raw.get("output_files", {}))
    if not isinstance(values, Mapping):
        raise ValueError("VIPE output_file_paths must be a mapping")
    result: dict[str, Path | bytes] = {}
    for name, content in values.items():
        if (
            not isinstance(name, str)
            or not name
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or "\\" in name
        ):
            raise ValueError("VIPE output file names must be safe relative paths")
        if not isinstance(content, (Path, bytes)):
            raise ValueError("VIPE output files must contain paths or bytes")
        if isinstance(content, Path) and (
            not content.resolve().is_relative_to(work_dir.resolve()) or not content.is_file()
        ):
            raise ValueError("VIPE output paths must be files inside the caller work directory")
        result[name] = content
    if raw.get("prepared_video") is not None and raw["prepared_video"] not in result:
        raise ValueError("VIPE prepared_video must reference a published output file")
    decoded_prefix = raw.get("decoded_frames_prefix")
    decoded_count = raw.get("decoded_frame_count", 0)
    if decoded_prefix is not None:
        if (
            not isinstance(decoded_prefix, str)
            or not decoded_prefix
            or Path(decoded_prefix).is_absolute()
            or ".." in Path(decoded_prefix).parts
        ):
            raise ValueError("VIPE decoded_frames_prefix must be a safe relative path")
        decoded_names = [
            name
            for name in result
            if name.startswith(decoded_prefix.rstrip("/") + "/") and name.endswith(".png")
        ]
        if (
            not isinstance(decoded_count, int)
            or isinstance(decoded_count, bool)
            or decoded_count != len(decoded_names)
        ):
            raise ValueError("VIPE decoded_frame_count must match published PNG files")
    elif decoded_count != 0:
        raise ValueError("VIPE decoded_frame_count requires decoded_frames_prefix")
    return result


def _load_vipe_python_pipeline(
    pipeline_name: str,
    save_viz: bool,
    save_slam_map: bool,
    hydra_overrides: Sequence[str],
) -> tuple[Any, dict[str, Any], Any, Any]:
    try:
        hydra = import_module("hydra")
        vipe = import_module("vipe")
        streams_base = import_module("vipe.streams.base")
        frame_stream = import_module("vipe.streams.frame_dir_stream")
        omega = import_module("omegaconf").OmegaConf
    except ModuleNotFoundError as error:
        raise ConfigurationError(
            "vipe_camera_pose requires public nv-tlabs/vipe and the media extra"
        ) from error

    overrides = [
        f"pipeline={pipeline_name}",
        "pipeline.output.save_artifacts=true",
        f"pipeline.output.save_viz={str(save_viz).lower()}",
        *hydra_overrides,
    ]
    with hydra.initialize_config_dir(config_dir=str(vipe.get_config_path()), version_base=None):
        args = hydra.compose("default", overrides=overrides)
    if "save_slam_map" in args.pipeline.output:
        args.pipeline.output.save_slam_map = save_slam_map
    elif save_slam_map:
        raise ConfigurationError(f"public VIPE {pipeline_name} does not support SLAM map export")
    if pipeline_name == "panorama" or args.pipeline.get("init", {}).get("camera_type") != "pinhole":
        args.pipeline.slam.ba.fused = False
    try:
        config_api = import_module("vipe.config")
    except ModuleNotFoundError as error:
        if error.name != "vipe.config":
            raise
    else:
        # Current public releases resolve ba.fused=auto through their typed
        # schema, including robust kernels and sparse-track incompatibilities.
        args.pipeline = config_api.validate_typed_config(args).pipeline.to_dictconfig()
    pipeline = vipe.make_pipeline(args.pipeline)
    runtime_identity = _runtime_identity(vipe)
    runtime_identity["pipeline_config"] = omega.to_container(args.pipeline, resolve=True)
    return (
        pipeline,
        runtime_identity,
        frame_stream.FrameDirStream,
        streams_base.ProcessedVideoStream,
    )


def _create_vipe_backend(
    pipeline_name: str,
    execution_mode: str,
    save_viz: bool,
    save_slam_map: bool,
    save_render_video: bool,
    hydra_overrides: Sequence[str],
) -> VipeInference:
    if execution_mode == "cli":
        return _create_cli_backend(pipeline_name, save_viz, save_render_video)
    pipeline, runtime_identity, frames_type, processed_stream = _load_vipe_python_pipeline(
        pipeline_name, save_viz, save_slam_map, hydra_overrides
    )

    def infer(
        video_path: Path,
        fps: float,
        max_seconds: float | None,
        max_long_edge: int | None,
        work_dir: Path,
    ) -> Mapping[str, Any]:
        prepared = work_dir / f"input_repack_{fps:g}fps.mp4"
        render = work_dir / f"input_render_{fps:g}fps.mp4" if save_render_video else None
        _prepare_video(video_path, prepared, fps, max_seconds, max_long_edge, render)
        images_dir = work_dir / "images"
        images_dir.mkdir()
        _extract_frames(prepared, images_dir)
        image_paths = sorted(images_dir.glob("*.png"), key=lambda path: int(path.stem))

        # Public FrameDirStream defaults to 30 fps; override its public method so
        # keyframe cadence and saved visualization timestamps match the prepared video.
        prepared_frames = type("PreparedFrames", (frames_type,), {"fps": lambda self: fps})

        native_dir = work_dir / "native"
        native_dir.mkdir()

        def run_window(start: int, stop: int, output: Path) -> None:
            with tempfile.TemporaryDirectory(prefix="vipe-window-", dir=work_dir) as directory:
                frames_dir = images_dir
                if start or stop != len(image_paths):
                    frames_dir = Path(directory)
                    for index, image in enumerate(image_paths[start:stop], 1):
                        os.link(image, frames_dir / f"{index:05d}.png")
                pipeline.out_path = output
                stream = processed_stream(prepared_frames(frames_dir, name="input"), []).cache(
                    desc="Reading image frames"
                )
                try:
                    with _visualization_font_fallback(save_viz):
                        pipeline.run(stream)
                finally:
                    del stream
                    gc.collect()

        window_result = _run_vipe_windows(
            prepared, len(image_paths), native_dir, fps, run_window, save_viz, save_slam_map
        )
        return _finish_result(
            work_dir,
            native_dir,
            prepared,
            render,
            fps,
            save_viz,
            save_slam_map,
            runtime_identity,
            window_result,
        )

    return infer


@contextmanager
def _visualization_font_fallback(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    fonts: Any = import_module("PIL.ImageFont")
    original = fonts.truetype
    fallback = fonts.load_default()

    def truetype(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except OSError as error:
            if "cannot open resource" not in str(error):
                raise
            return fallback

    fonts.truetype = truetype
    try:
        yield
    finally:
        fonts.truetype = original


def _create_cli_backend(
    pipeline_name: str,
    save_viz: bool,
    save_render_video: bool = False,
) -> VipeInference:
    if shutil.which("vipe") is None:
        raise ConfigurationError("vipe_camera_pose CLI mode requires the public 'vipe' command")

    def infer(
        video_path: Path,
        fps: float,
        max_seconds: float | None,
        max_long_edge: int | None,
        work_dir: Path,
    ) -> Mapping[str, Any]:
        prepared = work_dir / f"input_repack_{fps:g}fps.mp4"
        render = work_dir / f"input_render_{fps:g}fps.mp4" if save_render_video else None
        _prepare_video(video_path, prepared, fps, max_seconds, max_long_edge, render)
        images_dir = work_dir / "images"
        images_dir.mkdir()
        _extract_frames(prepared, images_dir)
        native_dir = work_dir / "native"
        native_dir.mkdir()
        frame_count = sum(1 for _ in images_dir.glob("*.png"))
        prepared_fps = _video_metadata(prepared)["fps"]

        def run_window(start: int, stop: int, output: Path) -> None:
            with tempfile.TemporaryDirectory(prefix="vipe-window-", dir=work_dir) as directory:
                video = prepared
                if start or stop != frame_count:
                    video = Path(directory) / "input.mp4"
                    _run_checked(
                        [
                            "ffmpeg",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-y",
                            "-ss",
                            f"{start / prepared_fps:.12f}",
                            "-i",
                            str(prepared),
                            "-an",
                            "-frames:v",
                            str(stop - start),
                            "-vf",
                            "setpts=PTS-STARTPTS",
                            "-r",
                            f"{fps:g}",
                            "-fps_mode",
                            "cfr",
                            "-c:v",
                            "libx264",
                            "-crf",
                            "0",
                            str(video),
                        ],
                        "lossless window extraction",
                    )
                command = [
                    "vipe",
                    "infer",
                    str(video),
                    "--output",
                    str(output),
                    "--pipeline",
                    pipeline_name,
                ]
                if save_viz:
                    command.append("--visualize")
                _run_checked(command, "CLI inference")

        window_result = _run_vipe_windows(
            prepared, frame_count, native_dir, fps, run_window, save_viz, False
        )
        identity = _runtime_identity(import_module("vipe"))
        identity["pipeline"] = pipeline_name
        return _finish_result(
            work_dir,
            native_dir,
            prepared,
            render,
            fps,
            save_viz,
            False,
            identity,
            window_result,
        )

    return infer


def _run_vipe_windows(
    prepared: Path,
    frame_count: int,
    native_dir: Path,
    fps: float,
    run_window: Callable[[int, int, Path], None],
    save_viz: bool,
    save_slam_map: bool,
) -> dict[str, Any]:
    metadata = _video_metadata(prepared)
    if frame_count != metadata["expected_frame_count"]:
        raise ValueError("VIPE decoded frames must match the prepared video frame count")
    limit = max(1, math.floor(fps * _CHUNK_SECONDS))
    if frame_count <= limit:
        run_window(0, frame_count, native_dir)
        return {}
    if limit < 2:
        raise ValueError("VIPE windowing requires at least two frames per 60 seconds")

    np = import_module("numpy")
    overlap = min(limit - 1, max(1, round(fps * _CHUNK_OVERLAP_SECONDS)))
    poses = np.repeat(np.eye(4)[None], frame_count, axis=0)
    observed = np.zeros(frame_count, dtype=bool)
    intrinsics: Any = None
    camera_type = ""
    files: dict[str, Path] = {}
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < frame_count:
        stop = min(start + limit, frame_count)
        output = native_dir / "chunks" / f"{len(chunks):05d}"
        output.mkdir(parents=True)
        run_window(start, stop, output)
        raw = _read_public_artifact(output, prepared)
        raw["expected_frame_count"] = stop - start
        window = _interpolate_camera_window(raw)
        if not camera_type:
            camera_type = window["camera_type"]
            intrinsics = np.empty((frame_count, window["intrins"].shape[1]))
        elif window["camera_type"] != camera_type:
            raise ValueError("VIPE windows must use the same camera model")
        observed[start + raw["frame_indices"]] = True
        transform = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0] * 3}
        current = window["c2w"]
        if start:
            current, transform = _align_camera_window(
                poses[start : start + overlap], current, overlap
            )
            current[:overlap] = _blend_camera_overlap(
                poses[start : start + overlap], current[:overlap]
            )
            weights = np.linspace(0, 1, overlap)[:, None] if overlap > 1 else np.array([[0.5]])
            window["intrins"][:overlap] = (
                intrinsics[start : start + overlap] * (1 - weights)
                + window["intrins"][:overlap] * weights
            )
        poses[start:stop] = current
        intrinsics[start:stop] = window["intrins"]
        chunks.append({"start_frame": start, "stop_frame": stop, "world_transform": transform})
        for name, path in _collect_optional_outputs(output, save_viz, save_slam_map, False).items():
            files[f"native/chunks/{len(chunks) - 1:05d}/{name}"] = path
        if stop == frame_count:
            break
        start = stop - overlap

    indices = np.arange(frame_count)
    (native_dir / "pose").mkdir()
    (native_dir / "intrinsics").mkdir()
    np.savez_compressed(native_dir / "pose/input.npz", inds=indices, data=poses)
    np.savez_compressed(native_dir / "intrinsics/input.npz", inds=indices, data=intrinsics)
    (native_dir / "intrinsics/input_camera.txt").write_text(
        "".join(f"{index}: {camera_type.upper()}\n" for index in indices)
    )
    manifest = {
        "version": 1,
        "fps": fps,
        "expected_frame_count": frame_count,
        "chunk_seconds": _CHUNK_SECONDS,
        "chunk_overlap_seconds": _CHUNK_OVERLAP_SECONDS,
        "observed_frame_count": int(observed.sum()),
        "chunks": chunks,
    }
    manifest_path = prepared.parent / "vipe_chunks.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True))
    files[manifest_path.name] = manifest_path
    return {
        "chunks": chunks,
        "observed_frame_count": int(observed.sum()),
        "output_file_paths": files,
    }


def _extract_frames(
    video_path: Path,
    output_dir: Path,
) -> None:
    _run_checked(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            str(output_dir / "%05d.png"),
        ],
        "frame extraction",
    )
    if not any(output_dir.glob("*.png")):
        raise RuntimeError("VIPE frame extraction produced no frames")


def _prepare_video(
    source: Path,
    target: Path,
    fps: float,
    max_seconds: float | None,
    max_long_edge: int | None,
    render: Path | None = None,
) -> None:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if max_seconds is not None:
        command.extend(("-t", str(max_seconds)))
    command.extend(("-i", str(source)))
    scale = (
        "null"
        if max_long_edge is None
        else (
            f"scale=w='min(iw,{max_long_edge})':h='min(ih,{max_long_edge})'"
            ":force_original_aspect_ratio=decrease:force_divisible_by=2"
        )
    )
    encoding = ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
    if render is None:
        command.extend(("-map", "0:v:0", "-vf", f"fps={fps:g},{scale}", *encoding, str(target)))
    else:
        command.extend(
            (
                "-filter_complex",
                f"[0:v:0]fps={fps:g},split=2[render][source];[source]{scale}[tracking]",
                "-map",
                "[tracking]",
                *encoding,
                str(target),
                "-map",
                "[render]",
                *encoding,
                str(render),
            )
        )
    _run_checked(command, "video preprocessing")
    for output in (target, render):
        if output is not None and (not output.is_file() or output.stat().st_size == 0):
            raise RuntimeError(f"VIPE video preprocessing output is missing or empty: {output}")


def _read_public_artifact(work_dir: Path, prepared: Path) -> dict[str, Any]:
    """Read public NPZ/sidecar schemas without importing GPU-dependent vipe.utils.io."""
    np = import_module("numpy")
    artifacts = sorted((work_dir / "pose").glob("*.npz"))
    if len(artifacts) != 1:
        raise RuntimeError(f"VIPE expected one pose artifact, found {len(artifacts)}")
    pose_path = artifacts[0]
    with np.load(pose_path, allow_pickle=False) as archive:
        poses, indices = archive["data"], archive["inds"]
    intr_path = work_dir / "intrinsics" / pose_path.name
    with np.load(intr_path, allow_pickle=False) as archive:
        intrinsics, intr_indices = archive["data"], archive["inds"]
    for label, values, data in (("pose", indices, poses), ("intrinsics", intr_indices, intrinsics)):
        if (
            values.ndim != 1
            or values.dtype.kind not in "iu"
            or len(values) != len(data)
            or len(np.unique(values)) != len(values)
            or (values < 0).any()
        ):
            raise ValueError(f"VIPE invalid {label} indices")
    lookup = {int(index): position for position, index in enumerate(intr_indices)}
    if not all(int(index) in lookup for index in indices):
        raise ValueError("VIPE poses have no matching intrinsics frame indices")
    camera_path = intr_path.with_name(f"{intr_path.stem}_camera.txt")
    if not camera_path.is_file():
        raise ValueError("VIPE camera model metadata is missing")
    camera_types: dict[int, str] = {}
    for line in camera_path.read_text().splitlines():
        index, camera = line.split(":", 1)
        frame_index = int(index)
        if frame_index in camera_types:
            raise ValueError("VIPE camera model metadata has duplicate frame indices")
        camera_types[frame_index] = camera.strip().lower()
    if not all(int(index) in camera_types for index in intr_indices):
        raise ValueError("VIPE intrinsics have no matching camera model metadata")
    models = {camera_types[int(index)] for index in indices}
    if len(models) != 1:
        raise ValueError("VIPE stream has mixed or missing camera models")
    metadata = _video_metadata(prepared)
    return {
        "frame_indices": indices,
        "intrins": intrinsics[[lookup[int(index)] for index in indices]],
        "c2w": poses,
        "camera_type": models.pop(),
        **metadata,
    }


def _collect_optional_outputs(
    work_dir: Path,
    save_viz: bool,
    save_slam_map: bool,
    save_render_video: bool,
) -> dict[str, Path]:
    folders = ["pose", "intrinsics"]
    if save_viz:
        folders.extend(("rgb", "depth", "flow", "mask", "vipe", "vipe_aux_vis"))
    elif save_slam_map:
        folders.append("vipe")
    result = {
        path.relative_to(work_dir).as_posix(): path
        for folder in folders
        for path in sorted((work_dir / folder).rglob("*"))
        if path.is_file()
    }
    if save_slam_map and not any((work_dir / "vipe").glob("*_slam_map.pt")):
        raise RuntimeError("VIPE requested SLAM map was not produced")
    if save_viz and (
        not any((work_dir / "rgb").glob("*.mp4")) or not any((work_dir / "vipe").glob("*_vis.mp4"))
    ):
        raise RuntimeError("VIPE requested visualization artifacts were not produced")
    return result


def _video_metadata(path: Path) -> dict[str, Any]:
    cv2 = import_module("cv2")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"cannot open VIPE prepared video: {path.name}")
        metadata = {
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "expected_frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        }
        if any(value <= 0 for value in metadata.values()):
            raise ValueError("VIPE prepared video has invalid dimensions, duration or fps")
        return metadata
    finally:
        capture.release()


def _finish_result(
    work_dir: Path,
    native_dir: Path,
    prepared: Path,
    render: Path | None,
    fps: float,
    save_viz: bool,
    save_slam_map: bool,
    runtime_identity: Mapping[str, Any],
    window_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = _normalize_vipe_result(_read_public_artifact(native_dir, prepared))
    files = {
        f"native/{name}": path
        for name, path in _collect_optional_outputs(
            native_dir,
            save_viz and not window_result,
            save_slam_map and not window_result,
            False,
        ).items()
    }
    if window_result:
        files.update(window_result["output_file_paths"])
        result.update(
            chunks=window_result["chunks"],
            observed_frame_count=window_result["observed_frame_count"],
        )
    files[prepared.name] = prepared
    decoded_frames = sorted((work_dir / "images").glob("*.png"))
    if not decoded_frames:
        raise RuntimeError("VIPE produced no decoded PNG frames")
    files.update({f"decoded_frames/{path.name}": path for path in decoded_frames})
    if render is not None:
        render_metadata = _video_metadata(render)
        if render_metadata["expected_frame_count"] != result[
            "expected_frame_count"
        ] or not math.isclose(render_metadata["fps"], fps):
            raise ValueError("VIPE render video is not frame-aligned with tracking video")
        files[render.name] = render
    intrinsics_path = work_dir / "camera_intrinsic.json"
    extrinsics_path = work_dir / "camera_extrinsic_c2w.json"
    with intrinsics_path.open("w") as intrinsic_file, extrinsics_path.open("w") as extrinsic_file:
        for intrinsics, pose in zip(result["intrins"], result["c2w"], strict=True):
            fx, fy, cx, cy = (float(value) for value in intrinsics[:4])
            matrix = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            intrinsic_record: Any = matrix
            if result["camera_type"] == "mei":
                intrinsic_record = {
                    "camera_type": "mei",
                    "matrix": matrix,
                    "xi": float(intrinsics[4]),
                }
            intrinsic_file.write(json.dumps(intrinsic_record) + "\n")
            extrinsic_file.write(json.dumps(pose[:3].tolist()) + "\n")
    resolution_path = work_dir / "image_resolution.txt"
    resolution_path.write_text(f"height, width = {result['height']},{result['width']}\n")
    for path in (intrinsics_path, extrinsics_path, resolution_path):
        files[path.name] = path
    result.update(
        fps=fps,
        prepared_video=prepared.name,
        decoded_frames_prefix="decoded_frames",
        decoded_frame_count=len(decoded_frames),
        output_file_paths=files,
        runtime_identity=runtime_identity,
    )
    return result


def _runtime_identity(vipe: Any) -> dict[str, Any]:
    identity: dict[str, Any] = {"upstream": "nv-tlabs/vipe"}
    try:
        package = distribution("nvidia-vipe")
        identity["version"] = package.version
        direct_url = json.loads(package.read_text("direct_url.json") or "{}")
        revision = direct_url.get("vcs_info", {}).get("commit_id")
        if revision:
            identity["git_commit"] = revision
    except PackageNotFoundError:
        identity["version"] = str(getattr(vipe, "__version__", "unknown"))
    module_file = getattr(vipe, "__file__", None)
    if module_file and shutil.which("git"):
        root = Path(module_file).resolve().parent.parent
        if (root / ".git").exists():
            completed = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0:
                identity["git_commit"] = completed.stdout.strip()
    return identity


def _run_checked(command: list[str], label: str) -> None:
    if shutil.which(command[0]) is None:
        raise RuntimeError(f"vipe_camera_pose requires {command[0]}")
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        detail = (completed.stderr or completed.stdout)[-12_000:]
        raise RuntimeError(f"VIPE {label} failed ({completed.returncode}): {detail}")
