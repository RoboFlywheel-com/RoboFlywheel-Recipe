"""Render existing 200-D world-space MANO state over an ego video."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import Any, TypeAlias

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
from recipe.common.media._artifacts import (
    materialize_input_file,
    materialize_operator_file,
    publish_operator_files,
)
from recipe.common.model_assets import hand_runtime
from recipe.common.model_assets import worker as model_worker
from recipe.common.model_assets.hand_runtime import (
    checkpoint_root_path,
    draw_hand_keypoints,
    model_runtime_environment,
    prepared_video_info,
    validate_dynhamer_bindings,
)
from recipe.common.model_assets.preinstalled import PreinstalledRuntime, source_files
from recipe.common.storage import ArtifactStore, StoreSet
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._video import acquire_video_path
from recipe.govern.stages.operators.mano_sgslerp import SLOTS, UNIFIED_DIM

VisualizationBackend: TypeAlias = Callable[
    [Path, Any, Any, tuple[float, float, float, float], float, Path], Mapping[str, Any]
]


def decode_mano_states(states: Any) -> tuple[Any, Any, Any, Any, Any]:
    np = import_module("numpy")
    states = np.asarray(states, dtype=np.float32)
    if states.ndim != 2 or states.shape[1] != UNIFIED_DIM:
        raise ValueError(f"Expected (T, {UNIFIED_DIM}) states, got {states.shape}")

    def slot(name: str) -> Any:
        start, end = SLOTS[name]
        return states[:, start:end]

    translation = np.stack((slot("right_wrist_pos"), slot("left_wrist_pos")), axis=0)
    root_orient = np.stack((slot("right_wrist_rot"), slot("left_wrist_rot")), axis=0)
    pose_body = np.stack((slot("right_theta"), slot("left_theta")), axis=0)
    betas = np.stack((slot("right_beta"), slot("left_beta")), axis=0)
    present = np.stack(
        (
            np.any(
                np.concatenate(
                    (slot("right_wrist_pos"), slot("right_wrist_rot"), slot("right_theta")),
                    axis=1,
                )
                != 0,
                axis=1,
            ),
            np.any(
                np.concatenate(
                    (slot("left_wrist_pos"), slot("left_wrist_rot"), slot("left_theta")),
                    axis=1,
                )
                != 0,
                axis=1,
            ),
        ),
        axis=0,
    )
    return translation, root_orient, pose_body, betas, present


def representative_betas(betas: Any, present: Any) -> Any:
    np = import_module("numpy")
    betas = np.asarray(betas, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    if betas.ndim != 3 or betas.shape[:2] != present.shape:
        raise ValueError(f"Incompatible beta/presence shapes: {betas.shape}, {present.shape}")
    selected = np.zeros((betas.shape[0], betas.shape[2]), dtype=np.float32)
    for hand_index in range(betas.shape[0]):
        valid = np.flatnonzero(present[hand_index])
        if len(valid):
            selected[hand_index] = betas[hand_index, valid[len(valid) // 2]]
    return selected


def parse_intrinsics(value: Any) -> tuple[float, float, float, float]:
    np = import_module("numpy")
    if isinstance(value, Mapping):
        cx = value.get("cx", value.get("u0"))
        cy = value.get("cy", value.get("v0"))
        value = [value.get("fx"), value.get("fy"), cx, cy]
    intrinsics = np.asarray(value, dtype=np.float64)
    if intrinsics.shape == (3, 3):
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    elif intrinsics.size == 4:
        fx, fy, cx, cy = intrinsics.reshape(-1)
    else:
        raise ValueError(f"Unsupported intrinsic shape: {intrinsics.shape}")
    values = (float(fx), float(fy), float(cx), float(cy))
    if not all(np.isfinite(values)) or fx <= 0 or fy <= 0 or cx < 0 or cy < 0:
        raise ValueError(f"Invalid intrinsics: {values}")
    return values


def quaternion_xyzw_to_matrix(quaternions: Any) -> Any:
    np = import_module("numpy")
    quaternions = np.asarray(quaternions, dtype=np.float64)
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError(f"Expected (T, 4) quaternions, got {quaternions.shape}")
    norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Camera pose contains a zero quaternion")
    x, y, z, w = (quaternions / norms).T
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=1,
    ).reshape(-1, 3, 3)


def world_joints_to_camera(joints: Any, camera_pose: Any) -> Any:
    np = import_module("numpy")
    joints = np.asarray(joints, dtype=np.float64)
    camera_pose = np.asarray(camera_pose, dtype=np.float64)
    if joints.ndim != 4 or joints.shape[-1] != 3:
        raise ValueError(f"Invalid joint shape: {joints.shape}")
    if camera_pose.shape != (joints.shape[1], 7):
        raise ValueError(f"Camera pose shape {camera_pose.shape} does not match {joints.shape}")
    camera_to_world = quaternion_xyzw_to_matrix(camera_pose[:, 3:7])
    world_to_camera = np.swapaxes(camera_to_world, 1, 2)
    relative = joints - camera_pose[None, :, None, :3]
    return np.einsum("tij,htkj->htki", world_to_camera, relative)


def project_points(points: Any, intrinsics: tuple[float, float, float, float]) -> tuple[Any, Any]:
    np = import_module("numpy")
    points = np.asarray(points, dtype=np.float64)
    fx, fy, cx, cy = intrinsics
    depth = points[..., 2]
    valid = np.isfinite(points).all(axis=-1) & (depth > 1e-3)
    safe_depth = np.where(valid, depth, 1.0)
    pixels = np.stack(
        (fx * points[..., 0] / safe_depth + cx, fy * points[..., 1] / safe_depth + cy),
        axis=-1,
    )
    valid &= np.isfinite(pixels).all(axis=-1)
    return pixels, valid


def mano_worker_source_files() -> dict[str, Path]:
    """Identify the Curator renderer, pose conversion and media helpers shared by both Stages."""
    modules = ("mano_visualization.py", "mano_sgslerp.py", "_dataset_semantics.py", "_video.py")
    return {f"curator/{module}": Path(__file__).with_name(module) for module in modules}


@component(
    name="mano_visualization",
    kind=ComponentKind.OPERATOR,
    inject=(
        "media_accessor_factory",
        "artifact_store_factory",
        "source_stores_factory",
        "python_executable",
        "repository_root",
        "checkpoint_root",
    ),
)
class ManoVisualizationOperator(PreinstalledRuntime, Operator):
    """Run the public Dyn-HaMR MANO renderer in an isolated Python environment."""

    validate_runtime_bindings = staticmethod(validate_dynhamer_bindings)

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources(cpus=1, gpu_memory_gb=float(parameters.get("gpu_memory_gb", 8.0)))

    @staticmethod
    def validate_configuration(
        *,
        intrinsics_path: str | None = None,
        stream: str | None = None,
        state_key: str = "observation.state",
        camera_pose_key: str = "observation.cam_pose",
        max_frames: int = -1,
        gpu_memory_gb: float = 8.0,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        for value, label in (
            (state_key, "state_key"),
            (camera_pose_key, "camera_pose_key"),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string")
        if intrinsics_path is not None and (
            not isinstance(intrinsics_path, str) or not intrinsics_path.strip()
        ):
            raise ValueError("intrinsics_path must be a non-empty string or null")
        if stream is not None and (not isinstance(stream, str) or not stream.strip()):
            raise ValueError("stream must be a non-empty string or null")
        if type(max_frames) is not int or (max_frames != -1 and max_frames < 1):
            raise ValueError("max_frames must be -1 or a positive integer")
        if not isinstance(gpu_memory_gb, (int, float)) or gpu_memory_gb <= 0:
            raise ValueError("gpu_memory_gb must be positive")
        for factory, label in (
            (media_accessor_factory, "media_accessor_factory"),
            (artifact_store_factory, "artifact_store_factory"),
            (source_stores_factory, "source_stores_factory"),
        ):
            if factory is not None and not callable(factory):
                raise TypeError(f"{label} must be callable or null")

    def __init__(
        self,
        *,
        python_executable: str,
        repository_root: str,
        checkpoint_root: str,
        intrinsics_path: str | None = None,
        stream: str | None = None,
        state_key: str = "observation.state",
        camera_pose_key: str = "observation.cam_pose",
        max_frames: int = -1,
        gpu_memory_gb: float = 8.0,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
        _backend: VisualizationBackend | None = None,
    ) -> None:
        self.validate_runtime_bindings(
            python_executable=python_executable,
            repository_root=repository_root,
            checkpoint_root=checkpoint_root,
        )
        self.validate_configuration(
            intrinsics_path=intrinsics_path,
            stream=stream,
            state_key=state_key,
            camera_pose_key=camera_pose_key,
            max_frames=max_frames,
            gpu_memory_gb=gpu_memory_gb,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
            source_stores_factory=source_stores_factory,
        )
        super().__init__(
            name="mano_visualization",
            properties=OperatorProperties(True, True, True, True),
            resources=StageResources(cpus=1, gpu_memory_gb=float(gpu_memory_gb)),
            fusion_barrier=True,
        )
        self.python_executable = python_executable
        self.repository_root = repository_root
        self.checkpoint_root = checkpoint_root
        self.intrinsics_path = intrinsics_path
        self.stream = stream
        self.state_key = state_key
        self.camera_pose_key = camera_pose_key
        self.max_frames = max_frames
        self._media_accessor_factory = media_accessor_factory
        self._artifact_store_factory = artifact_store_factory
        self._source_stores_factory = source_stores_factory
        self._media_accessor: MediaAccessor | None = None
        self._artifact_store: ArtifactStore | None = None
        self._source_stores: StoreSet | None = None
        self._backend = _backend
        self._infer: VisualizationBackend | None = None

    def runtime_files(self) -> dict[str, Path]:
        source = renderer_source(Path(self.repository_root))
        if not (
            (source / "body_model.py").is_file() or (source / "body_model/__init__.py").is_file()
        ):
            raise ConfigurationError(f"MANO renderer body_model is missing in {source}")
        data = checkpoint_root_path(Path(self.checkpoint_root)) / "data"
        files = {
            "curator/model_worker.py": Path(model_worker.__file__),
            "curator/hand_runtime.py": Path(hand_runtime.__file__),
            "data/mano_mean_params.npz": data / "mano_mean_params.npz",
            "data/mano/MANO_RIGHT.pkl": data / "mano/MANO_RIGHT.pkl",
        }
        for path in (data / "mano").iterdir():
            if path.is_file() and path.suffix in {".pkl", ".npz"}:
                files[f"data/mano/{path.name}"] = path
        for path in source_files(source):
            files[f"renderer/{path.relative_to(source).as_posix()}"] = path
        files.update(mano_worker_source_files())
        return files

    def setup_on_node(self) -> None:
        self.verify_runtime_revision()
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()
        if self._source_stores_factory is not None:
            self._source_stores = self._source_stores_factory()

    def setup(self) -> None:
        self._infer = self._backend or _create_backend(
            self.python_executable, self.repository_root, self.checkpoint_root
        )

    def process_episode(self, episode: Episode) -> None:
        if self._infer is None:
            raise RuntimeError("mano_visualization setup() must run before processing")
        stream = self.stream
        if stream is None:
            candidates = semantic_streams(episode, "main")
            stream = candidates[0] if candidates else next(iter(sorted(episode.media)), None)
        if stream is None or stream not in episode.media:
            raise DataInvariantError("mano_visualization requires one ego video stream")
        np = import_module("numpy")
        try:
            states = np.asarray(episode.fields[self.state_key], dtype=np.float32)
            camera_pose = np.asarray(episode.fields[self.camera_pose_key], dtype=np.float32)
        except KeyError as error:
            raise DataInvariantError(
                f"mano_visualization is missing field {error.args[0]!r}"
            ) from error
        if states.ndim != 2 or states.shape[1] != UNIFIED_DIM or not np.isfinite(states).all():
            raise DataInvariantError(f"{self.state_key} must be a finite (T, 200) array")
        if camera_pose.shape != (len(states), 7) or not np.isfinite(camera_pose).all():
            raise DataInvariantError(f"{self.camera_pose_key} must be a finite (T, 7) array")
        fps = episode.metadata.get("fps")
        if (
            not isinstance(fps, (int, float))
            or isinstance(fps, bool)
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise DataInvariantError("mano_visualization requires finite positive Episode fps")
        if self.max_frames > 0:
            states = states[: self.max_frames]
            camera_pose = camera_pose[: self.max_frames]
        with (
            tempfile.TemporaryDirectory(prefix="recipe-mano-visualization-") as directory,
            ExitStack() as stack,
        ):
            output_dir = Path(directory)
            undistortion = _matching_undistortion_artifact(episode, stream)
            if undistortion is not None:
                video = stack.enter_context(
                    materialize_operator_file(
                        _named_file(undistortion, str(undistortion["video_file"])),
                        self._artifact_store,
                    )
                )
                intrinsic_path = stack.enter_context(
                    materialize_operator_file(
                        _named_file(undistortion, str(undistortion["intrinsics_file"])),
                        self._artifact_store,
                    )
                )
            else:
                if self.intrinsics_path is None:
                    raise DataInvariantError(
                        "mano_visualization requires intrinsics_path or matching "
                        "video_undistortion output"
                    )
                video = stack.enter_context(
                    acquire_video_path(episode, stream, self._media_accessor, source_only=True)
                )
                intrinsic_path = stack.enter_context(
                    materialize_input_file(self.intrinsics_path, self._source_stores)
                )
            intrinsics = _load_intrinsics(intrinsic_path)
            raw = self._infer(video, states, camera_pose, intrinsics, float(fps), output_dir)
            output_files = raw.get("output_files")
            if not isinstance(output_files, Mapping) or not output_files:
                raise RuntimeError("MANO visualization backend returned no output files")
            files = publish_operator_files(output_files, self._artifact_store)
        result = {
            "success": True,
            "sequence_id": episode.episode_uid,
            "num_frames": int(raw["num_frames"]),
            "fps": float(raw["fps"]),
            "right_valid_frames": int(raw["right_valid_frames"]),
            "left_valid_frames": int(raw["left_valid_frames"]),
            "projected_in_frame_ratio": float(raw["projected_in_frame_ratio"]),
            "worker_seconds": float(raw.get("worker_seconds", 0.0)),
        }
        store_operator_result(episode, self.name, result)
        store_operator_artifact(
            episode,
            self.name,
            {
                "stream": stream,
                "source_ref": episode.media[stream].source_ref.to_dict(),
                "files": files,
            },
            artifact_store=self._artifact_store,
        )
        episode.record_passed(self.name, f"frames={result['num_frames']}")


def renderer_source(repository_root: Path) -> Path:
    nested = repository_root / "dyn-hamr"
    return nested if nested.is_dir() else repository_root


def _create_backend(
    python_executable: str, repository_root: str, checkpoint_root: str
) -> VisualizationBackend:
    worker = Path(__file__)

    def infer(
        video: Path,
        states: Any,
        camera_pose: Any,
        intrinsics: tuple[float, float, float, float],
        fps: float,
        output_dir: Path,
    ) -> Mapping[str, Any]:
        np = import_module("numpy")
        inputs = output_dir / "inputs.npz"
        destination = output_dir / "overlay.mp4"
        report_path = output_dir / "visualization_report.json"
        np.savez_compressed(
            inputs,
            states=states,
            camera_pose=camera_pose,
            intrinsics=np.asarray(intrinsics, dtype=np.float64),
            fps=np.asarray(fps, dtype=np.float64),
        )
        command = [
            *model_worker.worker_command(python_executable, worker),
            "--input",
            str(inputs),
            "--video",
            str(video),
            "--output",
            str(destination),
            "--report",
            str(report_path),
            "--repository-root",
            repository_root,
            "--checkpoint-root",
            checkpoint_root,
        ]
        started = time.time()
        with model_runtime_environment(python_executable) as environment:
            completed = subprocess.run(
                command,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout)[-12_000:]
            raise RuntimeError(
                f"public MANO visualization worker failed ({completed.returncode}): {detail}"
            )
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("MANO visualization worker did not produce valid JSON") from error
        if not isinstance(report, dict):
            raise RuntimeError("MANO visualization worker report must be an object")
        _validate_output_video(
            destination,
            expected_frames=int(report["num_frames"]),
            expected_fps=float(report["fps"]),
        )
        report["worker_seconds"] = round(time.time() - started, 1)
        report["output_files"] = {
            "overlay.mp4": destination,
            "visualization_report.json": report_path,
        }
        return report

    return infer


def _validate_output_video(path: Path, *, expected_frames: int, expected_fps: float) -> None:
    frames, _width, _height, fps = prepared_video_info(path)
    if frames != expected_frames:
        raise ValueError(f"Frame mismatch for {path}: {frames} != {expected_frames}")
    if abs(fps - expected_fps) > 0.05:
        raise ValueError(f"FPS mismatch for {path}: {fps} != {expected_fps}")


def _matching_undistortion_artifact(episode: Episode, stream: str) -> Mapping[str, Any] | None:
    artifacts = episode.metadata.get("operator_artifacts", {})
    if not isinstance(artifacts, Mapping):
        return None
    matches = [
        value
        for name, value in artifacts.items()
        if isinstance(name, str)
        and name.rsplit(".", 1)[-1] == "video_undistortion"
        and isinstance(value, Mapping)
        and value.get("stream") == stream
    ]
    if not matches:
        return None
    if len(matches) > 1:
        raise DataInvariantError(f"multiple undistortion artifacts match video stream {stream!r}")
    artifact = matches[0]
    if artifact.get("output_projection", "rectilinear") != "rectilinear":
        raise DataInvariantError(
            "mano_visualization requires rectilinear video_undistortion output"
        )
    if artifact.get("source_ref") != episode.media[stream].source_ref.to_dict():
        raise DataInvariantError("video_undistortion source_ref does not match the ego stream")
    if not isinstance(artifact.get("video_file"), str) or not isinstance(
        artifact.get("intrinsics_file"), str
    ):
        raise DataInvariantError("video_undistortion artifact is missing output descriptors")
    return artifact


def _named_file(artifact: Mapping[str, Any], name: str) -> Mapping[str, object]:
    files = artifact.get("files")
    if not isinstance(files, list):
        raise DataInvariantError("video_undistortion artifact has no files")
    record = next(
        (item for item in files if isinstance(item, Mapping) and item.get("name") == name),
        None,
    )
    if record is None:
        raise DataInvariantError(f"video_undistortion artifact file {name!r} is missing")
    return record


def _load_intrinsics(path: Path) -> tuple[float, float, float, float]:
    text = path.read_text(encoding="utf-8")
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [float(item) for item in text.split()]
    return parse_intrinsics(value)


def _reconstruct_world_joints(
    states: Any, repository_root: Path, checkpoint_root: Path
) -> tuple[Any, Any]:
    np = import_module("numpy")
    torch = import_module("torch")
    source = renderer_source(repository_root)
    if not source.is_dir():
        raise FileNotFoundError(repository_root)
    sys.path.insert(0, str(source))
    from body_model import MANO, run_mano  # type: ignore[import-not-found]

    translation, root_orient, pose_body, betas, present = decode_mano_states(states)
    frame_count = states.shape[0]
    chunk_frames = 32
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MANO(
        batch_size=2 * chunk_frames,
        pose2rot=True,
        model_path=str(checkpoint_root / "data" / "mano"),
        gender="neutral",
        num_hand_joints=15,
        mean_params=str(checkpoint_root / "data" / "mano_mean_params.npz"),
        create_body_pose=False,
    ).to(device)

    def tensor(value: Any) -> Any:
        return torch.tensor(value, dtype=torch.float32, device=device)

    hand_betas = tensor(representative_betas(betas, present))
    chunks = []
    with torch.no_grad():
        for start in range(0, frame_count, chunk_frames):
            end = min(start + chunk_frames, frame_count)
            indices = list(range(start, end))
            if len(indices) == 1:
                indices.insert(0, max(0, start - 1))
            is_right = np.ones((2, len(indices)), dtype=np.float32)
            is_right[1] = 0.0
            result = run_mano(
                model,
                tensor(translation[:, indices]),
                tensor(root_orient[:, indices]),
                tensor(pose_body[:, indices]),
                tensor(is_right),
                betas=hand_betas,
            )
            chunks.append(result["joints"].detach().cpu().numpy()[:, -(end - start) :])
    return np.concatenate(chunks, axis=1), present


def _draw_overlay(
    source_video: Path,
    destination: Path,
    joints_camera: Any,
    present: Any,
    intrinsics: tuple[float, float, float, float],
    fps: float,
    start_frame: int = 0,
) -> dict[str, Any]:
    cv2 = import_module("cv2")
    np = import_module("numpy")
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open input video: {source_video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0 or start_frame < 0:
        capture.release()
        raise ValueError("Input video has invalid fps or dimensions")
    temporary = destination.with_name(f".{destination.stem}.mp4v.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open visualization writer: {temporary}")
    in_frame_joints = positive_depth_joints = written = 0
    try:
        frame_index = 0
        while True:
            decoded, frame = capture.read()
            if not decoded:
                break
            offset = frame_index - start_frame
            for hand_index in range(2):
                if not 0 <= offset < joints_camera.shape[1] or not present[hand_index, offset]:
                    continue
                pixels, positive = project_points(joints_camera[hand_index, offset], intrinsics)
                inside = (
                    positive
                    & (pixels[:, 0] >= 0)
                    & (pixels[:, 0] < width)
                    & (pixels[:, 1] >= 0)
                    & (pixels[:, 1] < height)
                )
                positive_depth_joints += int(np.count_nonzero(positive))
                in_frame_joints += int(np.count_nonzero(inside))
                draw_hand_keypoints(frame, pixels, inside, is_right=hand_index == 0)
            writer.write(frame)
            written += 1
            frame_index += 1
    finally:
        capture.release()
        writer.release()
    if written < start_frame + joints_camera.shape[1]:
        temporary.unlink(missing_ok=True)
        raise ValueError("Input video ended before the MANO result interval")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for H.264 visualization output")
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
            "20",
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
        raise RuntimeError(f"ffmpeg failed ({completed.returncode}): {completed.stderr}")
    return {
        "num_frames": written,
        "fps": fps,
        "width": width,
        "height": height,
        "positive_depth_joints": positive_depth_joints,
        "in_frame_joints": in_frame_joints,
        "projected_in_frame_ratio": (
            float(in_frame_joints / positive_depth_joints) if positive_depth_joints else 0.0
        ),
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    np = import_module("numpy")
    with np.load(args.input, allow_pickle=False) as payload:
        state_key = "observation.state" if "observation.state" in payload else "states"
        camera_key = "observation.cam_pose" if "observation.cam_pose" in payload else "camera_pose"
        states = np.asarray(payload[state_key], dtype=np.float32)
        camera_pose = np.asarray(payload[camera_key], dtype=np.float32)
        hand_valid = (
            np.asarray(payload["observation.hand_valid"])
            if "observation.hand_valid" in payload
            else None
        )
        intrinsics = parse_intrinsics(payload["intrinsics"])
        fps = float(payload["fps"])
    joints_world, present = _reconstruct_world_joints(
        states,
        Path(args.repository_root).resolve(),
        checkpoint_root_path(Path(args.checkpoint_root)),
    )
    if hand_valid is not None:
        if hand_valid.shape != (len(states), 2) or not np.isfinite(hand_valid).all():
            raise ValueError("observation.hand_valid must have finite shape (T, 2)")
        present = present & (hand_valid.T > 0)
    joints_camera = world_joints_to_camera(joints_world, camera_pose)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metrics = _draw_overlay(
        Path(args.video),
        destination,
        joints_camera,
        present,
        intrinsics,
        fps,
        start_frame=getattr(args, "start_frame", 0),
    )
    report = {
        **metrics,
        "right_valid_frames": int(np.count_nonzero(present[0])),
        "left_valid_frames": int(np.count_nonzero(present[1])),
        "intrinsics": list(intrinsics),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    return parser


if __name__ == "__main__":
    print(json.dumps(run_worker(_parser().parse_args()), ensure_ascii=False), flush=True)
