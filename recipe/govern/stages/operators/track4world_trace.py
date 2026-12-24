"""Track4World grid traces for one Episode video stream."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, DataInvariantError, EpisodeDataError
from recipe.common.core.operator import (
    Operator,
    OperatorProperties,
    store_operator_artifact,
    store_operator_result,
)
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.media import MediaAccessor
from recipe.common.media._artifacts import publish_operator_files
from recipe.common.model_assets.preinstalled import PreinstalledRuntime, source_files
from recipe.common.storage import ArtifactStore
from recipe.common.utils.filesystem import sha256_file
from recipe.govern.stages.operators._dataset_semantics import semantic_streams
from recipe.govern.stages.operators._video import load_media_dependencies, open_video_capture

if TYPE_CHECKING:
    import numpy as np


@component(
    name="track4world_trace",
    kind=ComponentKind.OPERATOR,
    inject=("_model_paths", "media_accessor_factory", "artifact_store_factory"),
)
class Track4WorldTraceOperator(PreinstalledRuntime, Operator):
    """Publish a trace video, data archive, and metadata for one native stream."""

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources(cpus=1, gpus=1)

    @staticmethod
    def validate_runtime_bindings(*, _model_paths: tuple[str, str] | None = None) -> None:
        if _model_paths is None:
            raise ConfigurationError(
                "track4world_trace requires EC_TRACK4WORLD_REPO and EC_TRACK4WORLD_WEIGHTS"
            )
        if not isinstance(_model_paths, tuple) or len(_model_paths) != 2:
            raise ValueError("Track4World model paths must be a repository/checkpoint pair")
        for value, name in zip(_model_paths, ("repository_root", "checkpoint_path"), strict=True):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty path")

    @staticmethod
    def validate_configuration(
        *,
        stream: str | None = None,
        compensate: bool = True,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        _backend_factory: Callable[[Path, Path], Any] | None = None,
    ) -> None:
        if stream is not None and (not isinstance(stream, str) or not stream.strip()):
            raise ValueError("stream must be a non-empty string or null")
        if not isinstance(compensate, bool):
            raise TypeError("compensate must be a boolean")
        for factory, name in (
            (media_accessor_factory, "media_accessor_factory"),
            (artifact_store_factory, "artifact_store_factory"),
            (_backend_factory, "_backend_factory"),
        ):
            if factory is not None and not callable(factory):
                raise TypeError(f"{name} must be callable or null")

    def __init__(
        self,
        *,
        _model_paths: tuple[str, str] | None = None,
        stream: str | None = None,
        compensate: bool = True,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        _backend_factory: Callable[[Path, Path], Any] | None = None,
    ) -> None:
        self.validate_runtime_bindings(_model_paths=_model_paths)
        self.validate_configuration(
            stream=stream,
            compensate=compensate,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
            _backend_factory=_backend_factory,
        )
        super().__init__(
            name="track4world_trace",
            properties=OperatorProperties(True, True, True, True),
            resources=StageResources(cpus=1, gpus=1),
            fusion_barrier=True,
        )
        assert _model_paths is not None
        self.repository_root = Path(_model_paths[0])
        self.checkpoint_path = Path(_model_paths[1])
        self.stream = stream
        self.compensate = compensate
        self._media_accessor_factory = media_accessor_factory
        self._artifact_store_factory = artifact_store_factory
        self._backend_factory = _backend_factory
        self._media_accessor: MediaAccessor | None = None
        self._artifact_store: ArtifactStore | None = None
        self._infer: Callable[[Any], Any] | None = None
        self._model_digests: dict[str, str] | None = None

    def runtime_files(self) -> dict[str, Path]:
        model = track4world_model_files(self.repository_root, self.checkpoint_path)
        files = {f"model/{name}": path for name, path in model.items()}
        model_paths = set(model.values())
        for path in source_files(self.repository_root):
            if path not in model_paths:
                files[f"checkout/{path.relative_to(self.repository_root).as_posix()}"] = path
        files["curator/track4world_trace.py"] = Path(__file__)
        return files

    def runtime_file_digests(self) -> dict[str, str]:
        digests = super().runtime_file_digests()
        self._model_digests = {
            name.removeprefix("model/"): value
            for name, value in digests.items()
            if name.startswith("model/")
        }
        return digests

    def setup_on_node(self) -> None:
        self.verify_runtime_revision()
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()

    def setup(self) -> None:
        if self._artifact_store is None:
            raise ConfigurationError("track4world_trace requires artifact storage")
        if self._backend_factory is not None:
            self._infer = self._backend_factory(self.repository_root, self.checkpoint_path)
        else:
            self._infer = Track4WorldBackend(
                self.repository_root, self.checkpoint_path, verified_digests=self._model_digests
            )

    def process_episode(self, episode: Episode) -> None:
        if self._infer is None or self._artifact_store is None:
            raise RuntimeError("track4world_trace setup() must run before processing")
        cv2, np = load_media_dependencies()
        stream = self.stream
        if stream is None:
            streams = semantic_streams(episode, "main")
            stream = streams[0] if streams else next(iter(sorted(episode.media)), None)
        if stream is None or stream not in episode.media:
            raise EpisodeDataError(
                f"episode {episode.episode_uid} has no Track4World video stream {stream!r}"
            )
        try:
            with open_video_capture(
                episode, stream, self._media_accessor, source_only=True
            ) as capture:
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if not math.isfinite(fps) or fps <= 0:
                    raise EpisodeDataError(f"episode {episode.episode_uid} video FPS is invalid")
                frames = []
                # shortcut: dense fields stay in memory; stream chunks for long videos.
                while True:
                    decoded, frame = capture.read()
                    if not decoded:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        except DataInvariantError as error:
            raise EpisodeDataError(str(error)) from error
        if len(frames) < 2:
            raise EpisodeDataError(
                f"episode {episode.episode_uid} needs at least two decoded video frames"
            )
        if episode.ref.frame_count is not None and len(frames) != episode.ref.frame_count:
            raise EpisodeDataError(
                f"episode {episode.episode_uid} decoded {len(frames)} frames, "
                f"expected {episode.ref.frame_count}"
            )
        frame_array = np.stack(frames)
        dense = self._infer(frame_array)
        uvz, valid, anchor_uvz, anchor_valid = compute_grid_traces(
            dense, compensate=self.compensate
        )
        if len(uvz) != len(frames):
            raise RuntimeError("Track4World returned a different number of frames")
        valid_rates = {
            "step1": round(float(valid[:, :, 0].mean()), 3),
            "mid": round(float(valid[:, :, valid.shape[-1] // 2].mean()), 3),
            "last_step": round(float(valid[:, :, -1].mean()), 3),
            "overall": round(float(valid.mean()), 3),
        }
        depths = uvz[..., 2][valid > 0]
        z_range = (
            [round(float(depths.min()), 3), round(float(depths.max()), 3)] if depths.size else []
        )
        model_identity = getattr(self._infer, "model_identity", {})
        metadata = {
            "pipeline_version": "official-v1.0",
            "source": "track4world",
            "source_ref": episode.media[stream].source_ref.to_dict(),
            "stream": stream,
            "geometry": {"convention": "direct_resize", "size": [448, 448]},
            "grid": {"rows": 16, "cols": 16, "order": "row_major", "offset": "cell_center"},
            "horizon": 50,
            "horizon_index": "uvz[0] is h=1; anchor_uvz is h=0",
            "frame_of_reference": (
                "current_frame_camera_compensated"
                if self.compensate
                else "static_camera_no_compensation"
            ),
            "uv_may_exceed_bounds": True,
            "z_unit": "meter",
            "z_range_m_config": [0.1, 3.0],
            "z_range_m_observed": z_range,
            "num_frames": len(frames),
            "fps": fps,
            "valid_rates": valid_rates,
            "models": {"track4world": model_identity},
            "outputs": {"trace_video": "trace.mp4", "trace_data": "trace.npz"},
        }
        with tempfile.TemporaryDirectory(prefix="recipe-track4world-") as temporary:
            directory = Path(temporary)
            video_path = directory / "trace.mp4"
            archive_path = directory / "trace.npz"
            meta_path = directory / "trace_meta.json"
            _write_trace_video(cv2, np, frames, uvz, valid, fps, video_path)
            np.savez_compressed(
                archive_path,
                uvz=uvz,
                valid=valid,
                anchor_uvz=anchor_uvz,
                anchor_valid=anchor_valid,
            )
            meta_path.write_text(
                json.dumps(metadata, sort_keys=True, ensure_ascii=False, allow_nan=False),
                encoding="utf-8",
            )
            files = publish_operator_files(
                {"trace.mp4": video_path, "trace.npz": archive_path, "trace_meta.json": meta_path},
                self._artifact_store,
            )
        store_operator_result(
            episode,
            self.name,
            {
                "success": True,
                "stream": stream,
                "num_frames": len(frames),
                "valid_rates": valid_rates,
                "anchor_valid_rate": round(float(anchor_valid.mean()), 3),
                "z_range_m": z_range,
            },
        )
        store_operator_artifact(
            episode,
            self.name,
            {"stream": stream, "source_ref": metadata["source_ref"], "files": files},
            artifact_store=self._artifact_store,
        )


def _write_trace_video(
    cv2: Any, np: Any, frames: list[Any], uvz: Any, valid: Any, fps: float, path: Path
) -> None:
    """Render the source QC style: translucent cyan traces and red h=1 dots."""
    size = 448
    stride = 3
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / stride), (size, size)
    )
    if not writer.isOpened():
        raise RuntimeError("cannot open Track4World trace video writer")
    try:
        for index in range(0, len(frames), stride):
            image = cv2.resize(frames[index], (size, size), interpolation=cv2.INTER_AREA)
            overlay = image.copy()
            starts = []
            for point, mask in zip(uvz[index], valid[index], strict=True):
                selected = point[mask > 0, :2]
                if not len(selected):
                    continue
                pixels = np.rint(selected * size).astype(np.int32)
                starts.append(pixels[0])
                if len(pixels) > 1:
                    cv2.polylines(overlay, [pixels], False, (0, 220, 255), 1, cv2.LINE_AA)
            if starts:
                image = cv2.addWeighted(overlay, 120 / 255, image, 1 - 120 / 255, 0)
                for x, y in starts:
                    cv2.circle(image, (int(x), int(y)), 1, (255, 60, 60), -1, cv2.LINE_AA)
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


_GRID = 16
_HORIZON = 50
_Z_RANGE = (0.1, 3.0)
_VISCONF_THRESHOLD = 0.5


@dataclass(frozen=True, slots=True)
class DenseOutput:
    flow_2d: np.ndarray
    visconf: np.ndarray
    points: np.ndarray
    depth: np.ndarray
    camera_poses: np.ndarray
    intrinsics: np.ndarray
    hw: tuple[int, int]
    scale: tuple[float, float]


class Track4WorldBackend:
    """Use a preinstalled public Track4World checkout and an explicit local checkpoint."""

    def __init__(
        self,
        repository_root: Path,
        checkpoint_path: Path,
        *,
        verified_digests: Mapping[str, str] | None = None,
    ) -> None:
        files = track4world_model_files(repository_root, checkpoint_path)
        try:
            torch = import_module("torch")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "Track4World requires a preinstalled CUDA PyTorch runtime"
            ) from error
        if not torch.cuda.is_available():
            raise ConfigurationError("Track4World requires an available CUDA GPU")
        root = str(repository_root.resolve())
        external = str(repository_root / "track4world/nets/external")
        for path in (root, external):
            if Path(path).is_dir() and path not in sys.path:
                sys.path.insert(0, path)
        try:
            model_class = import_module("track4world.nets.model").Track4World
        except (ModuleNotFoundError, AttributeError) as error:
            raise ConfigurationError(
                "preinstalled Track4World model dependencies are unavailable"
            ) from error
        config = json.loads(files["config"].read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
            raise ConfigurationError("Track4World model config must contain a model object")
        model = model_class(**config["model"], seqlen=16, use_3d=True, use_model="depthanythingv3")
        weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_pretrained_with_remap(weights)
        self._model = model.cuda().eval()
        self._model.use_metric_scale = True
        self._torch = torch
        if verified_digests is None:
            verified_digests = {name: sha256_file(path) for name, path in files.items()}
        self.model_identity = {"source": "TencentARC/Track4World"}
        self.model_identity.update(
            {f"{name}_sha256": value for name, value in verified_digests.items()}
        )

    def __call__(self, frames: np.ndarray) -> DenseOutput:
        import numpy as np

        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError("Track4World frames must be RGB uint8 [T,H,W,3]")
        count, source_height, source_width = frames.shape[:3]
        if count < 2:
            raise ValueError("Track4World needs at least two frames")
        scale = min(640 / source_height, 640 / source_width)
        height = int(source_height * scale) // 64 * 64
        width = int(source_width * scale) // 64 * 64
        if height < 64 or width < 64:
            raise ValueError("Track4World input is too small at its working resolution")
        cv2 = import_module("cv2")
        chunks: list[tuple[int, DenseOutput]] = []
        chunk_size, overlap = 48, 16
        for start in range(0, count, chunk_size - overlap):
            end = min(start + chunk_size, count)
            resized = np.stack(
                [
                    cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                    for frame in frames[start:end]
                ]
            )
            tensor = self._torch.from_numpy(resized).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()
            with (
                self._torch.inference_mode(),
                self._torch.autocast(device_type="cuda", dtype=self._torch.float16),
            ):
                output = self._model.infer_pair(
                    tensor,
                    iters=4,
                    sw=None,
                    is_training=False,
                    tracking3d=True,
                    force_projection=True,
                )
            glob, maps = output[0], output[1]

            def cpu(value: Any) -> np.ndarray:
                return value.to(self._torch.float32).cpu().numpy()

            chunks.append(
                (
                    start,
                    DenseOutput(
                        flow_2d=cpu(maps["flow_2d"][0]),
                        visconf=cpu(maps["visconf_maps_e"][0]),
                        points=cpu(glob["points"][0]),
                        depth=cpu(glob["depth"][0]),
                        camera_poses=cpu(glob["camera_poses"]),
                        intrinsics=cpu(glob["intrinsics"][0]),
                        hw=(height, width),
                        scale=(width / source_width, height / source_height),
                    ),
                )
            )
            del tensor, output, glob, maps
            if end == count:
                break
        if len(chunks) == 1:
            return chunks[0][1]
        return stitch_dense_chunks(chunks, frame_count=count, overlap=overlap)


def track4world_model_files(repository_root: Path, checkpoint_path: Path) -> dict[str, Path]:
    config = repository_root / "track4world/config/eval/v1.json"
    if not config.is_file():
        raise ConfigurationError(
            "Track4World repository must contain track4world/config/eval/v1.json"
        )
    if not checkpoint_path.is_file():
        raise ConfigurationError("Track4World checkpoint does not exist")
    return {
        "config": config,
        "blocks": repository_root / "track4world/nets/blocks.py",
        "weights": checkpoint_path,
        **_offline_model_files(os.environ),
    }


def _offline_model_files(environment: Mapping[str, str]) -> dict[str, Path]:
    if environment.get("HF_HUB_OFFLINE") != "1":
        raise ConfigurationError("Track4World requires HF_HUB_OFFLINE=1 on the worker")
    for name in ("HF_HOME", "TORCH_HOME"):
        if not environment.get(name):
            raise ConfigurationError(f"Track4World requires {name} on the worker")
    try:
        snapshot_download = import_module("huggingface_hub").snapshot_download
    except ModuleNotFoundError as error:
        if error.name != "huggingface_hub":
            raise
        raise ConfigurationError(
            "Track4World requires huggingface-hub even for offline snapshots. "
            "Install 'huggingface-hub>=0.26,<2' on the driver and workers."
        ) from error
    try:
        snapshot = Path(
            snapshot_download(
                repo_id="depth-anything/DA3NESTED-GIANT-LARGE-1.1", local_files_only=True
            )
        )
    except Exception as error:
        raise ConfigurationError(
            "Track4World requires a locally cached DA3NESTED-GIANT-LARGE-1.1 snapshot"
        ) from error
    config = snapshot / "config.json"
    weights = snapshot / "model.safetensors"
    convnext = Path(environment["TORCH_HOME"]) / "hub/checkpoints/convnext_tiny-983f1562.pth"
    for path in (config, weights, convnext):
        if not path.is_file() or path.stat().st_size == 0:
            raise ConfigurationError(f"Track4World requires preprovisioned model asset: {path}")
    return {"da3_config": config, "da3_weights": weights, "convnext_weights": convnext}


def stitch_dense_chunks(
    chunks: list[tuple[int, DenseOutput]], *, frame_count: int, overlap: int
) -> DenseOutput:
    """Select overlap owners and align each chunk's local camera poses to the first chunk."""
    import numpy as np

    first = chunks[0][1]
    points = np.empty((frame_count, *first.points.shape[1:]), dtype=np.float32)
    depth = np.empty((frame_count, *first.depth.shape[1:]), dtype=np.float32)
    flow = np.empty((frame_count - 1, *first.flow_2d.shape[1:]), dtype=np.float32)
    confidence = np.empty_like(flow)
    poses = np.empty((frame_count, 4, 4), dtype=np.float32)
    intrinsics = np.empty((frame_count, 3, 3), dtype=np.float32)
    owner = np.zeros(frame_count, dtype=np.int32)
    for index, (start, data) in enumerate(chunks):
        low = 0 if index == 0 else start + overlap // 2
        high = frame_count if index == len(chunks) - 1 else start + len(data.points) - overlap // 2
        owner[low:high] = index
    aligns = [np.eye(4, dtype=np.float32)]
    for index in range(1, len(chunks)):
        start = chunks[index][0]
        previous_start, previous = chunks[index - 1]
        previous_pose = aligns[index - 1] @ previous.camera_poses[start - previous_start]
        aligns.append(previous_pose @ np.linalg.inv(chunks[index][1].camera_poses[0]))
    for frame in range(frame_count):
        index = owner[frame]
        start, data = chunks[index]
        local = frame - start
        points[frame] = data.points[local]
        depth[frame] = data.depth[local]
        poses[frame] = aligns[index] @ data.camera_poses[local]
        intrinsics[frame] = data.intrinsics[local]
        if frame < frame_count - 1:
            flow[frame] = data.flow_2d[local]
            confidence[frame] = data.visconf[local]
    return DenseOutput(flow, confidence, points, depth, poses, intrinsics, first.hw, first.scale)


def _grid_points() -> np.ndarray:
    import numpy as np

    centers = (np.arange(_GRID, dtype=np.float32) + 0.5) / _GRID
    rows, columns = np.meshgrid(centers, centers, indexing="ij")
    return np.stack((columns.ravel(), rows.ravel()), axis=-1)


def _bilinear(field: np.ndarray, xy: np.ndarray) -> np.ndarray:
    import numpy as np

    channels, height, width = field.shape
    x, y = xy[:, 0], xy[:, 1]
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0)[:, None], (y - y0)[:, None]
    image = field.transpose(1, 2, 0)
    values = (
        image[y0, x0] * (1 - dx) * (1 - dy)
        + image[y0, x1] * dx * (1 - dy)
        + image[y1, x0] * (1 - dx) * dy
        + image[y1, x1] * dx * dy
    )
    values[~inside] = np.nan
    return values.astype(np.float32)


def compute_grid_traces(
    dense: Any, *, compensate: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return h=1..50 UVZ/valid plus separate h=0 anchors for a 16×16 grid."""
    import numpy as np

    flow = dense.flow_2d
    confidence = dense.visconf
    points = dense.points
    poses = dense.camera_poses
    intrinsics = dense.intrinsics
    frame_count, height, width = points.shape[:3]
    grid = _grid_points()
    seed = grid * np.array([width, height], dtype=np.float32)
    uvz = np.zeros((frame_count, _GRID**2, _HORIZON, 3), dtype=np.float32)
    valid = np.zeros((frame_count, _GRID**2, _HORIZON), dtype=np.uint8)
    anchors = np.zeros((frame_count, _GRID**2, 3), dtype=np.float32)
    anchor_valid = np.zeros((frame_count, _GRID**2), dtype=np.uint8)

    for start in range(frame_count):
        origin = _bilinear(points[start].transpose(2, 0, 1), seed)
        depth = origin[:, 2]
        anchors[start, :, :2] = grid
        anchors[start, :, 2] = np.nan_to_num(depth)
        anchor_valid[start] = (
            np.isfinite(depth) & (depth >= _Z_RANGE[0]) & (depth <= _Z_RANGE[1])
        ).astype(np.uint8)

        camera_to_start = np.linalg.inv(poses[start]) if compensate else None
        current = seed.copy()
        alive = np.ones(_GRID**2, dtype=bool)
        for step in range(1, min(_HORIZON, frame_count - start - 1) + 1):
            index = start + step - 1
            visible = _bilinear(confidence[index], current)
            next_pixels = _bilinear(flow[index], current)
            in_bounds = (
                np.isfinite(next_pixels).all(axis=1)
                & (next_pixels[:, 0] >= 0)
                & (next_pixels[:, 0] <= width - 1)
                & (next_pixels[:, 1] >= 0)
                & (next_pixels[:, 1] <= height - 1)
            )
            alive &= (
                np.isfinite(visible).all(axis=1)
                & (visible[:, 0] * visible[:, 1] > _VISCONF_THRESHOLD)
                & in_bounds
            )
            current = np.where(alive[:, None], next_pixels, current)
            if not alive.any():
                break
            sample = _bilinear(points[start + step].transpose(2, 0, 1), current)
            if compensate:
                assert camera_to_start is not None
                homogeneous = np.concatenate(
                    (sample, np.ones((_GRID**2, 1), dtype=np.float32)), axis=1
                )
                projected = (homogeneous @ (camera_to_start @ poses[start + step]).T)[:, :3]
                z = projected[:, 2]
                uvw = projected @ intrinsics[start].T
                uv = uvw[:, :2] / np.where(abs(z[:, None]) < 1e-6, np.nan, z[:, None])
            else:
                z = sample[:, 2]
                uv = current / np.array([width, height], dtype=np.float32)
            good = (
                alive
                & np.isfinite(sample).all(axis=1)
                & np.isfinite(uv).all(axis=1)
                & (z >= _Z_RANGE[0])
                & (z <= _Z_RANGE[1])
            )
            uvz[start, good, step - 1, :2] = uv[good]
            uvz[start, good, step - 1, 2] = z[good]
            valid[start, good, step - 1] = 1
    return uvz, valid, anchors, anchor_valid
