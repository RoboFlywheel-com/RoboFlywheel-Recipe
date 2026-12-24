"""Offline model adapter and bounded, owner-preserving video inference."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib import import_module
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from recipe.common.core.contracts import canonical_bytes
from recipe.deployment.track4world import Track4WorldRuntime
from recipe.training.trace_geometry import DenseOutput, compute_grid_traces


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            hasher.update(block)
    return hasher.hexdigest()


def model_asset_identity(runtime: Track4WorldRuntime) -> dict[str, str]:
    """Hash preprovisioned assets without importing Torch or downloading anything."""
    root = Path(runtime.repository_root)
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in {".py", ".json", ".yaml", ".yml", ".toml"}
        and not {".git", "__pycache__", "checkpoints", ".venv"}.intersection(
            p.relative_to(root).parts
        )
    )
    if not files or not (root / "track4world/config/eval/v1.json").is_file():
        raise ValueError("Track4World source/config is missing")
    snapshot = Path(runtime.hf_home) / "hub/models--depth-anything--DA3NESTED-GIANT-LARGE-1.1"
    revision = runtime.identity["da3_revision"]
    if (snapshot / "refs/main").read_text().strip() != revision:
        raise ValueError("offline DA3 main must resolve to the frozen revision")
    snapshot = snapshot / "snapshots" / revision
    identity = {
        k: runtime.identity[k] for k in ("source_commit", "checkpoint_revision", "da3_revision")
    }
    identity["source_sha256"] = hashlib.sha256(
        canonical_bytes([[str(p.relative_to(root)), sha256_file(p)] for p in files])
    ).hexdigest()
    for key, path in {
        "weights_sha256": Path(runtime.checkpoint_path),
        "da3_config_sha256": snapshot / "config.json",
        "da3_weights_sha256": snapshot / "model.safetensors",
        "convnext_weights_sha256": Path(runtime.torch_home)
        / "hub/checkpoints/convnext_tiny-983f1562.pth",
    }.items():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing Track4World asset: {path}")
        identity[key] = sha256_file(path)
    return identity


class Track4WorldBackend:
    """One model per GPU actor; all runtime bindings arrive explicitly from Deployment."""

    def __init__(self, runtime: Track4WorldRuntime) -> None:
        if model_asset_identity(runtime) != dict(runtime.identity):
            raise ValueError("Track4World worker assets differ from frozen identity")
        # Upstream libraries consume process configuration at import time. This is
        # worker bootstrap, before model imports, rather than business-layer discovery.
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HOME=runtime.hf_home,
            HF_HUB_CACHE=str(Path(runtime.hf_home) / "hub"),
            HUGGINGFACE_HUB_CACHE=str(Path(runtime.hf_home) / "hub"),
            TORCH_HOME=runtime.torch_home,
        )
        root = Path(runtime.repository_root)
        sys.path[:0] = [str(root), str(root / "track4world/nets/external")]
        torch = import_module("torch")
        if not torch.cuda.is_available():
            raise ValueError("Track4World requires an available CUDA GPU")
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        config = json.loads((root / "track4world/config/eval/v1.json").read_text())
        model = import_module("track4world.nets.model").Track4World(
            **config["model"], seqlen=16, use_3d=True, use_model="depthanythingv3"
        )
        model.load_pretrained_with_remap(
            torch.load(runtime.checkpoint_path, map_location="cpu", weights_only=True)
        )
        self.model, self.torch = model.cuda().eval(), torch
        self.model.use_metric_scale = True

    def infer_chunk(self, frames: list[np.ndarray]) -> DenseOutput:
        cv2 = import_module("cv2")
        h, w = frames[0].shape[:2]
        scale = min(640 / h, 640 / w)
        height, width = int(h * scale) // 64 * 64, int(w * scale) // 64 * 64
        if min(height, width) < 64:
            raise ValueError("Track4World input is too small at working resolution")
        resized = np.stack(
            [cv2.resize(f, (width, height), interpolation=cv2.INTER_LINEAR) for f in frames]
        )
        torch = self.torch
        tensor = torch.from_numpy(resized).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            output = self.model.infer_pair(
                tensor, iters=4, sw=None, is_training=False, tracking3d=True, force_projection=True
            )
        glob, maps = output[:2]

        def cpu(value: Any) -> np.ndarray:
            return value.to(torch.float32).cpu().numpy()

        return DenseOutput(
            cpu(maps["flow_2d"][0]),
            cpu(maps["visconf_maps_e"][0]),
            cpu(glob["points"][0]),
            np.empty(0, np.float32),
            cpu(glob["camera_poses"]),
            cpu(glob["intrinsics"][0]),
            (height, width),
            (width / w, height / h),
        )

    def traces(self, video: Path) -> Iterator[tuple[int, float, dict[str, Any]]]:
        import av

        with av.open(str(video)) as container:

            def frames() -> Iterator[tuple[float, np.ndarray]]:
                previous = float("-inf")
                shape = None
                for frame in container.decode(video=0):
                    if frame.time is None or not math.isfinite(frame.time) or frame.time < previous:
                        raise ValueError("video frame timestamps are absent or nonmonotonic")
                    previous = frame.time
                    rgb = frame.to_ndarray(format="rgb24")
                    if shape is not None and shape != rgb.shape:
                        raise ValueError("video dimensions changed within an Episode")
                    shape = rgb.shape
                    yield frame.time, rgb

            yield from stream_traces(frames(), self.infer_chunk)


@dataclass
class DenseFrame:
    index: int
    timestamp: float
    points: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    flow: np.ndarray | None
    confidence: np.ndarray | None


def owned_frames(
    frames: Iterable[tuple[float, np.ndarray]], infer: Callable[[list[np.ndarray]], DenseOutput]
) -> Iterator[DenseFrame]:
    source = iter(frames)
    buffer = list(islice(source, 49))
    if len(buffer) < 2:
        raise ValueError("Track4World needs at least two video frames")
    start = 0
    align = np.eye(4, dtype=np.float32)
    previous_pose = None
    while True:
        last = len(buffer) <= 48
        chunk = buffer[:48]
        dense = infer([rgb for _, rgb in chunk])
        count = len(chunk)
        if len(dense.points) != count or len(dense.flow_2d) != count - 1:
            raise ValueError("Track4World dense frame count differs")
        if previous_pose is not None:
            align = align @ previous_pose @ np.linalg.inv(dense.camera_poses[0])
        previous_pose = None if last else dense.camera_poses[32].copy()
        low, high = (0 if start == 0 else 8), (count if last else count - 8)
        for i in range(low, high):
            yield DenseFrame(
                start + i,
                chunk[i][0],
                dense.points[i].copy(),
                align @ dense.camera_poses[i],
                dense.intrinsics[i].copy(),
                None if i == count - 1 else dense.flow_2d[i].copy(),
                None if i == count - 1 else dense.visconf[i].copy(),
            )
        del dense, chunk
        if last:
            break
        buffer = buffer[32:]
        buffer.extend(islice(source, 49 - len(buffer)))
        start += 32


class _FrameValues:
    def __init__(self, frames: deque[DenseFrame], field: str) -> None:
        self.frames, self.field = frames, field
        self.shape = (len(frames), *frames[0].points.shape)

    def __getitem__(self, index: int) -> Any:
        return getattr(self.frames[index], self.field)


def stream_traces(
    frames: Iterable[tuple[float, np.ndarray]], infer: Callable[[list[np.ndarray]], DenseOutput]
) -> Iterator[tuple[int, float, dict[str, Any]]]:
    ring: deque[DenseFrame] = deque()

    def emit() -> tuple[int, float, dict[str, Any]]:
        dense = SimpleNamespace(
            **{
                name: _FrameValues(ring, field)
                for name, field in (
                    ("points", "points"),
                    ("flow_2d", "flow"),
                    ("visconf", "confidence"),
                    ("camera_poses", "pose"),
                    ("intrinsics", "intrinsics"),
                )
            }
        )
        uvz, valid, anchor, anchor_valid = compute_grid_traces(
            dense, compensate=True, first_only=True
        )
        first = ring.popleft()
        return (
            first.index,
            first.timestamp,
            {
                "uvz": uvz[0],
                "valid": valid[0],
                "anchor_uvz": anchor[0],
                "anchor_valid": anchor_valid[0],
                "cls": np.full(256, -1, np.int8),
                "instance": np.full(256, -1, np.int16),
            },
        )

    for frame in owned_frames(frames, infer):
        ring.append(frame)
        if len(ring) == 51:
            yield emit()
    while ring:
        yield emit()
