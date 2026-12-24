"""Fixed-grid geometry from jinran_dev e12fa94; float32 and overlap ownership are contractual."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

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


def stitch_dense_chunks(
    chunks: list[tuple[int, DenseOutput]], *, frame_count: int, overlap: int
) -> DenseOutput:
    """Select overlap owners and align each chunk's local camera poses to the first chunk."""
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
    centers = (np.arange(_GRID, dtype=np.float32) + 0.5) / _GRID
    rows, columns = np.meshgrid(centers, centers, indexing="ij")
    return np.stack((columns.ravel(), rows.ravel()), axis=-1)


def _bilinear(field: np.ndarray, xy: np.ndarray) -> np.ndarray:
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
    dense: Any, *, compensate: bool, first_only: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return h=1..50 UVZ/valid plus separate h=0 anchors for a 16×16 grid."""
    flow = dense.flow_2d
    confidence = dense.visconf
    points = dense.points
    poses = dense.camera_poses
    intrinsics = dense.intrinsics
    frame_count, height, width = points.shape[:3]
    result_count = 1 if first_only else frame_count
    grid = _grid_points()
    seed = grid * np.array([width, height], dtype=np.float32)
    uvz = np.zeros((result_count, _GRID**2, _HORIZON, 3), dtype=np.float32)
    valid = np.zeros((result_count, _GRID**2, _HORIZON), dtype=np.uint8)
    anchors = np.zeros((result_count, _GRID**2, 3), dtype=np.float32)
    anchor_valid = np.zeros((result_count, _GRID**2), dtype=np.uint8)

    for start in range(result_count):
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
