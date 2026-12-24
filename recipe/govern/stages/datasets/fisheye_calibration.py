"""Estimate one SEUCM camera from several videos of the same Dataset stream."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

from recipe.common.core import DataInvariantError, DatasetTask
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.common.storage import StorageNotFoundError

from ._common import format_for_manifest


@component(
    name="fisheye_calibration",
    kind=ComponentKind.STAGE,
    inject=("dataset_root_resolver", "dataset_artifact_loader"),
)
class FisheyeCalibrationStage(Stage[DatasetTask, DatasetTask]):
    """Publish a quality-gated candidate for an explicitly selected video key."""

    # shortcut: one camera stream per Dataset result; expand to keyed results for multi-camera runs.

    @staticmethod
    def validate_configuration(
        *,
        stream: str,
        max_videos: int = 8,
        fov_degrees: float | None = None,
        dataset_root_resolver: Callable[[str], Path] | None = None,
        dataset_artifact_loader: Callable[[str, str], Path] | None = None,
    ) -> None:
        if not isinstance(stream, str) or not stream.strip():
            raise ConfigurationError("stream must be a non-empty video key")
        if isinstance(max_videos, bool) or not isinstance(max_videos, int) or max_videos <= 0:
            raise ConfigurationError("max_videos must be a positive integer")
        if fov_degrees is not None and (
            isinstance(fov_degrees, bool)
            or not isinstance(fov_degrees, (float, int))
            or not math.isfinite(fov_degrees)
            or not 0 < fov_degrees < 270
        ):
            raise ConfigurationError("fov_degrees must be a finite number in (0, 270)")
        if dataset_root_resolver is not None and not callable(dataset_root_resolver):
            raise ConfigurationError("dataset_root_resolver must be callable or null")
        if dataset_artifact_loader is not None and not callable(dataset_artifact_loader):
            raise ConfigurationError("dataset_artifact_loader must be callable or null")

    def __init__(
        self,
        *,
        stream: str,
        max_videos: int = 8,
        fov_degrees: float | None = None,
        dataset_root_resolver: Callable[[str], Path] | None = None,
        dataset_artifact_loader: Callable[[str, str], Path] | None = None,
    ) -> None:
        FisheyeCalibrationStage.validate_configuration(
            stream=stream,
            max_videos=max_videos,
            fov_degrees=fov_degrees,
            dataset_root_resolver=dataset_root_resolver,
            dataset_artifact_loader=dataset_artifact_loader,
        )
        super().__init__(name="fisheye_calibration", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(True, True, False, True)
        self.stream = stream
        self.max_videos = max_videos
        self.fov_degrees = 180.0 if fov_degrees is None else float(fov_degrees)
        self.fov_source = "assumed_default" if fov_degrees is None else "recipe"
        self._dataset_root_resolver = dataset_root_resolver
        self._dataset_artifact_loader = dataset_artifact_loader

    def process(self, task: DatasetTask) -> DatasetTask:
        dataset = format_for_manifest(
            task.manifest, dataset_root_resolver=self._dataset_root_resolver
        )
        info = dataset.load_info()
        feature = info.features.get(self.stream)
        if not isinstance(feature, Mapping) or not str(feature.get("dtype", "")).startswith(
            "video"
        ):
            raise DataInvariantError(f"fisheye calibration stream {self.stream!r} is not video")
        refs = tuple(dataset.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True))
        if not refs:
            raise DataInvariantError("fisheye calibration requires at least one Episode")
        indices = (
            [round(i * (len(refs) - 1) / (self.max_videos - 1)) for i in range(self.max_videos)]
            if len(refs) > self.max_videos and self.max_videos > 1
            else list(range(min(len(refs), self.max_videos)))
        )
        stats = []
        sampled = []
        errors = []
        for index in indices:
            episode_index = refs[index].source_ref.source_order
            path = dataset.episode_video_path(self.stream, episode_index, info=info)
            if self._dataset_artifact_loader is not None:
                try:
                    path = self._dataset_artifact_loader(
                        task.manifest.dataset_uri,
                        path.relative_to(dataset.root).as_posix(),
                    )
                except StorageNotFoundError:
                    errors.append(f"episode {episode_index}: video file is missing")
                    continue
            if not path.is_file():
                errors.append(f"episode {episode_index}: video file is missing")
                continue
            try:
                stats.append(collect_video_stats(path))
                sampled.append(episode_index)
            except (OSError, RuntimeError, ValueError) as error:
                errors.append(f"episode {episode_index}: {error}")
        report: dict[str, Any] = {
            "stream": self.stream,
            "sampled_episode_indices": sampled,
            "skipped": errors,
            "fov_degrees": self.fov_degrees,
            "fov_source": self.fov_source,
        }
        if stats:
            try:
                intrinsics, metrics = fit_intrinsics(stats, self.fov_degrees)
                report["calibration_metrics"] = metrics
                reasons = metrics["quality_gate_reasons"]
                if not reasons:
                    report["intrinsics"] = intrinsics
                    report["success"] = True
                else:
                    report["success"] = False
                    report["error"] = "; ".join(reasons)
            except (RuntimeError, ValueError) as error:
                report["success"] = False
                report["error"] = str(error)
        else:
            report["success"] = False
            report["error"] = "no usable videos for calibration"
        return task.with_operator_result(self.name, report)


def collect_video_stats(path: Path) -> dict[str, Any]:
    """Sample a video and retain image circle plus candidate straight-line arcs."""
    cv2 = import_module("cv2")
    np = import_module("numpy")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0 or count <= 0:
        capture.release()
        raise RuntimeError(f"invalid video metadata: {path}")
    frames = []
    try:
        for index in np.linspace(0, count - 1, min(40, count)).astype(int):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if ok:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"no decodable frames: {path}")
    circle = _image_circle(frames, cv2, np)
    mask = np.zeros((height, width), np.uint8)
    cv2.circle(mask, (round(circle["cx"]), round(circle["cy"])), int(0.94 * circle["r"]), 1, -1)
    chains = []
    for frame in frames[:: max(1, len(frames) // 12)][:12]:
        chains.extend(_line_chains(frame, mask, circle, cv2, np))
    return {"width": width, "height": height, "circle": circle, "chains": chains}


def _image_circle(frames: list[Any], cv2: Any, np: Any) -> dict[str, float]:
    projection = np.maximum.reduce(frames).astype(np.float32)
    height, width = projection.shape
    cx, cy = width / 2.0, height / 2.0
    radius = None
    max_radius = math.hypot(width, height) / 2
    radii = np.arange(0.0, max_radius, 0.5)
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    yy, xx = np.mgrid[0:height, 0:width]
    boundary = None
    for _ in range(4):
        radial = np.hypot(xx - cx, yy - cy)
        reference = radius or 0.45 * max_radius
        inner = projection[radial < 0.5 * reference]
        outer = projection[radial > 1.15 * reference]
        if not inner.size or not outer.size:
            raise RuntimeError("image circle has insufficient visible area")
        level = (float(np.median(inner)) + float(np.median(outer))) / 2
        mask = cv2.morphologyEx(
            (projection > level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)
        )
        labels, components, sizes, _ = cv2.connectedComponentsWithStats(mask, 8)
        if labels < 2:
            raise RuntimeError("image circle was not detected")
        mask = (components == 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
        xs = (cx + np.outer(np.cos(angles), radii)).astype(np.float32)
        ys = (cy + np.outer(np.sin(angles), radii)).astype(np.float32)
        samples = cv2.remap(mask, xs, ys, cv2.INTER_LINEAR) > 0.5
        visible = cv2.remap(np.ones_like(mask), xs, ys, cv2.INTER_LINEAR) > 0.999
        points = []
        for row in range(len(angles)):
            last = int(visible[row].sum()) - 1
            if last < 40:
                continue
            active = np.flatnonzero(samples[row, : max(0, last - 16)])
            if active.size:
                index = int(active[-1])
                if index >= 40:
                    points.append(
                        (
                            cx + radii[index] * math.cos(angles[row]),
                            cy + radii[index] * math.sin(angles[row]),
                        )
                    )
        if len(points) < 60:
            raise RuntimeError("too few image-circle boundary points")
        boundary = np.asarray(points, dtype=np.float64)
        for _ in range(5):
            matrix = np.column_stack((boundary[:, 0], boundary[:, 1], np.ones(len(boundary))))
            values = np.square(boundary).sum(axis=1)
            solution = np.linalg.lstsq(matrix, values, rcond=None)[0]
            cx, cy = float(solution[0] / 2), float(solution[1] / 2)
            radius = math.sqrt(max(float(solution[2] + cx * cx + cy * cy), 1e-9))
            residual = abs(np.hypot(boundary[:, 0] - cx, boundary[:, 1] - cy) - radius)
            keep = residual < max(1.0, 2.0 * float(np.median(residual)))
            if int(keep.sum()) < 40:
                break
            boundary = boundary[keep]
    assert boundary is not None and radius is not None
    residual = np.hypot(boundary[:, 0] - cx, boundary[:, 1] - cy) - radius
    return {
        "cx": cx,
        "cy": cy,
        "r": radius,
        "rms": float(np.sqrt(np.mean(residual**2))),
        "coverage": len(boundary) / len(angles),
    }


def _line_chains(frame: Any, mask: Any, circle: dict[str, float], cv2: Any, np: Any) -> list[Any]:
    edge = cv2.Canny(cv2.GaussianBlur(frame, (5, 5), 1.2), 40, 110, L2gradient=True)
    edge = (edge > 0).astype(np.uint8) & mask
    neighbors = (
        cv2.filter2D(edge, cv2.CV_8U, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)) * edge
    )
    edge[neighbors >= 3] = 0
    _, labels = cv2.connectedComponents(edge, 8)
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for y, x in zip(*np.nonzero(edge), strict=True):
        grouped[int(labels[y, x])].append((int(y), int(x)))
    neighbors = (
        cv2.filter2D(edge, cv2.CV_8U, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8)) * edge
    )
    chains = []
    for pixels in grouped.values():
        if len(pixels) < 70:
            continue
        remaining = set(pixels)
        ends = [p for p in pixels if neighbors[p] == 1]
        current = ends[0] if ends else pixels[0]
        path = [current]
        remaining.remove(current)
        while True:
            y, x = current
            following = next(
                (
                    (y + dy, x + dx)
                    for dy in (-1, 0, 1)
                    for dx in (-1, 0, 1)
                    if (dy or dx) and (y + dy, x + dx) in remaining
                ),
                None,
            )
            if following is None:
                break
            remaining.remove(following)
            path.append(following)
            current = following
        if len(path) < 70:
            continue
        chain = np.asarray([(x, y) for y, x in path], dtype=np.float64)
        radial = np.hypot(chain[:, 0] - circle["cx"], chain[:, 1] - circle["cy"])
        if radial.std() < 0.02 * circle["r"] and radial.mean() > 0.85 * circle["r"]:
            continue
        if radial.mean() > 0.97 * circle["r"]:
            continue
        centered = chain - chain.mean(axis=0)
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
        tangent, normal = centered @ basis[0], centered @ basis[1]
        span = float(np.ptp(tangent))
        if span < 60:
            continue
        coefficients = np.polyfit(tangent, normal, 3)
        if float(np.sqrt(np.mean((normal - np.polyval(coefficients, tangent)) ** 2))) <= 0.6:
            chains.append(chain[::4])
    return chains


def fit_intrinsics(
    stats: list[dict[str, Any]], fov_degrees: float
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fit the aidata SEUCM plumb-line model with a fixed FOV anchor."""
    if not stats:
        raise ValueError("calibration requires video statistics")
    np = import_module("numpy")
    least_squares = import_module("scipy.optimize").least_squares
    shapes = {(item["width"], item["height"]) for item in stats}
    if len(shapes) != 1:
        raise ValueError("calibration videos must share one resolution")
    width, height = shapes.pop()
    circle = {
        key: float(np.median([item["circle"][key] for item in stats]))
        for key in ("cx", "cy", "r", "rms", "coverage")
    }
    if (
        not all(math.isfinite(value) for value in circle.values())
        or circle["r"] <= 0
        or any(
            math.hypot(
                item["circle"]["cx"] - circle["cx"],
                item["circle"]["cy"] - circle["cy"],
            )
            > 0.05 * min(width, height)
            or abs(item["circle"]["r"] - circle["r"]) > 0.08 * circle["r"]
            for item in stats
        )
    ):
        raise ValueError("calibration videos have invalid or different camera circles")
    chains = [
        np.asarray(chain, dtype=np.float64)
        for item in stats
        for chain in item["chains"]
        if len(chain) >= 3 and np.isfinite(chain).all()
    ]
    if len(chains) < 3:
        raise RuntimeError("not enough straight-line chains for calibration")
    theta_max = math.radians(fov_degrees) / 2
    grid = np.linspace(0, theta_max, 48)
    center = np.array([circle["cx"], circle["cy"]], dtype=np.float64)
    radius = circle["r"]

    def unpack(parameters: Any) -> tuple[float, float, float, float]:
        cx, cy = center + parameters[:2]
        alpha = float(parameters[2])
        focal = radius / (math.sin(theta_max) / (alpha + (1 - alpha) * math.cos(theta_max)))
        return float(cx), float(cy), float(focal), alpha

    def per_chain(parameters: Any) -> Any:
        cx, cy, focal, alpha = unpack(parameters)
        output = []
        for chain in chains:
            xy = (chain - [cx, cy]) / focal
            rho = np.linalg.norm(xy, axis=1)
            unit = 1 - alpha
            cosine = (
                np.sqrt(np.maximum(1 + rho**2 * (1 - 2 * alpha), 0)) - rho**2 * alpha * unit
            ) / (1 + rho**2 * unit**2)
            cosine = np.clip(cosine, -1, 1)
            sine = rho * (alpha + unit * cosine)
            theta = np.arctan2(sine, cosine)
            rays = np.column_stack((xy * (sine / np.maximum(rho, 1e-9))[:, None], cosine))
            _, _, basis = np.linalg.svd(rays, full_matrices=False)
            distance = rays @ basis[-1]
            derivative = (alpha * np.cos(theta) + unit) / (alpha + unit * np.cos(theta)) ** 2
            g = np.sin(theta) / (alpha + unit * np.cos(theta))
            scale = focal * np.sqrt(
                np.maximum(derivative, 1e-6) * np.maximum(g / np.maximum(np.sin(theta), 1e-9), 1e-6)
            )
            output.append(distance * scale)
        return output

    def residual(parameters: Any) -> Any:
        values = [item / math.sqrt(len(item)) for item in per_chain(parameters)]
        alpha = float(parameters[2])
        derivative = (alpha * np.cos(grid) + 1 - alpha) / (alpha + (1 - alpha) * np.cos(grid)) ** 2
        values.append(np.minimum(derivative - 0.05, 0) * 1e4)
        values.append(np.array([0.02 * math.sqrt(len(chains)) * (alpha - 0.9)]))
        return np.concatenate(values)

    solution = least_squares(
        residual,
        [0, 0, 0.85],
        loss="soft_l1",
        f_scale=1,
        bounds=([-0.12 * radius, -0.12 * radius, 0.5], [0.12 * radius, 0.12 * radius, 0.999]),
        max_nfev=300,
    )
    cx, cy, focal, alpha = unpack(solution.x)
    errors = np.asarray([np.sqrt(np.mean(item**2)) for item in per_chain(solution.x)])
    rms = float(np.sqrt(np.mean(errors**2)))
    reasons = []
    if not solution.success:
        reasons.append(f"optimizer did not converge: {solution.message}")
    if len(chains) < 10 or sum(len(chain) for chain in chains) < 150:
        reasons.append("too few straight-line samples")
    if not math.isfinite(rms) or rms > 1.0:
        reasons.append("line residual exceeds 1 px")
    if not 0.51 < alpha < 0.99 or not 0.1 <= focal / radius <= 3.0:
        reasons.append("SEUCM parameters outside quality bounds")
    if circle["rms"] > max(2.5, 0.08 * radius) or circle["coverage"] < 0.15:
        reasons.append("image circle failed quality gate")
    if not (-0.1 * width <= cx <= 1.1 * width and -0.1 * height <= cy <= 1.1 * height):
        reasons.append("principal point outside image")
    intrinsics = {"fx": focal, "fy": focal, "u0": cx, "v0": cy, "alpha": alpha, "beta": 1.0}
    metrics = {
        "n_videos": len(stats),
        "n_chains": len(chains),
        "n_points": sum(len(chain) for chain in chains),
        "rms_px": rms if math.isfinite(rms) else None,
        "circle_rms_px": circle["rms"],
        "circle_coverage": circle["coverage"],
        "optimizer_success": bool(solution.success),
        "quality_gate_reasons": reasons,
    }
    return intrinsics, metrics
