"""LeRobot v2.1 dataset-level metadata validation."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable, Mapping
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from recipe.common.core import DataInvariantError, DatasetTask
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.common.storage.models import StorageBackend, canonicalize_uri
from recipe.govern.stages.datasets._common import format_for_manifest

_AUXILIARY_VIDEO_TOKEN = re.compile(r"(?<![a-z0-9])(?:depth|semantic|semantics)(?![a-z0-9])", re.I)
_CAMEL_CASE_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@component(
    name="dataset_format_validation", kind=ComponentKind.STAGE, inject=("dataset_root_resolver",)
)
class DatasetFormatValidationStage(Stage[DatasetTask, DatasetTask]):
    """Validate metadata invariants once before episode enumeration."""

    dataset_plan_parallel_safe = True

    @staticmethod
    def validate_configuration(
        *,
        is_ego: bool = False,
        is_simulation: bool = False,
        simulation_dataset_roots: list[str] | None = None,
        dataset_root_resolver: Callable[[str], Path] | None = None,
    ) -> None:
        if not isinstance(is_ego, bool):
            raise TypeError("is_ego must be a boolean")
        if not isinstance(is_simulation, bool):
            raise TypeError("is_simulation must be a boolean")
        if simulation_dataset_roots is not None:
            if not isinstance(simulation_dataset_roots, list) or any(
                not isinstance(root, str) or not root for root in simulation_dataset_roots
            ):
                raise TypeError("simulation_dataset_roots must be a list of URI strings")
            for root in simulation_dataset_roots:
                backend = (
                    StorageBackend.POSIX if root.startswith("file:") else StorageBackend.OBJECT
                )
                try:
                    canonical = canonicalize_uri(root, backend=backend)
                except ValueError as error:
                    raise ValueError(
                        "simulation_dataset_roots must contain canonical URIs"
                    ) from error
                if canonical.rstrip("/") != root.rstrip("/"):
                    raise ValueError("simulation_dataset_roots must contain canonical URIs")
        if dataset_root_resolver is not None and not callable(dataset_root_resolver):
            raise TypeError("dataset_root_resolver must be callable or null")

    def __init__(
        self,
        *,
        is_ego: bool = False,
        is_simulation: bool = False,
        simulation_dataset_roots: list[str] | None = None,
        dataset_root_resolver: Callable[[str], Path] | None = None,
    ) -> None:
        DatasetFormatValidationStage.validate_configuration(
            is_ego=is_ego,
            is_simulation=is_simulation,
            simulation_dataset_roots=simulation_dataset_roots,
            dataset_root_resolver=dataset_root_resolver,
        )
        super().__init__(name="dataset_format_validation", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(
            deterministic=True,
            idempotent=True,
            has_side_effects=False,
            allows_retry=True,
        )
        self.is_ego = is_ego
        self.is_simulation = is_simulation
        self.simulation_dataset_roots = tuple(
            root.rstrip("/") for root in simulation_dataset_roots or []
        )
        self._dataset_root_resolver = dataset_root_resolver

    def process(self, task: DatasetTask) -> DatasetTask:
        dataset_format = format_for_manifest(
            task.manifest,
            dataset_root_resolver=self._dataset_root_resolver,
        )
        info_document = dataset_format.load_info_document()
        info = dataset_format.load_info()
        records = list(dataset_format.iter_episode_metadata())
        refs = tuple(
            dataset_format.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True)
        )
        task_records = list(dataset_format.iter_task_metadata())
        issues: list[dict[str, Any]] = []
        if dataset_format.source_index_gaps:
            missing = sum(end - start for start, end, _ in dataset_format.source_index_gaps)
            issues.append(
                _issue(
                    "warning",
                    f"source metadata has {missing} missing Episode indexes; "
                    "original indexes are preserved",
                    dataset_format.root / "meta/episodes.jsonl",
                )
            )
        is_simulation = self.is_simulation or any(
            task.manifest.dataset_uri == root or task.manifest.dataset_uri.startswith(root + "/")
            for root in self.simulation_dataset_roots
        )

        _validate_tasks(task_records, dataset_format.root, issues)
        _validate_episodes(records, dataset_format.root, issues)
        video_keys = _validate_features(
            info.features, dataset_format.root, self.is_ego, is_simulation, issues
        )
        checked_video_keys = []
        for key in video_keys:
            video_info = info.features[key].get("info")
            identifiers = unquote(f"{key}/{info.video_path}")
            if (isinstance(video_info, dict) and video_info.get("video.is_depth_map") is True) or (
                _AUXILIARY_VIDEO_TOKEN.search(identifiers)
                or _AUXILIARY_VIDEO_TOKEN.search(_CAMEL_CASE_BOUNDARY.sub(" ", identifiers))
            ):
                continue
            checked_video_keys.append(key)
        video_keys = checked_video_keys
        _validate_declared_paths(dataset_format, info, refs, video_keys, issues)
        _validate_cross_episode_video_signatures(dataset_format, info, refs, video_keys, issues)
        for count_field in ("total_tasks", "total_videos", "total_chunks"):
            if count_field not in info_document:
                issues.append(
                    _issue(
                        "warning",
                        f"info.json is missing optional field: {count_field}",
                        dataset_format.root / "meta/info.json",
                    )
                )
        stats_path = dataset_format.root.joinpath(*dataset_format.EPISODE_STATS_PATH.parts)
        if not stats_path.is_file():
            issues.append(
                _issue(
                    "warning",
                    "optional metadata file is missing: meta/episodes_stats.jsonl",
                    stats_path,
                )
            )

        errors = [str(issue["message"]) for issue in issues if issue["level"] == "error"]
        if errors:
            raise DataInvariantError("dataset metadata validation failed: " + "; ".join(errors))
        report = {
            "success": True,
            "dataset_version": info.codebase_version,
            "is_ego": self.is_ego,
            "is_simulation": is_simulation,
            "counts": {
                "episodes": len(refs),
                "tasks": len(task_records),
                "video_keys": len(video_keys),
            },
            "video_keys": video_keys,
            "issues": issues,
        }
        return task.with_operator_result("dataset_format_validation", report)

    def build_quality_format_report(self, results: Mapping[str, Any]) -> dict[str, Any] | None:
        report = results.get("dataset_format_validation")
        if report is None:
            return None
        issues = []
        for issue in report["issues"]:
            path = Path(issue["file_path"])
            # Published warnings point to a metadata file or the videos directory.
            relative_path = "videos" if path.name == "videos" else f"meta/{path.name}"
            issues.append({**issue, "file_path": relative_path})
        return {**report, "issues": issues, "schema_version": "dataset-format-validation/v1"}


def _validate_tasks(
    records: list[dict[str, Any]],
    root: Any,
    issues: list[dict[str, Any]],
) -> None:
    path = root / "meta/tasks.jsonl"
    for record in records:
        index = record.get("task_index")
        name = record.get("task")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            issues.append(_issue("error", "task_index must be a non-negative integer", path))
        if not isinstance(name, str):
            issues.append(_issue("error", "task must be a string", path))


def _validate_episodes(
    records: list[dict[str, Any]],
    root: Any,
    issues: list[dict[str, Any]],
) -> None:
    path = root / "meta/episodes.jsonl"
    for record in records:
        index = record.get("episode_index")
        episode_index = index if isinstance(index, int) and not isinstance(index, bool) else None
        tasks = record.get("tasks")
        if (
            not isinstance(tasks, list)
            or not tasks
            or any(not isinstance(name, str) for name in tasks)
        ):
            issues.append(
                _issue(
                    "error",
                    "episode must declare non-empty tasks",
                    path,
                    episode_index,
                )
            )
        length = record.get("length")
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            issues.append(
                _issue("error", "episode must declare a positive length", path, episode_index)
            )


def _validate_features(
    features: Any,
    root: Any,
    is_ego: bool,
    is_simulation: bool,
    issues: list[dict[str, Any]],
) -> list[str]:
    path = root / "meta/info.json"
    feature_names = list(features)
    has_observation = any(name.startswith("observation.") for name in feature_names)
    has_action = any(name.startswith("action") for name in feature_names)
    if is_simulation and not (has_observation or has_action):
        issues.append(
            _issue("error", "simulation features must contain action or observation", path)
        )
    if not is_simulation and not has_observation:
        issues.append(_issue("error", "features must contain observation.*", path))
    if not is_simulation and not is_ego and not has_action:
        issues.append(_issue("error", "features must contain action.*", path))
    video_keys = sorted(
        name
        for name, definition in features.items()
        if isinstance(definition, dict)
        and isinstance(definition.get("dtype"), str)
        and definition["dtype"].startswith("video")
    )
    if not video_keys:
        issues.append(_issue("error", "features must contain a video field", path))
    return video_keys


def _validate_declared_paths(
    dataset_format: Any,
    info: Any,
    refs: Any,
    video_keys: list[str],
    issues: list[dict[str, Any]],
) -> None:
    for ref in refs:
        episode_index = ref.source_ref.source_order
        dataset_format.episode_data_path(episode_index, info=info)
        for video_key in video_keys:
            try:
                dataset_format.episode_video_path(video_key, episode_index, info=info)
            except DataInvariantError as error:
                issues.append(
                    _issue(
                        "error",
                        str(error),
                        dataset_format.root / "meta/info.json",
                        episode_index,
                    )
                )


def _validate_cross_episode_video_signatures(
    dataset_format: Any,
    info: Any,
    refs: Any,
    video_keys: list[str],
    issues: list[dict[str, Any]],
) -> None:
    resolutions: dict[str, set[tuple[int, int]]] = {key: set() for key in video_keys}
    frame_rates: dict[str, set[float]] = {key: set() for key in video_keys}
    for ref in refs:
        episode_index = ref.source_ref.source_order
        for video_key in video_keys:
            try:
                path = dataset_format.episode_video_path(video_key, episode_index, info=info)
            except DataInvariantError:
                continue
            if not path.is_file() or (signature := _video_signature(path)) is None:
                continue
            height, width, fps = signature
            resolutions[video_key].add((height, width))
            frame_rates[video_key].add(round(fps, 2))
    for video_key in video_keys:
        if len(resolutions[video_key]) > 1:
            issues.append(
                _issue(
                    "warning",
                    f"video key {video_key!r} has inconsistent video resolutions: "
                    f"{sorted(resolutions[video_key])}",
                    dataset_format.root / "videos",
                )
            )
        if len(frame_rates[video_key]) > 1:
            issues.append(
                _issue(
                    "error",
                    f"video key {video_key!r} has inconsistent video FPS: "
                    f"{sorted(frame_rates[video_key])}",
                    dataset_format.root / "videos",
                )
            )


def _video_signature(path: Path) -> tuple[int, int, float] | None:
    for probe in (_video_signature_pyav, _video_signature_ffprobe, _video_signature_opencv):
        try:
            if signature := probe(path):
                return signature
        except Exception:  # noqa: BLE001 - each media backend has an explicit fallback
            continue
    return None


def _video_signature_pyav(path: Path) -> tuple[int, int, float] | None:
    av = import_module("av")
    container = av.open(str(path))
    try:
        stream = next((item for item in container.streams if item.type == "video"), None)
        if stream is None:
            return None
        rate = stream.average_rate or stream.base_rate
        return (
            int(stream.codec_context.height),
            int(stream.codec_context.width),
            float(rate) if rate is not None else 0.0,
        )
    finally:
        container.close()


def _video_signature_ffprobe(path: Path) -> tuple[int, int, float] | None:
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
    rate = stream.get("r_frame_rate")
    return int(stream["height"]), int(stream["width"]), float(Fraction(str(rate)))


def _video_signature_opencv(path: Path) -> tuple[int, int, float] | None:
    cv2 = import_module("cv2")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return None
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            float(capture.get(cv2.CAP_PROP_FPS)),
        )
    finally:
        capture.release()


def _issue(
    level: str,
    message: str,
    path: Any,
    episode_index: int | None = None,
) -> dict[str, Any]:
    return {
        "level": level,
        "category": "meta",
        "message": message,
        "file_path": str(path),
        "episode_index": episode_index,
    }
