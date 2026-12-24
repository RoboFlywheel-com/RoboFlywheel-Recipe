"""Dataset-level bounds and short-sequence calibration for action trajectory quality."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from math import isfinite
from pathlib import Path
from tempfile import TemporaryFile
from typing import Any

from recipe.common.core import DataInvariantError, DatasetTask
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.govern.stages.semantic_mapping import MotionSelection, motion_sides

from ._common import format_for_manifest

_LOGGER = logging.getLogger(__name__)

LOW_QUANTILE = 0.01
HIGH_QUANTILE = 0.99
SHORT_JERK_QUANTILE = 0.99
PLATEAU_ZERO_TOLERANCE = 1e-12
PLATEAU_STEP_GROUP_RATIO = 1.02


@dataclass(frozen=True, slots=True)
class _SidePlan:
    """One robot side's motion components; empty components mean a raw slice."""

    side: Any
    components: tuple[tuple[str, int], ...]
    columns: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _MotionPlan:
    """Columns to project and the per-side selection to build from them."""

    group_name: str | None
    columns: tuple[str, ...]
    sides: tuple[_SidePlan, ...]


@component(
    name="action_trajectory_statistics", kind=ComponentKind.STAGE, inject=("dataset_root_resolver",)
)
class ActionTrajectoryStatisticsStage(Stage[DatasetTask, DatasetTask]):
    """Precompute the dataset-level T9 band before Episode scoring."""

    @staticmethod
    def validate_configuration(
        *,
        action_key: str = "action",
        motion_start: int | None = None,
        motion_end: int | None = None,
        max_frames_per_episode: int | None = None,
        sample_episode_count: int = 0,
        compute_short_sequence_jerk_floor: bool = False,
        compute_quantization_step_floor: bool = False,
    ) -> None:
        if not isinstance(action_key, str) or not action_key:
            raise ValueError("action_key must be a non-empty string")
        start = motion_start or 0
        if motion_start is not None and (
            not isinstance(motion_start, int) or isinstance(motion_start, bool) or motion_start < 0
        ):
            raise ValueError("motion_start must be null or a non-negative integer")
        if motion_end is not None and (
            not isinstance(motion_end, int) or isinstance(motion_end, bool) or motion_end <= start
        ):
            raise ValueError("motion_end must be null or greater than motion_start")
        if max_frames_per_episode is not None and (
            not isinstance(max_frames_per_episode, int)
            or isinstance(max_frames_per_episode, bool)
            or max_frames_per_episode <= 0
        ):
            raise ValueError("max_frames_per_episode must be a positive integer")
        if (
            not isinstance(sample_episode_count, int)
            or isinstance(sample_episode_count, bool)
            or sample_episode_count < 0
        ):
            raise ValueError("sample_episode_count must be a non-negative integer")
        if not isinstance(compute_short_sequence_jerk_floor, bool):
            raise ValueError("compute_short_sequence_jerk_floor must be a boolean")
        if not isinstance(compute_quantization_step_floor, bool):
            raise ValueError("compute_quantization_step_floor must be a boolean")

    def __init__(
        self,
        *,
        action_key: str = "action",
        motion_start: int | None = None,
        motion_end: int | None = None,
        max_frames_per_episode: int | None = None,
        sample_episode_count: int = 0,
        compute_short_sequence_jerk_floor: bool = False,
        compute_quantization_step_floor: bool = False,
        dataset_root_resolver: Callable[[str], Path] | None = None,
    ) -> None:
        ActionTrajectoryStatisticsStage.validate_configuration(
            action_key=action_key,
            motion_start=motion_start,
            motion_end=motion_end,
            max_frames_per_episode=max_frames_per_episode,
            sample_episode_count=sample_episode_count,
            compute_short_sequence_jerk_floor=compute_short_sequence_jerk_floor,
            compute_quantization_step_floor=compute_quantization_step_floor,
        )
        super().__init__(name="action_trajectory_statistics", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(sample_episode_count == 0, True, False, True)
        self.action_key = action_key
        self.motion_start = motion_start
        self.motion_end = motion_end
        self.max_frames_per_episode = max_frames_per_episode
        self.sample_episode_count = sample_episode_count
        self.compute_short_sequence_jerk_floor = compute_short_sequence_jerk_floor
        self.compute_quantization_step_floor = compute_quantization_step_floor
        self._dataset_root_resolver = dataset_root_resolver

    def process(self, task: DatasetTask) -> DatasetTask:
        try:
            np = import_module("numpy")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "action_trajectory_statistics requires the 'lerobot' extra"
            ) from error
        dataset_format = format_for_manifest(
            task.manifest,
            dataset_root_resolver=self._dataset_root_resolver,
        )
        info = dataset_format.load_info()
        fps = info.fps
        valid_fps = fps is not None and isfinite(fps) and fps > 0
        calibrate_jerk = self.compute_short_sequence_jerk_floor and valid_fps
        calibrate_quantization = self.compute_quantization_step_floor and valid_fps
        jerk_samples: dict[tuple[str, int], list[float]] = {}
        plateau_samples: dict[tuple[str, int], list[Any]] = {}
        semantics = task.operator_results.get("dataset_semantic_parsing")
        selection = (
            motion_sides(semantics, role="action") if isinstance(semantics, Mapping) else None
        )
        plan = _plan(selection, _source_field(task.source_to_episode_fields, self.action_key))
        refs = list(
            dataset_format.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True)
        )
        if self.sample_episode_count and len(refs) > self.sample_episode_count:
            chosen = np.random.choice(len(refs), self.sample_episode_count, replace=False)
            refs = [refs[int(index)] for index in sorted(chosen)]

        num_episodes_used = 0
        num_frames_used = 0
        skipped = 0
        expected_dim: int | None = None
        indices: tuple[int, ...] = ()
        pooled = False
        selection_source = "dataset_semantic_parsing" if plan.group_name else "all_dimensions"
        start = self.motion_start or 0
        with TemporaryFile(mode="w+b") as sample_file:
            for ref in refs:
                episode_index = ref.source_ref.source_order
                try:
                    data = dataset_format.read_episode_columns(
                        episode_index, columns=plan.columns, info=info
                    ).columns
                    sides = _episode_motion(
                        plan,
                        data,
                        np,
                        motion_start=start,
                        motion_end=self.motion_end,
                    )
                except (
                    DataInvariantError,
                    EpisodeDataError,
                    KeyError,
                    ValueError,
                    OSError,
                ) as error:
                    skipped += 1
                    _LOGGER.debug(
                        "action_trajectory_statistics skipped episode_index=%s: %s",
                        episode_index,
                        error,
                    )
                    continue
                motion, side_pooled = _pool(sides, np)
                if expected_dim is None:
                    expected_dim = int(motion.shape[1])
                    pooled = side_pooled
                    indices = sides[0][0]
                    if plan.group_name is None:
                        selection_source = (
                            "configured_slice"
                            if self.motion_start is not None or self.motion_end is not None
                            else "all_dimensions"
                        )
                elif motion.shape[1] != expected_dim:
                    skipped += 1
                    _LOGGER.debug(
                        "action_trajectory_statistics skipped episode_index=%s: "
                        "motion width %s != %s",
                        episode_index,
                        motion.shape[1],
                        expected_dim,
                    )
                    continue
                if calibrate_jerk:
                    for source_component, estimate in _episode_jerk_quantiles(
                        plan, sides, np
                    ).items():
                        jerk_samples.setdefault(source_component, []).append(estimate)
                if calibrate_quantization:
                    for source_component, steps in _episode_plateau_steps(plan, sides, np).items():
                        plateau_samples.setdefault(source_component, []).append(steps)
                if (
                    self.max_frames_per_episode is not None
                    and len(motion) > self.max_frames_per_episode
                ):
                    stride = len(motion) // self.max_frames_per_episode + 1
                    motion = motion[::stride]
                np.asarray(motion, dtype=np.float64, order="C").tofile(sample_file)
                num_episodes_used += 1
                num_frames_used += len(motion)

            sides_report = [_side_report(side, indices) for side in plan.sides]
            if not num_episodes_used:
                return task.with_operator_result(
                    "action_trajectory_statistics",
                    {
                        "success": False,
                        "action_key": self.action_key,
                        "selection_source": selection_source,
                        "action_indices": [],
                        "num_episodes_used": 0,
                        "num_frames_used": 0,
                        "group_name": plan.group_name,
                        "source": "action",
                        "sides": sides_report,
                        "pooled_across_sides": False,
                        "motion_dim": 0,
                        "num_episodes_skipped": skipped,
                        "quantile_bounds": {},
                        "error_message": (
                            "action trajectory statistics found no valid motion frames; "
                            f"skipped {skipped} of {len(refs)} episodes"
                        ),
                    },
                )

            assert expected_dim is not None
            sample_file.flush()
            all_values = np.memmap(
                sample_file,
                dtype=np.float64,
                mode="r+",
                shape=(num_frames_used, expected_dim),
            )
            low = np.empty(expected_dim, dtype=np.float64)
            high = np.empty(expected_dim, dtype=np.float64)
            # Quantiles are per dimension; partitioning this temporary file can reorder rows.
            for dimension in range(expected_dim):
                low[dimension], high[dimension] = np.quantile(
                    all_values[:, dimension],
                    [LOW_QUANTILE, HIGH_QUANTILE],
                    overwrite_input=True,
                )
            del all_values
        width = high - low
        applicable = plan.sides if pooled else plan.sides[:1]
        quantile_bounds = (
            {}
            if plan.group_name is None
            else {
                plan.group_name: [
                    {"side": side.side, "source": "action", "stat": _stat(low, high)}
                    for side in applicable
                ]
            }
        )
        jerk_columns: dict[str, dict[str, float]] = {}
        for (column, index), estimates in jerk_samples.items():
            if len(estimates) >= 3:
                jerk_columns.setdefault(column, {})[str(index)] = float(np.median(estimates))
        quantization_columns: dict[str, dict[str, float]] = {}
        for (column, index), samples in plateau_samples.items():
            q = _repeated_plateau_step(samples, np)
            if q is not None:
                quantization_columns.setdefault(column, {})[str(index)] = q
        return task.with_operator_result(
            "action_trajectory_statistics",
            {
                "success": True,
                "action_key": self.action_key,
                "selection_source": selection_source,
                "action_indices": list(indices),
                "num_episodes_used": num_episodes_used,
                "num_frames_used": num_frames_used,
                "lower_bound": (low - width).tolist(),
                "upper_bound": (high + width).tolist(),
                "group_name": plan.group_name,
                "source": "action",
                "sides": sides_report,
                "pooled_across_sides": pooled,
                "motion_dim": expected_dim,
                "num_episodes_skipped": skipped,
                "quantile_bounds": quantile_bounds,
                **(
                    {"short_sequence_jerk_floor": {"fps": fps, "columns": jerk_columns}}
                    if jerk_columns
                    else {}
                ),
                **(
                    {"quantization_step_floor": {"fps": fps, "columns": quantization_columns}}
                    if quantization_columns
                    else {}
                ),
            },
        )


def _plan(selection: MotionSelection | None, source_action_key: str) -> _MotionPlan:
    if selection is None:
        return _MotionPlan(
            group_name=None,
            columns=(source_action_key,),
            sides=(_SidePlan(side=None, components=(), columns=(source_action_key,)),),
        )
    sides = tuple(
        _SidePlan(
            side=item.side,
            components=item.components,
            columns=tuple(dict.fromkeys(column for column, _ in item.components)),
        )
        for item in selection.sides
    )
    return _MotionPlan(
        group_name=selection.group_name,
        columns=tuple(dict.fromkeys(column for side in sides for column in side.columns)),
        sides=sides,
    )


def _side_report(side: _SidePlan, indices: tuple[int, ...]) -> dict[str, Any]:
    return {
        "side": side.side,
        "action_indices": (
            [index for _, index in side.components] if side.components else list(indices)
        ),
        "columns": list(side.columns),
    }


def _episode_motion(
    plan: _MotionPlan,
    data: Mapping[str, list[Any]],
    np: Any,
    *,
    motion_start: int,
    motion_end: int | None,
) -> tuple[tuple[tuple[int, ...], Any], ...]:
    """Build one ``(indices, matrix)`` pair per planned side, or raise to skip."""

    sides: list[tuple[tuple[int, ...], Any]] = []
    for side in plan.sides:
        if side.components:
            blocks = []
            for column, index in side.components:
                matrix = _as_matrix(data[column], np)
                if index >= matrix.shape[1]:
                    raise ValueError(f"semantic index exceeds column width: {column}[{index}]")
                blocks.append(matrix[:, index])
            if len({len(block) for block in blocks}) != 1:
                raise ValueError("semantic columns have different frame counts")
            motion = np.column_stack(blocks)
            indices = tuple(index for _, index in side.components)
        else:
            matrix = _as_matrix(data[side.columns[0]], np)
            motion = matrix[:, motion_start:motion_end]
            indices = tuple(range(motion_start, motion_start + motion.shape[1]))
        if motion.ndim != 2 or not motion.shape[0] or not motion.shape[1]:
            raise ValueError("motion selection is empty")
        if not bool(np.isfinite(motion).all()):
            raise ValueError("motion selection contains non-finite values")
        sides.append((indices, motion))
    return tuple(sides)


def _pool(sides: tuple[tuple[tuple[int, ...], Any], ...], np: Any) -> tuple[Any, bool]:
    """Pool equally wide arms into one band, otherwise keep the first arm only."""

    arrays = [motion for _, motion in sides]
    if len(arrays) > 1 and all(array.shape[1] == arrays[0].shape[1] for array in arrays):
        return np.concatenate(arrays, axis=0), True
    return arrays[0], False


def _episode_jerk_quantiles(
    plan: _MotionPlan, sides: tuple[tuple[tuple[int, ...], Any], ...], np: Any
) -> dict[tuple[str, int], float]:
    quantiles: dict[tuple[str, int], float] = {}
    for side, (indices, motion) in zip(plan.sides, sides, strict=True):
        if len(motion) < 32:
            continue
        components = side.components or tuple((side.columns[0], index) for index in indices)
        magnitudes = np.abs(np.diff(motion, n=3, axis=0))
        for source_component, estimate in zip(
            components, np.quantile(magnitudes, SHORT_JERK_QUANTILE, axis=0), strict=True
        ):
            if isfinite(estimate):
                quantiles[source_component] = float(estimate)
    return quantiles


def _episode_plateau_steps(
    plan: _MotionPlan, sides: tuple[tuple[tuple[int, ...], Any], ...], np: Any
) -> dict[tuple[str, int], Any]:
    samples: dict[tuple[str, int], Any] = {}
    for side, (indices, motion) in zip(plan.sides, sides, strict=True):
        if len(motion) < 32:
            continue
        components = side.components or tuple((side.columns[0], index) for index in indices)
        steps = np.diff(motion, axis=0)
        center = steps[2:-2]
        at_rest = np.abs(steps) <= PLATEAU_ZERO_TOLERANCE
        plateau = at_rest[:-4] & at_rest[1:-3] & at_rest[3:-1] & at_rest[4:]
        eligible = plateau & ~at_rest[2:-2] & np.isfinite(center)
        for dim, source_component in enumerate(components):
            values = center[eligible[:, dim], dim]
            if len(values):
                samples[source_component] = values
    return samples


def _repeated_plateau_step(samples: list[Any], np: Any) -> float | None:
    if len(samples) < 3:
        return None
    min_support = max(3, (len(samples) + 1) // 2)
    signed = np.concatenate(samples)
    episode_ids = np.repeat(np.arange(len(samples)), [len(values) for values in samples])
    order = np.argsort(np.abs(signed))
    signed = signed[order]
    episode_ids = episode_ids[order]
    magnitudes = np.abs(signed)
    start = 0
    while start < len(signed):
        end = int(
            np.searchsorted(magnitudes, magnitudes[start] * PLATEAU_STEP_GROUP_RATIO, side="right")
        )
        steps = signed[start:end]
        if (
            np.any(steps < 0)
            and np.any(steps > 0)
            and len(np.unique(episode_ids[start:end])) >= min_support
        ):
            return float(np.median(magnitudes[start:end]))
        start = end
    return None


def _as_matrix(values: Any, np: Any) -> Any:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        return matrix[:, None]
    if matrix.ndim > 2:
        return matrix.reshape(matrix.shape[0], -1)
    return matrix


def _stat(low: Any, high: Any) -> list[dict[str, float]]:
    return [{"q01": float(low[dim]), "q99": float(high[dim])} for dim in range(len(low))]


def _source_field(source_to_field: Mapping[str, str], field: str) -> str:
    return next((source for source, target in source_to_field.items() if target == field), field)
