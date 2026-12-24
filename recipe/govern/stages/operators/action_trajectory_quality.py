"""T1-T9 and static trajectory quality metrics for one Episode."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import import_module
from math import isfinite
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import PipelineOutputs
from recipe.govern.stages.operators._dataset_semantics import (
    dataset_semantics,
    resolve_source_name,
    semantic_groups,
    semantic_indices,
)
from recipe.govern.stages.operators._frame_detections import frame_bitmap, store_frame_detections
from recipe.govern.stages.operators.keyframe_detection import detect_static_frames
from recipe.govern.stages.semantic_mapping import flat_indices, semantic_components

SMOOTHNESS_K = 1000.0
COLLISION_SPIKE_MULTIPLIER = 15.0
STABILITY_WINDOW_SECONDS = 2.0
STABILITY_DECAY_SIGMA = 0.05
GRIPPER_CLOSED_THRESHOLD = 0.5
ACTUATOR_SATURATION_THRESHOLD = 0.12
ACTUATOR_SATURATION_PENALTY = 4.0
SUDDEN_CHANGE_MOTION_SCALE = 2.0
SUDDEN_CHANGE_NOISE_SCALE = 4.0
SUDDEN_CHANGE_QUANT_SCALE = 3.0
SUDDEN_CHANGE_SEVERITY_THRESHOLD = 8.0
SUDDEN_CHANGE_MOTION_QUANTILE = 0.99
SUDDEN_CHANGE_QUANT_PERCENTILE = 0.10
SUDDEN_CHANGE_CONTEXT_FRAMES = 3
# Global motion scale over nonzero samples: a static majority must not dilute the
# threshold, and an isolated jump (<=2 derivative samples) must not set its own scale.
SUDDEN_CHANGE_NONZERO_QUANTILE = 0.985
SUDDEN_CHANGE_MIN_SUPPORT = 3
# Frames within this radius of an isolated step are excluded from the motion scale so
# a spike cannot establish its own threshold; matches the smooth-trend half-window.
SUDDEN_CHANGE_NONZERO_EXCLUDE_RADIUS = 5
SUDDEN_CHANGE_EPS = 1e-6
SUDDEN_CHANGE_EVALUATION_START_KEY = "action_sudden_change_evaluation_start_frame"
TREND_ALIGNMENT_MAX_LAG = 10
TREND_ALIGNMENT_DEADZONE_SIGMA = 0.2
TREND_ALIGNMENT_MIN_ACTIVE_RATIO = 0.05
EXTREME_VALUE_LOW_QUANTILE = 0.01
EXTREME_VALUE_HIGH_QUANTILE = 0.99


@component(name="action_trajectory_quality", kind=ComponentKind.OPERATOR)
class ActionTrajectoryQualityOperator(Operator):
    """Record trajectory quality scores without filtering Episodes."""

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, Any], outputs: PipelineOutputs
    ) -> None:
        if any(
            output.key == "action_sudden_change_method"
            for output in (*outputs.scores, *outputs.tags, *outputs.attributes)
        ):
            raise ValueError("action_sudden_change_method has been removed from governance outputs")
        start = next(
            (item for item in outputs.attributes if item.key == SUDDEN_CHANGE_EVALUATION_START_KEY),
            None,
        )
        enabled = parameters.get("sudden_change_validity_key") is not None
        if (
            enabled != (start is not None)
            or (start is not None and start.physical_type is not GovernanceOutputType.INT64)
            or any(
                item.key == SUDDEN_CHANGE_EVALUATION_START_KEY
                for item in (*outputs.scores, *outputs.tags)
            )
        ):
            raise ValueError(
                f"{SUDDEN_CHANGE_EVALUATION_START_KEY} must be declared as an int64 attribute "
                "when sudden_change_validity_key is enabled"
            )

    @staticmethod
    def validate_configuration(
        *,
        action_key: str = "action",
        state_key: str = "observation.state",
        timestamp_key: str = "timestamp",
        motion_start: int | None = None,
        motion_end: int | None = None,
        smoothness_k: float = SMOOTHNESS_K,
        collision_spike_multiplier: float = COLLISION_SPIKE_MULTIPLIER,
        sudden_change_motion_scale: float = SUDDEN_CHANGE_MOTION_SCALE,
        sudden_change_noise_scale: float = SUDDEN_CHANGE_NOISE_SCALE,
        sudden_change_quant_scale: float = SUDDEN_CHANGE_QUANT_SCALE,
        sudden_change_severity_threshold: float = SUDDEN_CHANGE_SEVERITY_THRESHOLD,
        sudden_change_validity_key: str | None = None,
        delta_action: bool = False,
        dual_arm_policy: str = "min",
        exclude_simulation_gripper_from_extreme_value: bool = True,
        external_quantile_bounds: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        if not isinstance(action_key, str) or not action_key:
            raise ValueError("action_key must be a non-empty string")
        if not isinstance(state_key, str) or not state_key:
            raise ValueError("state_key must be a non-empty string")
        if not isinstance(timestamp_key, str) or not timestamp_key:
            raise ValueError("timestamp_key must be a non-empty string")
        if sudden_change_validity_key is not None and (
            not isinstance(sudden_change_validity_key, str)
            or not sudden_change_validity_key.strip()
        ):
            raise ValueError("sudden_change_validity_key must be a non-empty string or null")
        if not isinstance(delta_action, bool):
            raise TypeError("delta_action must be a boolean")
        if not isinstance(exclude_simulation_gripper_from_extreme_value, bool):
            raise TypeError("exclude_simulation_gripper_from_extreme_value must be a boolean")
        if dual_arm_policy not in ("min", "avg"):
            raise ValueError("dual_arm_policy must be 'min' or 'avg'")
        if external_quantile_bounds is not None and not isinstance(external_quantile_bounds, dict):
            raise TypeError("external_quantile_bounds must be a mapping")
        for group_name, entries in (external_quantile_bounds or {}).items():
            if not isinstance(group_name, str) or not isinstance(entries, list):
                raise ValueError("external quantile groups must map names to entry lists")
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("stat"), list):
                    raise ValueError("external quantile entries must contain stat lists")
                if entry.get("source", "action") != "action":
                    raise ValueError("external quantile source must be action")
                for stat in entry["stat"]:
                    if not isinstance(stat, dict):
                        raise ValueError("external quantile stat must be an object")
                    low, high = stat.get("q01"), stat.get("q99")
                    if (
                        isinstance(low, bool)
                        or not isinstance(low, (int, float))
                        or not isfinite(low)
                        or isinstance(high, bool)
                        or not isinstance(high, (int, float))
                        or not isfinite(high)
                        or low > high
                    ):
                        raise ValueError("external quantile q01/q99 must be finite and ordered")
        _validate_motion_slice(motion_start, motion_end)
        for name, value in (
            ("smoothness_k", smoothness_k),
            ("collision_spike_multiplier", collision_spike_multiplier),
            ("sudden_change_motion_scale", sudden_change_motion_scale),
            ("sudden_change_noise_scale", sudden_change_noise_scale),
            ("sudden_change_quant_scale", sudden_change_quant_scale),
            ("sudden_change_severity_threshold", sudden_change_severity_threshold),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value <= 0
                or not isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite positive number")

    def __init__(
        self,
        *,
        action_key: str = "action",
        state_key: str = "observation.state",
        timestamp_key: str = "timestamp",
        motion_start: int | None = None,
        motion_end: int | None = None,
        smoothness_k: float = SMOOTHNESS_K,
        collision_spike_multiplier: float = COLLISION_SPIKE_MULTIPLIER,
        sudden_change_motion_scale: float = SUDDEN_CHANGE_MOTION_SCALE,
        sudden_change_noise_scale: float = SUDDEN_CHANGE_NOISE_SCALE,
        sudden_change_quant_scale: float = SUDDEN_CHANGE_QUANT_SCALE,
        sudden_change_severity_threshold: float = SUDDEN_CHANGE_SEVERITY_THRESHOLD,
        sudden_change_validity_key: str | None = None,
        delta_action: bool = False,
        dual_arm_policy: str = "min",
        exclude_simulation_gripper_from_extreme_value: bool = True,
        external_quantile_bounds: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        ActionTrajectoryQualityOperator.validate_configuration(
            action_key=action_key,
            state_key=state_key,
            timestamp_key=timestamp_key,
            motion_start=motion_start,
            motion_end=motion_end,
            smoothness_k=smoothness_k,
            collision_spike_multiplier=collision_spike_multiplier,
            sudden_change_motion_scale=sudden_change_motion_scale,
            sudden_change_noise_scale=sudden_change_noise_scale,
            sudden_change_quant_scale=sudden_change_quant_scale,
            sudden_change_severity_threshold=sudden_change_severity_threshold,
            sudden_change_validity_key=sudden_change_validity_key,
            delta_action=delta_action,
            dual_arm_policy=dual_arm_policy,
            exclude_simulation_gripper_from_extreme_value=exclude_simulation_gripper_from_extreme_value,
            external_quantile_bounds=external_quantile_bounds,
        )
        try:
            self._np: Any = import_module("numpy")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "action_trajectory_quality requires the 'lerobot' extra "
                "(pip install 'roboflywheel-recipe[lerobot]')"
            ) from error
        super().__init__(
            name="action_trajectory_quality",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.action_key = action_key
        self.state_key = state_key
        self.timestamp_key = timestamp_key
        self.motion_start = motion_start
        self.motion_end = motion_end
        self.smoothness_k = float(smoothness_k)
        self.collision_spike_multiplier = float(collision_spike_multiplier)
        self.sudden_change_motion_scale = float(sudden_change_motion_scale)
        self.sudden_change_noise_scale = float(sudden_change_noise_scale)
        self.sudden_change_quant_scale = float(sudden_change_quant_scale)
        self.sudden_change_severity_threshold = float(sudden_change_severity_threshold)
        self.sudden_change_validity_key = sudden_change_validity_key
        self.delta_action = delta_action
        self.dual_arm_policy = dual_arm_policy
        self.exclude_simulation_gripper_from_extreme_value = (
            exclude_simulation_gripper_from_extreme_value
        )
        self.external_quantile_bounds = external_quantile_bounds or {}

    def process_episode(self, episode: Episode) -> None:
        self._evaluate_episode(episode)

    def _evaluate_episode(
        self,
        episode: Episode,
        *,
        detection_source: tuple[Episode, tuple[tuple[str, int], ...]] | None = None,
    ) -> None:
        result: dict[str, Any] = {
            "success": False,
            "action_key": self.action_key,
            "state_key": self.state_key,
            "timestamp_key": self.timestamp_key,
            "motion_slice": [self.motion_start, self.motion_end],
            "selection_source": "",
            "side_reports": [],
            "dual_arm_policy": self.dual_arm_policy,
            "action_indices": [],
            "observation_indices": [],
            "gripper_indices": [],
            "frame_count": 0,
            "compared_dimensions": 0,
            "used_timestamps": False,
            "acceleration_rms": None,
            "smoothness_score": None,
            "path_efficiency_score": None,
            "collision_score": None,
            "collision_frames": [],
            "joint_stability_score": None,
            "gripper_consistency_score": None,
            "actuator_saturation_score": None,
            "sudden_change_score": None,
            "sudden_change_frames": [],
            "trend_alignment_score": None,
            "trend_alignment_da": [],
            "trend_alignment_lags": [],
            "extreme_value_score": None,
            "extreme_value_frames": [],
            "extreme_value_scope": "episode",
            "static_score": None,
            "static_frames": [],
            "aggregate_score": None,
            "skipped_dimensions": [],
            "low_score_dimensions": [],
            "error_message": "",
        }
        if self.sudden_change_validity_key is not None:
            result["sudden_change_evaluation_start_frame"] = None
        try:
            if not episode.metadata.get(
                "_trajectory_semantic_projection"
            ) and self._score_semantic_sides(episode, result):
                self._record_result(episode, result)
                return
            action_matrix = _as_matrix(episode.fields[self.action_key], self._np)
            semantics = dataset_semantics(episode)
            indices = None
            if self.motion_start is None and self.motion_end is None:
                indices = semantic_indices(
                    episode,
                    role="action",
                    field=self.action_key,
                )
            if indices is not None:
                if max(indices) >= action_matrix.shape[1]:
                    raise ValueError("dataset semantic action index exceeds field width")
                action = action_matrix[:, list(indices)]
                selection_source = "dataset_semantic_parsing"
            else:
                start = self.motion_start or 0
                action = _motion_slice(action_matrix, start, self.motion_end)
                indices = tuple(range(start, start + action.shape[1]))
                selection_source = (
                    "configured_slice"
                    if self.motion_start is not None or self.motion_end is not None
                    else "all_dimensions"
                )
            if len(action) < 3:
                raise ValueError("action requires at least three frames")
            timestamps = _timestamps(episode.fields.get(self.timestamp_key), len(action), self._np)
            acceleration = _acceleration(action, timestamps, self._np)
            acceleration_rms = float(self._np.sqrt(self._np.mean(acceleration**2)))
            collision_frames = _collision_frames(
                acceleration, self.collision_spike_multiplier, self._np
            )
            path_efficiency_score = _path_efficiency(action, self._np)
            joint_stability_score = _joint_stability(action, timestamps, self._np)
            gripper_indices = _semantic_group_indices(
                episode,
                group_name="gripper",
                role="action",
                field=self.action_key,
            )
            if semantics is None:
                gripper_indices = (action_matrix.shape[1] - 1,)
            gripper = action_matrix[:, list(gripper_indices)] if gripper_indices else None
            gripper_consistency_score = _gripper_consistency(gripper, self._np)

            observation_indices: tuple[int, ...] = ()
            actuator_saturation_score = None
            trend_alignment_score = None
            trend_alignment_da: list[float] = []
            trend_alignment_lags: list[int] = []
            state_values = episode.fields.get(self.state_key)
            if state_values is not None:
                state_matrix = _as_matrix(state_values, self._np)
                if semantics is None:
                    start = self.motion_start or 0
                    state = _motion_slice(state_matrix, start, self.motion_end)
                    dimensions = min(action.shape[1], state.shape[1])
                    paired_action = action[:, :dimensions]
                    state = state[:, :dimensions]
                    observation_indices = tuple(range(start, start + dimensions))
                else:
                    paired_action_indices, selected_observation = _paired_semantic_indices(
                        episode, self.action_key, self.state_key
                    )
                    if selected_observation:
                        dimensions = min(len(paired_action_indices), len(selected_observation))
                        observation_indices = selected_observation[:dimensions]
                        paired_indices = paired_action_indices[:dimensions]
                        if max(observation_indices) >= state_matrix.shape[1]:
                            raise ValueError(
                                "dataset semantic observation index exceeds field width"
                            )
                        paired_action = action_matrix[:, list(paired_indices)]
                        state = state_matrix[:, list(observation_indices)]
                    else:
                        dimensions = 0
                if dimensions and len(paired_action) == len(state):
                    actuator_saturation_score = _actuator_saturation(
                        paired_action,
                        state,
                        self._np,
                    )
                    (
                        trend_alignment_score,
                        trend_alignment_da,
                        trend_alignment_lags,
                    ) = _trend_alignment(
                        paired_action,
                        state,
                        np=self._np,
                        delta_action=self.delta_action,
                        max_lag=TREND_ALIGNMENT_MAX_LAG,
                    )
            sudden_change_frames: list[int] = []
            sudden_change_score: float | None = None
            source_episode, components = detection_source or (
                episode,
                tuple((self.action_key, index) for index in indices),
            )
            start_frame = self._sudden_change_start(source_episode, len(action))
            valid_action = action[start_frame:]
            if len(valid_action) >= 5:
                floors = _dataset_detection_floors(source_episode, components, len(valid_action))
                hits, sudden_change_score = _sudden_change_detection(
                    valid_action,
                    motion_scale=self.sudden_change_motion_scale,
                    noise_scale=self.sudden_change_noise_scale,
                    quant_scale=self.sudden_change_quant_scale,
                    severity_threshold=self.sudden_change_severity_threshold,
                    np=self._np,
                    calibrated_floors=floors,
                    assess_first_frame=start_frame > 0,
                )
                sudden_change_frames = [start_frame + hit for hit in hits]
                if self.sudden_change_validity_key is not None:
                    result["sudden_change_evaluation_start_frame"] = start_frame
            quantile_bounds = None
            if semantics is not None:
                for group_name in ("arm_joint", "ee_pose"):
                    groups = [
                        group
                        for group in semantic_groups(episode, group_name)
                        if _group_indices(episode, group, "action", self.action_key)
                    ]
                    if groups:
                        quantile_bounds = self._side_bounds(
                            episode, group_name, groups[0].get("side"), indices
                        )
                        break
            if quantile_bounds is None:
                quantile_bounds = self._side_bounds(episode, "arm_joint", None, indices)
            if quantile_bounds is None:
                quantile_bounds = _dataset_quantile_bounds(
                    episode, self.action_key, indices, self._np
                )
            extreme_positions = tuple(range(len(indices)))
            dataset_results = episode.metadata.get("dataset_operator_results")
            format_result = (
                dataset_results.get("dataset_format_validation")
                if isinstance(dataset_results, Mapping)
                else None
            )
            is_simulation = (
                isinstance(format_result, Mapping) and format_result.get("is_simulation") is True
            )
            if self.exclude_simulation_gripper_from_extreme_value and is_simulation:
                gripper_set = set(gripper_indices)
                extreme_positions = tuple(
                    position for position, index in enumerate(indices) if index not in gripper_set
                )
            extreme_value_frames = []
            extreme_value_scope = "dataset" if quantile_bounds is not None else "episode"
            if extreme_positions:
                extreme_bounds = (
                    tuple(bound[list(extreme_positions)] for bound in quantile_bounds)
                    if quantile_bounds is not None
                    else None
                )
                extreme_value_frames = _extreme_value_frames(
                    action[:, list(extreme_positions)],
                    self._np,
                    quantile_bounds=extreme_bounds,
                )
            if is_simulation and not self.exclude_simulation_gripper_from_extreme_value:
                extra_gripper = tuple(index for index in gripper_indices if index not in indices)
                if extra_gripper:
                    gripper_frames = _extreme_value_frames(
                        action_matrix[:, list(extra_gripper)], self._np
                    )
                    extreme_value_frames = sorted(set(extreme_value_frames) | set(gripper_frames))
                    extreme_value_scope = "episode"
            static_frames = detect_static_frames(action, 0.5, self._np)
            result.update(
                success=True,
                selection_source=selection_source,
                action_indices=list(indices),
                frame_count=len(action),
                compared_dimensions=action.shape[1],
                used_timestamps=timestamps is not None,
                acceleration_rms=acceleration_rms,
                smoothness_score=float(self._np.exp(-acceleration_rms / self.smoothness_k)),
                path_efficiency_score=path_efficiency_score,
                collision_score=1.0 - len(collision_frames) / len(acceleration),
                collision_frames=collision_frames,
                joint_stability_score=joint_stability_score,
                gripper_indices=list(gripper_indices),
                gripper_consistency_score=gripper_consistency_score,
                observation_indices=list(observation_indices),
                actuator_saturation_score=actuator_saturation_score,
                sudden_change_score=sudden_change_score,
                sudden_change_frames=sudden_change_frames,
                trend_alignment_score=trend_alignment_score,
                trend_alignment_da=trend_alignment_da,
                trend_alignment_lags=trend_alignment_lags,
                extreme_value_score=(
                    1.0 - len(extreme_value_frames) / len(action) if extreme_positions else None
                ),
                extreme_value_frames=extreme_value_frames,
                extreme_value_scope=extreme_value_scope,
                static_score=1.0 - len(static_frames) / len(action),
                static_frames=static_frames,
            )
            score_keys = {
                "smoothness": "smoothness_score",
                "path_efficiency": "path_efficiency_score",
                "collision": "collision_score",
                "joint_stability": "joint_stability_score",
                "gripper_consistency": "gripper_consistency_score",
                "actuator_saturation": "actuator_saturation_score",
                "sudden_change": "sudden_change_score",
                "trend_alignment": "trend_alignment_score",
                "extreme_value": "extreme_value_score",
                "static": "static_score",
            }
            result["skipped_dimensions"] = [
                name for name, key in score_keys.items() if result[key] is None
            ]
            result["low_score_dimensions"] = [
                name
                for name, key in score_keys.items()
                if result[key] is not None and result[key] < 0.5
            ]
            valid_scores = [result[key] for key in score_keys.values() if result[key] is not None]
            result["aggregate_score"] = float(self._np.mean(valid_scores))
        except (KeyError, TypeError, ValueError) as error:
            result["error_message"] = str(error)
        self._record_result(episode, result)

    def _sudden_change_start(self, episode: Episode, frame_count: int) -> int:
        key = self.sudden_change_validity_key
        if key is None or key not in episode.fields:
            return 0
        values = episode.fields[key]
        message = f"{key} must be a boolean mask aligned to the original frames"
        try:
            mask = self._np.asarray(values)
        except (TypeError, ValueError) as error:
            raise EpisodeDataError(message) from error
        if mask.shape == (frame_count, 1):
            mask = mask[:, 0]
        if mask.shape != (frame_count,) or mask.dtype.kind != "b":
            raise EpisodeDataError(message)
        start = frame_count - int(self._np.count_nonzero(mask))
        if not mask[start:].all():
            raise EpisodeDataError(f"{key} must be an invalid prefix followed by a valid suffix")
        return start

    def _record_result(self, episode: Episode, result: dict[str, Any]) -> None:
        store_operator_result(episode, self.name, result)
        frame_count = result["frame_count"]
        store_frame_detections(
            episode,
            self.name,
            {
                "success": result["success"],
                "action_key": self.action_key,
                "frame_count": frame_count,
                "sudden_change_frames": frame_bitmap(frame_count, result["sudden_change_frames"]),
                "extreme_value_frames": frame_bitmap(frame_count, result["extreme_value_frames"]),
                "static_frames": frame_bitmap(frame_count, result["static_frames"]),
            },
        )
        episode.add_tag("action_trajectory_evaluated", stage_name=self.name)
        if result["success"]:
            episode.add_tag("action_trajectory_passed", stage_name=self.name)
        for key, tag in (
            ("collision_frames", "action_collision_detected"),
            ("sudden_change_frames", "action_sudden_change_detected"),
            ("extreme_value_frames", "action_extreme_value_detected"),
            ("static_frames", "action_static_detected"),
        ):
            if result[key]:
                episode.add_tag(tag, stage_name=self.name)
        for key, name in (
            ("smoothness_score", "action_smoothness_score"),
            ("path_efficiency_score", "action_path_efficiency_score"),
            ("collision_score", "action_collision_score"),
            ("joint_stability_score", "action_joint_stability_score"),
            ("gripper_consistency_score", "action_gripper_consistency_score"),
            ("actuator_saturation_score", "action_actuator_saturation_score"),
            ("sudden_change_score", "action_sudden_change_score"),
            ("trend_alignment_score", "action_trend_alignment_score"),
            ("extreme_value_score", "action_extreme_value_score"),
            ("static_score", "action_static_score"),
            ("aggregate_score", "action_quality_score"),
        ):
            if result[key] is not None:
                episode.record_score(name, result[key], stage_name=self.name)
        episode.record_attribute(
            "action_quality_frame_count", result["frame_count"], stage_name=self.name
        )
        episode.record_attribute(
            "action_quality_dimension_count",
            result["compared_dimensions"],
            stage_name=self.name,
        )
        episode.record_attribute(
            "action_extreme_value_scope",
            result["extreme_value_scope"],
            stage_name=self.name,
        )
        start_frame = result.get("sudden_change_evaluation_start_frame")
        if start_frame is not None:
            episode.record_attribute(
                SUDDEN_CHANGE_EVALUATION_START_KEY, start_frame, stage_name=self.name
            )
        episode.record_passed(self.name, f"frames={result['frame_count']}")

    def _score_semantic_sides(self, episode: Episode, result: dict[str, Any]) -> bool:
        group_name = "arm_joint"
        groups = [
            group
            for group in semantic_groups(episode, group_name)
            if semantic_components(episode, group, "action")
        ]
        if not groups:
            group_name = "ee_pose"
            groups = [
                group
                for group in semantic_groups(episode, group_name)
                if semantic_components(episode, group, "action")
            ]
        if not groups or self.motion_start is not None or self.motion_end is not None:
            return False

        side_reports: list[dict[str, Any]] = []
        all_action: list[int] = []
        all_observation: list[int] = []
        all_gripper: list[int] = []
        matrices: dict[str, Any] = {}
        side_counts: dict[Any, int] = {}
        for group in groups:
            side = group.get("side")
            side_index = side_counts.get(side, 0)
            side_counts[side] = side_index + 1
            selected = semantic_components(episode, group, "action")
            motion = _component_matrix(episode, selected, matrices, self._np)
            paired_action: tuple[tuple[str, int], ...] = ()
            paired_observation: tuple[tuple[str, int], ...] = ()
            for pair_group_name in ("arm_joint", "ee_pose"):
                pair_groups = (
                    [group]
                    if pair_group_name == group_name
                    else [
                        candidate
                        for candidate in semantic_groups(episode, pair_group_name)
                        if candidate.get("side") == side
                    ]
                )
                pairs = [_paired_components(episode, candidate) for candidate in pair_groups]
                paired_action = tuple(component for action, _ in pairs for component in action)
                paired_observation = tuple(
                    component for _, observation in pairs for component in observation
                )
                if paired_action:
                    break
            gripper = tuple(
                component
                for gripper_group in semantic_groups(episode, "gripper")
                if gripper_group.get("side") == side
                for component in semantic_components(episode, gripper_group, "action")
            )
            action_blocks = [motion]
            if paired_action:
                action_blocks.append(_component_matrix(episode, paired_action, matrices, self._np))
            if gripper:
                action_blocks.append(_component_matrix(episode, gripper, matrices, self._np))
            fields: dict[str, Any] = {self.action_key: self._np.column_stack(action_blocks)}
            if paired_observation:
                fields[self.state_key] = _component_matrix(
                    episode, paired_observation, matrices, self._np
                )
            if self.timestamp_key in episode.fields:
                fields[self.timestamp_key] = episode.fields[self.timestamp_key]
            motion_entry = {
                "col_name": self.action_key,
                "shape": [fields[self.action_key].shape[1]],
                "col_arr_idx": [0, len(selected)],
            }
            synthetic_group: dict[str, Any] = {
                "action": [{"pair_id": None, "data": [motion_entry]}],
            }
            synthetic_semantics: dict[str, Any] = {"arm_joint": [synthetic_group]}
            if paired_action:
                synthetic_semantics["ee_pose"] = [
                    {
                        "action": [
                            {
                                "pair_id": "paired",
                                "data": [
                                    {
                                        "col_name": self.action_key,
                                        "shape": [fields[self.action_key].shape[1]],
                                        "col_arr_idx": [
                                            len(selected),
                                            len(selected) + len(paired_action),
                                        ],
                                    }
                                ],
                            }
                        ],
                        "observation": [
                            {
                                "pair_id": "paired",
                                "data": [
                                    {
                                        "col_name": self.state_key,
                                        "shape": [len(paired_observation)],
                                        "col_arr_idx": [0, len(paired_observation)],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            if gripper:
                synthetic_semantics["gripper"] = [
                    {
                        "action": [
                            {
                                "pair_id": None,
                                "data": [
                                    {
                                        "col_name": self.action_key,
                                        "shape": [fields[self.action_key].shape[1]],
                                        "col_arr_idx": [
                                            len(selected) + len(paired_action),
                                            fields[self.action_key].shape[1],
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ]
            dataset_results: dict[str, Any] = {"dataset_semantic_parsing": synthetic_semantics}
            parent_results = episode.metadata.get("dataset_operator_results")
            format_result = (
                parent_results.get("dataset_format_validation")
                if isinstance(parent_results, Mapping)
                else None
            )
            if isinstance(format_result, Mapping) and format_result.get("is_simulation") is True:
                dataset_results["dataset_format_validation"] = {"is_simulation": True}
            bounds = self._side_bounds(
                episode, group_name, side, tuple(index for _, index in selected), side_index
            )
            if bounds is not None:
                dataset_results["action_trajectory_statistics"] = {
                    "success": True,
                    "action_key": self.action_key,
                    "action_indices": list(range(len(selected))),
                    "lower_bound": bounds[0].tolist(),
                    "upper_bound": bounds[1].tolist(),
                }
            clone = Episode(
                episode.ref,
                fields=fields,
                metadata={
                    "dataset_operator_results": dataset_results,
                    "_trajectory_semantic_projection": True,
                },
            )
            self._evaluate_episode(
                clone,
                detection_source=(episode, selected),
            )
            report = clone.metadata["operator_results"][self.name]
            if not report["success"]:
                raise ValueError(f"side {side!r}: {report['error_message']}")
            side_reports.append(
                {
                    **report,
                    "side": side,
                    "action_indices": [index for _, index in selected],
                    "observation_indices": [index for _, index in paired_observation],
                    "gripper_indices": [index for _, index in gripper],
                }
            )
            all_action.extend(index for _, index in selected)
            all_observation.extend(index for _, index in paired_observation)
            all_gripper.extend(index for _, index in gripper)

        if len(side_reports) == 1:
            result.update(side_reports[0])
            result["side_reports"] = []
            return True

        score_keys = {
            "smoothness": "smoothness_score",
            "path_efficiency": "path_efficiency_score",
            "collision": "collision_score",
            "joint_stability": "joint_stability_score",
            "gripper_consistency": "gripper_consistency_score",
            "actuator_saturation": "actuator_saturation_score",
            "sudden_change": "sudden_change_score",
            "trend_alignment": "trend_alignment_score",
            "extreme_value": "extreme_value_score",
            "static": "static_score",
        }
        for key in score_keys.values():
            valid = [report[key] for report in side_reports if report[key] is not None]
            result[key] = (
                (float(self._np.mean(valid)) if self.dual_arm_policy == "avg" else min(valid))
                if valid
                else None
            )
        if self.sudden_change_validity_key is not None:
            result["sudden_change_evaluation_start_frame"] = next(
                (
                    report["sudden_change_evaluation_start_frame"]
                    for report in side_reports
                    if report["sudden_change_score"] is not None
                ),
                None,
            )
        for key in (
            "collision_frames",
            "sudden_change_frames",
            "extreme_value_frames",
            "static_frames",
        ):
            result[key] = sorted({frame for report in side_reports for frame in report[key]})
        result["acceleration_rms"] = float(
            self._np.mean([report["acceleration_rms"] for report in side_reports])
        )
        result["trend_alignment_da"] = [
            value for report in side_reports for value in report["trend_alignment_da"]
        ]
        result["trend_alignment_lags"] = [
            value for report in side_reports for value in report["trend_alignment_lags"]
        ]
        result.update(
            success=True,
            selection_source="dataset_semantic_parsing",
            side_reports=side_reports,
            action_indices=list(dict.fromkeys(all_action)),
            observation_indices=list(dict.fromkeys(all_observation)),
            gripper_indices=list(dict.fromkeys(all_gripper)),
            frame_count=side_reports[0]["frame_count"],
            compared_dimensions=sum(report["compared_dimensions"] for report in side_reports),
            used_timestamps=any(report["used_timestamps"] for report in side_reports),
            extreme_value_scope=(
                "dataset"
                if all(report["extreme_value_scope"] == "dataset" for report in side_reports)
                else "episode"
            ),
            skipped_dimensions=[name for name, key in score_keys.items() if result[key] is None],
            low_score_dimensions=[
                name
                for name, key in score_keys.items()
                if result[key] is not None and result[key] < 0.5
            ],
        )
        valid_scores = [result[key] for key in score_keys.values() if result[key] is not None]
        result["aggregate_score"] = float(self._np.mean(valid_scores))
        return True

    def _side_bounds(
        self,
        episode: Episode,
        group_name: str,
        side: Any,
        indices: tuple[int, ...],
        side_index: int = 0,
    ) -> tuple[Any, Any] | None:
        entries = (
            []
            if episode.metadata.get("_trajectory_semantic_projection")
            else [
                entry
                for entry in self.external_quantile_bounds.get(group_name, [])
                if entry.get("side") == side and entry.get("source", "action") == "action"
            ]
        )
        if side_index < len(entries):
            entry = entries[side_index]
            stats = entry.get("stat", [])
            if len(stats) == len(indices):
                low = self._np.asarray([item["q01"] for item in stats], dtype=float)
                high = self._np.asarray([item["q99"] for item in stats], dtype=float)
                width = high - low
                return low - width, high + width
        results = episode.metadata.get("dataset_operator_results", {})
        report = results.get("action_trajectory_statistics", {})
        if report.get("success") is not True or report.get("action_key") != self.action_key:
            return None
        dataset = _dataset_side_bounds(report, group_name, side, side_index, indices, self._np)
        if dataset is not None:
            return dataset
        # aidata applies a pre-scanned band only when its width matches the scored
        # motion, so a side never inherits another side's differently shaped band.
        if "motion_dim" in report and len(indices) != report["motion_dim"]:
            return None
        source_indices = report.get("action_indices", [])
        try:
            positions = [source_indices.index(index) for index in indices]
            return (
                self._np.asarray(report["lower_bound"], dtype=float)[positions],
                self._np.asarray(report["upper_bound"], dtype=float)[positions],
            )
        except (ValueError, KeyError, IndexError, TypeError):
            return None


def _dataset_side_bounds(
    report: dict[str, Any],
    group_name: str,
    side: Any,
    side_index: int,
    indices: tuple[int, ...],
    np: Any,
) -> tuple[Any, Any] | None:
    """Resolve one side's band from the dataset pre-scan's provider-format stats."""

    groups = report.get("quantile_bounds")
    entries = groups.get(group_name) if isinstance(groups, dict) else None
    if not isinstance(entries, list):
        return None
    matching = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("side") == side
        and entry.get("source", "action") == "action"
    ]
    if side_index >= len(matching):
        return None
    stats = matching[side_index].get("stat")
    if not isinstance(stats, list) or len(stats) != len(indices):
        return None
    try:
        low = np.asarray([item["q01"] for item in stats], dtype=float)
        high = np.asarray([item["q99"] for item in stats], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    width = high - low
    return low - width, high + width


def _group_indices(episode: Episode, group: Any, role: str, field: str) -> tuple[int, ...]:
    return tuple(
        index for name, index in semantic_components(episode, group, role) if name == field
    )


def _component_matrix(
    episode: Episode,
    components: tuple[tuple[str, int], ...],
    matrices: dict[str, Any],
    np: Any,
) -> Any:
    columns = []
    for field, index in components:
        if field not in matrices:
            matrices[field] = _as_matrix(episode.fields[field], np)
        matrix = matrices[field]
        if index >= matrix.shape[1]:
            raise ValueError(f"dataset semantic index exceeds field width: {field}[{index}]")
        columns.append(matrix[:, index])
    if not columns:
        raise ValueError("dataset semantic group selects no dimensions")
    if len({len(column) for column in columns}) != 1:
        raise ValueError("dataset semantic fields have different frame counts")
    return np.column_stack(columns)


def _paired_components(
    episode: Episode, group: Any
) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
    observations = {
        pair["pair_id"]: semantic_components(episode, {"observation": [pair]}, "observation")
        for pair in group.get("observation", [])
        if pair.get("pair_id") is not None
    }
    actions: list[tuple[str, int]] = []
    states: list[tuple[str, int]] = []
    for pair in group.get("action", []):
        pair_id = pair.get("pair_id")
        if pair_id not in observations:
            continue
        action = semantic_components(episode, {"action": [pair]}, "action")
        observation = observations[pair_id]
        dimensions = min(len(action), len(observation))
        actions.extend(action[:dimensions])
        states.extend(observation[:dimensions])
    return tuple(actions), tuple(states)


def _pair_indices(
    episode: Episode, group: Any, role: str, field: str
) -> dict[str, tuple[int, ...]]:
    selected: dict[str, list[int]] = {}
    for pair in group.get(role, []):
        pair_id = pair.get("pair_id")
        if pair_id is None:
            continue
        for entry in pair["data"]:
            if resolve_source_name(episode, entry["col_name"]) == field:
                selected.setdefault(pair_id, []).extend(flat_indices(entry))
    return {pair_id: tuple(indices) for pair_id, indices in selected.items()}


def _paired_semantic_indices(
    episode: Episode, action_key: str, state_key: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    for name in ("arm_joint", "ee_pose"):
        action: dict[str, tuple[int, ...]] = {}
        observation: dict[str, tuple[int, ...]] = {}
        for group in semantic_groups(episode, name):
            action.update(_pair_indices(episode, group, "action", action_key))
            observation.update(_pair_indices(episode, group, "observation", state_key))
        if action:
            return (
                tuple(
                    index
                    for pair_id, indices in action.items()
                    if pair_id in observation
                    for index in indices
                ),
                tuple(
                    index
                    for pair_id in action
                    if pair_id in observation
                    for index in observation[pair_id]
                ),
            )
    return (), ()


def _validate_motion_slice(start: int | None, end: int | None) -> None:
    if start is not None and (not isinstance(start, int) or isinstance(start, bool) or start < 0):
        raise ValueError("motion_start must be null or a non-negative integer")
    effective_start = start or 0
    if end is not None and (
        not isinstance(end, int) or isinstance(end, bool) or end <= effective_start
    ):
        raise ValueError("motion_end must be null or an integer greater than motion_start")


def _as_matrix(values: Any, np: Any) -> Any:
    result = np.asarray(values, dtype=float)
    if result.ndim == 1:
        result = result[:, None]
    elif result.ndim > 2:
        result = result.reshape(result.shape[0], -1)
    if result.ndim != 2 or not len(result):
        raise ValueError("field must contain a non-empty numeric sequence")
    if not bool(np.isfinite(result).all()):
        raise ValueError("field contains NaN or Inf")
    return result


def _motion_slice(values: Any, start: int, end: int | None) -> Any:
    result = values[:, start:end]
    if result.shape[1] < 1:
        raise ValueError("motion slice selects no dimensions")
    return result


def _timestamps(values: Any, frame_count: int, np: Any) -> Any | None:
    if values is None:
        return None
    result = np.asarray(values, dtype=float)
    if result.ndim == 2 and result.shape[1] == 1:
        result = result[:, 0]
    if result.ndim != 1 or len(result) != frame_count:
        return None
    if not bool(np.isfinite(result).all()):
        raise ValueError("timestamp field contains NaN or Inf")
    return result


def _acceleration(action: Any, timestamps: Any | None, np: Any) -> Any:
    if timestamps is None:
        return np.diff(action, n=2, axis=0)
    delta = np.maximum(np.diff(timestamps), 1e-9)
    velocity = np.diff(action, axis=0) / delta[:, None]
    return np.diff(velocity, axis=0) / delta[:-1, None]


def _semantic_group_indices(
    episode: Episode,
    *,
    group_name: str,
    role: str,
    field: str,
) -> tuple[int, ...]:
    selected: list[int] = []
    for group in semantic_groups(episode, group_name):
        selected.extend(
            index
            for component_field, index in semantic_components(episode, group, role)
            if component_field == field
        )
    return tuple(dict.fromkeys(selected))


def _path_efficiency(action: Any, np: Any) -> float | None:
    path_length = float(np.sum(np.linalg.norm(np.diff(action, axis=0), axis=1)))
    if path_length < 1e-9:
        return None
    straight_line = float(np.linalg.norm(action[-1] - action[0]))
    return float(np.clip(straight_line / path_length, 0.0, 1.0))


def _joint_stability(action: Any, timestamps: Any | None, np: Any) -> float | None:
    if timestamps is None:
        window = action[-max(2, int(len(action) * 0.2)) :]
    else:
        window = action[timestamps >= timestamps[-1] - STABILITY_WINDOW_SECONDS]
    if len(window) < 2:
        return None
    mean_std = float(np.mean(np.std(window, axis=0)))
    return float(np.exp(-mean_std / STABILITY_DECAY_SIGMA))


def _gripper_consistency(gripper: Any | None, np: Any) -> float | None:
    if gripper is None or len(gripper) < 2:
        return None
    commands = gripper[:, 0] if gripper.ndim == 2 else gripper
    if float(np.std(commands)) < 1e-9:
        return 1.0
    closed = commands >= GRIPPER_CLOSED_THRESHOLD
    consistency = float(np.mean(closed[:-1] == closed[1:]))
    return float(np.clip((consistency - 0.1) / 0.9, 0.0, 1.0))


def _actuator_saturation(action: Any, state: Any, np: Any) -> float:
    deviation = np.abs(action[:-1] - state[1:])
    saturation_ratio = float(np.mean(np.any(deviation > ACTUATOR_SATURATION_THRESHOLD, axis=1)))
    return float(np.exp(-ACTUATOR_SATURATION_PENALTY * saturation_ratio))


def _collision_frames(acceleration: Any, multiplier: float, np: Any) -> list[int]:
    absolute = np.abs(acceleration)
    threshold = multiplier * np.median(absolute, axis=0, keepdims=True)
    flagged = np.any(absolute > threshold, axis=1)
    return [int(index) + 1 for index in np.flatnonzero(flagged)]


def _robust_sigma(values: Any, np: Any) -> float:
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def _smooth_trend(values: Any, np: Any) -> Any:
    signal = import_module("scipy.signal")
    result = values.astype(float)
    frame_count = len(result)
    kernel = min(5, frame_count if frame_count % 2 else frame_count - 1)
    if kernel >= 3:
        result = signal.medfilt(signal.medfilt(result, kernel_size=kernel), kernel_size=kernel)
    window = min(11, frame_count if frame_count % 2 else frame_count - 1)
    if window >= 5:
        result = signal.savgol_filter(
            result,
            window_length=window,
            polyorder=min(3, window - 1),
        )
    return result


def _dataset_detection_floors(
    episode: Episode,
    components: tuple[tuple[str, int], ...],
    frame_count: int,
) -> tuple[float, ...]:
    if frame_count < 5:
        return ()
    name = "short_sequence_jerk_floor" if frame_count <= 6 else "quantization_step_floor"
    results = episode.metadata.get("dataset_operator_results", {})
    report = results.get("action_trajectory_statistics", {})
    profile = report.get(name)
    if (
        report.get("success") is not True
        or not profile
        or profile["fps"] != episode.metadata.get("fps")
    ):
        return ()
    columns = {
        resolve_source_name(episode, source): values
        for source, values in profile["columns"].items()
    }
    return tuple(columns.get(field, {}).get(str(index), 0.0) for field, index in components)


def _sudden_change_detection(
    action: Any,
    *,
    motion_scale: float,
    noise_scale: float,
    quant_scale: float,
    severity_threshold: float,
    np: Any,
    calibrated_floors: tuple[float, ...] = (),
    assess_first_frame: bool = False,
) -> tuple[list[int], float]:
    """Score the strongest confirmed event and return confirmed frames across joints."""
    frame_count = len(action)
    peak = 0.0
    flagged = np.zeros(frame_count, dtype=bool)
    for dimension in range(action.shape[1]):
        raw = action[:, dimension].astype(float)
        residual = np.abs(raw - _smooth_trend(raw, np))
        acceleration = np.zeros(frame_count)
        acceleration[1:-1] = np.abs(np.diff(raw, n=2))
        jerk = np.zeros(frame_count)
        jerk[2 : frame_count - 1] = np.abs(np.diff(raw, n=3))
        deadzone = quant_scale * _quantization_step(raw, motion_scale, np)
        floor = calibrated_floors[dimension] if calibrated_floors else 0.0
        if frame_count > 6 and deadzone == 0.0:
            deadzone = floor
        excluded = _isolated_step_frames(raw, motion_scale, np)
        jerk_floor = max(deadzone, floor) if frame_count <= 6 else deadzone
        # Smoothing and differencing spread a brief jump across adjacent samples.
        residual_ratio, acceleration_ratio, jerk_ratio = (
            _motion_ratio(signal, trim, motion_scale, noise_scale, floor, excluded, np)
            for signal, trim, floor in (
                (residual, 3, deadzone),
                (acceleration, 2, deadzone),
                (jerk, 3, jerk_floor),
            )
        )
        derivative_ratio = np.maximum(acceleration_ratio, jerk_ratio)
        if assess_first_frame:
            # The first three valid samples give one-sided second-difference evidence.
            derivative_ratio[0] = acceleration_ratio[1]
        severity = np.where(
            (residual_ratio > 1.0) & (derivative_ratio > 1.0),
            np.maximum(residual_ratio, derivative_ratio),
            0.0,
        )
        flagged |= severity > severity_threshold
        peak = max(peak, float(severity.max()))
    score = min(1.0, severity_threshold / peak) if peak > 0 else 1.0
    return [int(index) for index in np.flatnonzero(flagged)], score


def _neighboring_motion(signal: Any, gap: int, np: Any) -> Any:
    width = SUDDEN_CHANGE_CONTEXT_FRAMES
    radius = gap + width
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(signal, radius), 2 * radius + 1)
    return np.maximum(np.median(windows[:, :width], axis=1), np.median(windows[:, -width:], axis=1))


def _quantization_step(raw: Any, motion_scale: float, np: Any) -> float:
    signed_steps = np.diff(raw)
    steps = np.abs(signed_steps)
    isolated = steps > motion_scale * _neighboring_motion(steps, gap=1, np=np) + SUDDEN_CHANGE_EPS
    reversals = (
        isolated[:-1]
        & isolated[1:]
        & (np.signbit(signed_steps[:-1]) != np.signbit(signed_steps[1:]))
    )
    excluded = np.zeros(len(steps), dtype=bool)
    excluded[:-1] |= reversals
    excluded[1:] |= reversals
    background = steps[(steps > 1e-12) & ~excluded]
    # An isolated jump or an out-and-back spike cannot establish a quantization scale.
    return (
        float(np.percentile(background, SUDDEN_CHANGE_QUANT_PERCENTILE * 100))
        if len(background) >= 2
        else 0.0
    )


def _isolated_step_frames(raw: Any, motion_scale: float, np: Any) -> Any:
    """Mark frames near an isolated step so a discontinuity cannot set the motion scale."""
    steps = np.abs(np.diff(raw))
    isolated = steps > motion_scale * _neighboring_motion(steps, gap=1, np=np) + SUDDEN_CHANGE_EPS
    frames = np.zeros(len(raw), dtype=bool)
    frames[:-1] |= isolated
    frames[1:] |= isolated
    radius = SUDDEN_CHANGE_NONZERO_EXCLUDE_RADIUS
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(frames, radius), 2 * radius + 1)
    return windows.any(axis=1)


def _nonzero_motion_scale(signal: Any, excluded: Any, np: Any) -> float:
    """High quantile of nonzero background samples with a minimum support count.

    A quantile over all samples is diluted by a static majority, while a quantile
    over too few samples lets an isolated jump establish its own threshold. Samples
    near an isolated step are excluded, and at least ``SUDDEN_CHANGE_MIN_SUPPORT``
    nonzero samples are required, so sustained brief motion raises the threshold but
    an isolated spike cannot mask itself.
    """
    nonzero = np.sort(signal[(signal > 1e-12) & ~excluded])
    if len(nonzero) < SUDDEN_CHANGE_MIN_SUPPORT:
        return 0.0
    rank = max(
        SUDDEN_CHANGE_MIN_SUPPORT,
        int(np.ceil((1.0 - SUDDEN_CHANGE_NONZERO_QUANTILE) * len(nonzero))),
    )
    return float(nonzero[-min(rank, len(nonzero))])


def _motion_ratio(
    signal: Any,
    trim: int,
    motion_scale: float,
    noise_scale: float,
    deadzone: float,
    excluded: Any,
    np: Any,
) -> Any:
    cutoff = len(signal) - trim
    background = np.partition(signal, cutoff - 1)[:cutoff]
    episode_motion = float(np.percentile(background, SUDDEN_CHANGE_MOTION_QUANTILE * 100))
    local_motion = _neighboring_motion(signal, gap=2, np=np)
    nonzero_motion = _nonzero_motion_scale(signal, excluded, np)
    threshold = np.maximum(
        motion_scale * np.maximum(np.maximum(episode_motion, local_motion), nonzero_motion),
        max(noise_scale * _robust_sigma(signal, np), deadzone),
    )
    return signal / (threshold + SUDDEN_CHANGE_EPS)


def _trend_alignment(
    action: Any,
    state: Any,
    *,
    np: Any,
    delta_action: bool,
    max_lag: int,
) -> tuple[float | None, list[float], list[int]]:
    if len(action) < max_lag * 2 + 4:
        return None, [], []
    action_values = np.cumsum(action, axis=0) if delta_action else action
    scores: list[float] = []
    lags: list[int] = []
    for dimension in range(action_values.shape[1]):
        action_dimension = np.diff(_smooth_trend(action_values[:, dimension], np))
        state_dimension = np.diff(_smooth_trend(state[:, dimension], np))
        deadzone = TREND_ALIGNMENT_DEADZONE_SIGMA * max(
            _robust_sigma(action_dimension, np), _robust_sigma(state_dimension, np)
        )
        active = (np.abs(action_dimension) > deadzone) & (np.abs(state_dimension) > deadzone)
        if float(np.mean(active)) < TREND_ALIGNMENT_MIN_ACTIVE_RATIO:
            scores.append(-1.0)
            lags.append(0)
            continue
        lag = _best_lag(action_dimension, state_dimension, np=np, max_lag=max_lag)
        aligned_action, aligned_state = _align(action_dimension, state_dimension, lag)
        aligned_active = (np.abs(aligned_action) > deadzone) & (np.abs(aligned_state) > deadzone)
        if float(np.mean(aligned_active)) < TREND_ALIGNMENT_MIN_ACTIVE_RATIO:
            scores.append(-1.0)
            lags.append(lag)
            continue
        scores.append(
            float(
                np.mean(
                    np.sign(aligned_action[aligned_active])
                    == np.sign(aligned_state[aligned_active])
                )
            )
        )
        lags.append(lag)
    valid_scores = [score for score in scores if score >= 0]
    return (
        float(min(valid_scores)) if valid_scores else None,
        [round(score, 4) for score in scores],
        lags,
    )


def _best_lag(action: Any, state: Any, *, np: Any, max_lag: int) -> int:
    best_lag = 0
    best_score = float("-inf")
    for lag in range(-max_lag, max_lag + 1):
        aligned_action, aligned_state = _align(action, state, lag)
        if len(aligned_action) < 4:
            continue
        centered_action = aligned_action - np.mean(aligned_action)
        centered_state = aligned_state - np.mean(aligned_state)
        denominator = float(np.linalg.norm(centered_action) * np.linalg.norm(centered_state))
        if denominator == 0:
            continue
        score = float(np.dot(centered_action, centered_state) / denominator)
        if score > best_score:
            best_lag = lag
            best_score = score
    return best_lag


def _align(action: Any, state: Any, lag: int) -> tuple[Any, Any]:
    if lag >= 0:
        return action[: len(action) - lag] if lag else action, state[lag:]
    return action[-lag:], state[: len(state) + lag]


def _dataset_quantile_bounds(
    episode: Episode,
    action_key: str,
    indices: tuple[int, ...],
    np: Any,
) -> tuple[Any, Any] | None:
    results = episode.metadata.get("dataset_operator_results")
    if not isinstance(results, dict):
        return None
    report = results.get("action_trajectory_statistics")
    if (
        not isinstance(report, dict)
        or report.get("success") is not True
        or report.get("action_key") != action_key
        or report.get("action_indices") != list(indices)
    ):
        return None
    lower = np.asarray(report.get("lower_bound"), dtype=float)
    upper = np.asarray(report.get("upper_bound"), dtype=float)
    if lower.shape != (len(indices),) or upper.shape != lower.shape:
        return None
    return lower, upper


def _extreme_value_frames(
    action: Any,
    np: Any,
    *,
    quantile_bounds: tuple[Any, Any] | None = None,
) -> list[int]:
    if quantile_bounds is None:
        low = np.quantile(action, EXTREME_VALUE_LOW_QUANTILE, axis=0)
        high = np.quantile(action, EXTREME_VALUE_HIGH_QUANTILE, axis=0)
        width = high - low
        lower, upper = low - width, high + width
    else:
        lower, upper = quantile_bounds
    flagged = np.any((action < lower) | (action > upper), axis=1)
    return [int(index) for index in np.flatnonzero(flagged)]
