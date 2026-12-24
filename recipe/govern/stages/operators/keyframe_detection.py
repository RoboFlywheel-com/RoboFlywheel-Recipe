"""Episode trajectory keyframes using the aidata v2 detection rules."""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.governance.annotation import DerivationProducer
from recipe.govern.stages.operators._dataset_semantics import (
    dataset_semantics,
    semantic_groups,
    semantic_streams,
)
from recipe.govern.stages.semantic_mapping import semantic_components


def _event_starts(indices: list[int], gap: int) -> list[int]:
    kept: list[int] = []
    for index in indices:
        if not kept or index - kept[-1] >= gap:
            kept.append(index)
    return kept


def detect_static_frames(motion: Any, threshold_ratio: float, np: Any) -> list[int]:
    delta = np.diff(motion, axis=0)
    window = min(7, len(delta) if len(delta) % 2 else len(delta) - 1)
    if window >= 3:
        delta = import_module("scipy.signal").savgol_filter(
            delta, window, min(3, window - 1), axis=0
        )
    normalized = delta / (np.max(np.abs(delta), axis=0, keepdims=True) + 1e-8)
    change = np.mean(np.abs(normalized), axis=1)
    below = change < np.median(change) * threshold_ratio
    indices = np.arange(len(change))
    starts = np.maximum(0, indices - 5)
    ends = np.minimum(len(change), indices + 6)
    prefix = np.concatenate(([0], np.cumsum(below)))
    candidates = np.flatnonzero((prefix[ends] - prefix[starts]) / (ends - starts) >= 0.8)
    if not len(candidates):
        return []
    groups = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    return [int((group[0] + group[-1]) // 2 + 1) for group in groups]


@component(name="video_keyframe_detection", kind=ComponentKind.OPERATOR, inject=())
class VideoKeyframeDetectionOperator(Operator):
    """Detect static, gripper and hand events from Episode action/state fields."""

    @staticmethod
    def validate_configuration(
        *,
        stream: str | None = None,
        action_key: str = "action",
        state_key: str = "observation.state",
        static_threshold_ratio: float = 0.5,
        gripper_threshold: float = 0.8,
        hands_change_threshold_ratio: float = 0.3,
        protect_gripper_keyframes: bool = False,
        gripper_protect_radius: int = 3,
    ) -> None:
        for name, value in (
            ("stream", stream),
            ("action_key", action_key),
            ("state_key", state_key),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string")
        for name, threshold in (
            ("static_threshold_ratio", static_threshold_ratio),
            ("gripper_threshold", gripper_threshold),
            ("hands_change_threshold_ratio", hands_change_threshold_ratio),
        ):
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold)
                or not 0 < threshold <= 1
            ):
                raise ValueError(f"{name} must be in (0, 1]")
        if not isinstance(protect_gripper_keyframes, bool):
            raise TypeError("protect_gripper_keyframes must be a boolean")
        if (
            isinstance(gripper_protect_radius, bool)
            or not isinstance(gripper_protect_radius, int)
            or gripper_protect_radius < 0
        ):
            raise ValueError("gripper_protect_radius must be a non-negative integer")

    def __init__(
        self,
        *,
        stream: str | None = None,
        action_key: str = "action",
        state_key: str = "observation.state",
        static_threshold_ratio: float = 0.5,
        gripper_threshold: float = 0.8,
        hands_change_threshold_ratio: float = 0.3,
        protect_gripper_keyframes: bool = False,
        gripper_protect_radius: int = 3,
    ) -> None:
        VideoKeyframeDetectionOperator.validate_configuration(
            stream=stream,
            action_key=action_key,
            state_key=state_key,
            static_threshold_ratio=static_threshold_ratio,
            gripper_threshold=gripper_threshold,
            hands_change_threshold_ratio=hands_change_threshold_ratio,
            protect_gripper_keyframes=protect_gripper_keyframes,
            gripper_protect_radius=gripper_protect_radius,
        )
        try:
            self._np = import_module("numpy")
            import_module("scipy.signal")
        except ModuleNotFoundError as error:
            raise ConfigurationError(
                "video_keyframe_detection requires the 'lerobot' extra"
            ) from error

        super().__init__(
            name="video_keyframe_detection",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.stream = stream
        self.action_key = action_key
        self.state_key = state_key
        self.static_threshold_ratio = float(static_threshold_ratio)
        self.gripper_threshold = float(gripper_threshold)
        self.hands_change_threshold_ratio = float(hands_change_threshold_ratio)
        self.protect_gripper_keyframes = protect_gripper_keyframes
        self.gripper_protect_radius = gripper_protect_radius
        self.producer = DerivationProducer.from_parameters(
            name=self.name,
            version="2",
            parameters={
                "stream": stream,
                "action_key": action_key,
                "state_key": state_key,
                "static_threshold_ratio": self.static_threshold_ratio,
                "gripper_threshold": self.gripper_threshold,
                "hands_change_threshold_ratio": self.hands_change_threshold_ratio,
                "protect_gripper_keyframes": protect_gripper_keyframes,
                "gripper_protect_radius": gripper_protect_radius,
                "savgol_window_length": 7,
                "savgol_polyorder": 3,
                "static_window_size": 5,
                "static_window_ratio": 0.8,
                "gripper_n_frames": 3,
                "hands_n_frames": 3,
            },
        )

    def _field_matrix(self, episode: Episode, key: str) -> Any | None:
        if key not in episode.fields:
            return None
        try:
            matrix = self._np.asarray(episode.fields[key], dtype=self._np.float64)
        except (TypeError, ValueError) as error:
            raise EpisodeDataError(f"trajectory field {key!r} is not numeric") from error
        if matrix.ndim == 1:
            matrix = matrix[:, None]
        if matrix.ndim != 2 or not matrix.shape[1] or not self._np.isfinite(matrix).all():
            raise EpisodeDataError(f"trajectory field {key!r} must be a finite matrix")
        return matrix

    def _semantic_matrix(self, episode: Episode, name: str, role: str) -> Any | None:
        components = [
            component
            for group in semantic_groups(episode, name)
            for component in semantic_components(episode, group, role)
        ]
        if not components:
            return None
        columns = []
        for field, index in components:
            matrix = self._field_matrix(episode, field)
            if matrix is None or index >= matrix.shape[1]:
                raise EpisodeDataError(f"semantic {name!r} references missing trajectory data")
            columns.append(matrix[:, index])
        if len({len(column) for column in columns}) != 1:
            raise EpisodeDataError(f"semantic {name!r} fields have different frame counts")
        return self._np.column_stack(columns)

    def _trajectory(self, episode: Episode) -> tuple[Any, Any | None, Any | None]:
        semantic = dataset_semantics(episode)
        motion = next(
            (
                matrix
                for role, group in (
                    ("action", "arm_joint"),
                    ("action", "ee_pose"),
                    ("observation", "arm_joint"),
                    ("observation", "ee_pose"),
                )
                if (matrix := self._semantic_matrix(episode, group, role)) is not None
            ),
            None,
        )
        action = (
            self._field_matrix(episode, self.action_key)
            if motion is None or semantic is None
            else None
        )
        if motion is None:
            motion = action if action is not None else self._field_matrix(episode, self.state_key)
        if motion is None or len(motion) < 2:
            raise EpisodeDataError("keyframe detection requires at least two action/state frames")
        gripper = self._semantic_matrix(episode, "gripper", "action")
        if gripper is None:
            gripper = self._semantic_matrix(episode, "gripper", "observation")
        if gripper is None and semantic is None and action is not None:
            gripper = action[:, -1:]
        hands = self._semantic_matrix(episode, "hands", "action")
        if hands is None:
            hands = self._semantic_matrix(episode, "hands", "observation")
        for name, matrix in (("gripper", gripper), ("hands", hands)):
            if matrix is not None and len(matrix) != len(motion):
                raise EpisodeDataError(f"{name} and motion have different frame counts")
        return motion, gripper, hands

    def _static_frames(self, motion: Any) -> list[int]:
        return detect_static_frames(motion, self.static_threshold_ratio, self._np)

    def _gripper_frames(self, gripper: Any | None) -> tuple[list[int], list[int]]:
        if gripper is None:
            return [], []
        np = self._np
        opened: list[int] = []
        closed: list[int] = []
        for column in gripper.T:
            dim_opened: list[int] = []
            dim_closed: list[int] = []
            normalized = (column - np.min(column)) / (np.max(column) - np.min(column) + 1e-8)
            for index in range(3, len(column) - 3):
                before = np.mean(normalized[index - 3 : index])
                after = np.mean(normalized[index : index + 3])
                if before > self.gripper_threshold > after:
                    dim_opened.append(index)
                if before < self.gripper_threshold < after:
                    dim_closed.append(index)
            opened.extend(_event_starts(dim_opened, 6))
            closed.extend(_event_starts(dim_closed, 6))
        return sorted(set(opened)), sorted(set(closed))

    def _hands_frames(self, hands: Any | None) -> list[int]:
        if hands is None or len(hands) < 7:
            return []
        np = self._np
        cumulative = np.vstack((np.zeros((1, hands.shape[1])), np.cumsum(hands, axis=0)))
        indices = np.arange(3, len(hands) - 3)
        change = np.abs(
            (cumulative[indices + 3] - cumulative[indices]) / 3
            - (cumulative[indices] - cumulative[indices - 3]) / 3
        )
        max_change = float(np.max(change))
        if max_change <= 1e-12:
            return []
        events = indices[np.any(change > max_change * self.hands_change_threshold_ratio, axis=1)]
        return _event_starts(events.tolist(), 6)

    def process_episode(self, episode: Episode) -> None:
        motion, gripper, hands = self._trajectory(episode)
        frame_count = len(motion)
        if episode.ref.frame_count is not None and frame_count != episode.ref.frame_count:
            raise EpisodeDataError("trajectory frame count does not match Episode frame count")
        fps = episode.metadata.get("fps")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise EpisodeDataError("keyframe detection requires a finite positive fps")
        streams = semantic_streams(episode, "main") if self.stream is None else ()
        stream = self.stream or (streams[0] if streams else next(iter(sorted(episode.media)), None))
        if stream is None or stream not in episode.media:
            raise EpisodeDataError("keyframe detection requires a selected video stream")
        static = self._static_frames(motion)
        opened, closed = self._gripper_frames(gripper)
        if self.protect_gripper_keyframes:
            protected = {
                index
                for event in (*opened, *closed)
                for index in range(
                    event - self.gripper_protect_radius,
                    event + self.gripper_protect_radius + 1,
                )
            }
            static = [index for index in static if index not in protected]
        detected = {
            "static_frames": static,
            "gripper_open_frames": opened,
            "gripper_close_frames": closed,
            "hands_change_frames": self._hands_frames(hands),
        }
        sorted_events = sorted(
            (
                (index, name.removesuffix("_frames"))
                for name, indices in detected.items()
                for index in indices
            ),
            key=lambda event: event[0],
        )
        events = [{"frame_index": index, "type": event_type} for index, event_type in sorted_events]
        boundaries = sorted({index for index, _ in sorted_events if 0 < index < frame_count})
        total = len(events)
        store_operator_result(
            episode,
            self.name,
            {
                "stream": stream,
                "fps": float(fps),
                "frame_count": frame_count,
                **detected,
                "total_keyframes": total,
                "keyframe_ratio": total / frame_count,
                "all_keyframes_sorted": events,
                "keyframe_indices": boundaries,
                "keyframe_timestamps": [index / fps for index in boundaries],
                "events": events,
                "producer": self.producer.to_dict(),
            },
        )
        episode.record_passed(self.name, f"keyframes={len(boundaries)}; stream={stream}")
