"""Structure-preserving Savitzky-Golay and SO(3) smoothing for 200-D MANO."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from recipe.common.core import Episode
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component

UNIFIED_DIM = 200
SLOTS = {
    "right_wrist_pos": (0, 3),
    "right_wrist_rot": (3, 6),
    "left_wrist_pos": (9, 12),
    "left_wrist_rot": (12, 15),
    "right_beta": (90, 100),
    "left_beta": (100, 110),
    "right_theta": (110, 155),
    "left_theta": (155, 200),
}
ACTION_SLOT_NAMES = (
    "right_wrist_pos",
    "right_wrist_rot",
    "left_wrist_pos",
    "left_wrist_rot",
    "right_theta",
    "left_theta",
)
DEFAULT_SAVGOL_WINDOW = 15
DEFAULT_SAVGOL_POLYORDER = 3
DEFAULT_SLERP_SIGMA = 4.0


def savgol_euclidean(
    values: Any,
    window: int = DEFAULT_SAVGOL_WINDOW,
    polyorder: int = DEFAULT_SAVGOL_POLYORDER,
) -> Any:
    np = import_module("numpy")
    savgol_filter = import_module("scipy.signal").savgol_filter
    values = np.asarray(values, dtype=np.float64)
    actual_window = min(int(window), len(values))
    if actual_window % 2 == 0:
        actual_window -= 1
    if actual_window < 3 or actual_window <= polyorder:
        return values.copy()
    return savgol_filter(values, actual_window, polyorder, axis=0)


def gaussian_slerp_rotvec(
    rotation_vectors: Any,
    sigma: float = DEFAULT_SLERP_SIGMA,
    radius: int | None = None,
) -> Any:
    np = import_module("numpy")
    rotation = import_module("scipy.spatial.transform").Rotation
    rotation_vectors = np.asarray(rotation_vectors, dtype=np.float64)
    if len(rotation_vectors) < 3:
        return rotation_vectors.copy()
    if sigma <= 0:
        raise ValueError("slerp sigma must be positive")
    radius = int(np.ceil(3 * sigma)) if radius is None else int(radius)
    rotations = rotation.from_rotvec(rotation_vectors)
    smoothed = np.zeros_like(rotation_vectors)
    for index in range(len(rotation_vectors)):
        start = max(0, index - radius)
        end = min(len(rotation_vectors), index + radius + 1)
        neighbors = np.arange(start, end)
        weights = np.exp(-0.5 * ((neighbors - index) / sigma) ** 2)
        smoothed[index] = rotations[start:end].mean(weights=weights).as_rotvec()
    return smoothed


def smooth_mano_200_sgslerp(
    states: Any,
    window: int = DEFAULT_SAVGOL_WINDOW,
    polyorder: int = DEFAULT_SAVGOL_POLYORDER,
    sigma: float = DEFAULT_SLERP_SIGMA,
) -> Any:
    np = import_module("numpy")
    states = np.asarray(states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != UNIFIED_DIM:
        raise ValueError(f"Expected (T, {UNIFIED_DIM}) state, got {states.shape}")
    if len(states) < 3:
        return states.copy()
    output = states.copy()
    for name in ("right_wrist_pos", "left_wrist_pos"):
        start, end = SLOTS[name]
        output[:, start:end] = savgol_euclidean(states[:, start:end], window, polyorder)
    for name in ("right_wrist_rot", "left_wrist_rot"):
        start, end = SLOTS[name]
        output[:, start:end] = gaussian_slerp_rotvec(states[:, start:end], sigma)
    for name in ("right_theta", "left_theta"):
        start, end = SLOTS[name]
        for rotation_start in range(start, end, 3):
            output[:, rotation_start : rotation_start + 3] = gaussian_slerp_rotvec(
                states[:, rotation_start : rotation_start + 3], sigma
            )
    return output


def derive_next_absolute_action(states: Any) -> Any:
    np = import_module("numpy")
    states = np.asarray(states)
    if states.ndim != 2 or states.shape[1] != UNIFIED_DIM:
        raise ValueError(f"Expected (T, {UNIFIED_DIM}) state, got {states.shape}")
    actions = np.zeros_like(states)
    if len(states):
        for name in ACTION_SLOT_NAMES:
            start, end = SLOTS[name]
            actions[:-1, start:end] = states[1:, start:end]
            actions[-1, start:end] = states[-1, start:end]
    return actions


@component(name="mano_sgslerp", kind=ComponentKind.OPERATOR)
class ManoSGSlerpOperator(Operator):
    """Smooth existing 200-D MANO state and rebuild next-absolute actions."""

    @staticmethod
    def validate_configuration(
        *,
        state_key: str = "observation.state",
        action_key: str = "action",
        action_mode: str = "next_absolute",
        savgol_window: int = DEFAULT_SAVGOL_WINDOW,
        savgol_polyorder: int = DEFAULT_SAVGOL_POLYORDER,
        slerp_sigma: float = DEFAULT_SLERP_SIGMA,
    ) -> None:
        if not isinstance(state_key, str) or not state_key:
            raise ValueError("state_key must be a non-empty string")
        if not isinstance(action_key, str) or not action_key:
            raise ValueError("action_key must be a non-empty string")
        if not isinstance(action_mode, str) or not action_mode:
            raise ValueError("action_mode must be a non-empty string")
        if not isinstance(savgol_window, int) or isinstance(savgol_window, bool):
            raise ValueError("savgol_window must be an integer")
        if not isinstance(savgol_polyorder, int) or isinstance(savgol_polyorder, bool):
            raise ValueError("savgol_polyorder must be an integer")
        if savgol_window <= 0 or savgol_polyorder < 0:
            raise ValueError("Savitzky-Golay window must be positive and polyorder non-negative")
        if not isinstance(slerp_sigma, (int, float)) or isinstance(slerp_sigma, bool):
            raise ValueError("slerp_sigma must be a number")
        if slerp_sigma <= 0:
            raise ValueError("slerp_sigma must be positive")

    def __init__(
        self,
        *,
        state_key: str = "observation.state",
        action_key: str = "action",
        action_mode: str = "next_absolute",
        savgol_window: int = DEFAULT_SAVGOL_WINDOW,
        savgol_polyorder: int = DEFAULT_SAVGOL_POLYORDER,
        slerp_sigma: float = DEFAULT_SLERP_SIGMA,
    ) -> None:
        ManoSGSlerpOperator.validate_configuration(
            state_key=state_key,
            action_key=action_key,
            action_mode=action_mode,
            savgol_window=savgol_window,
            savgol_polyorder=savgol_polyorder,
            slerp_sigma=slerp_sigma,
        )
        super().__init__(
            name="mano_sgslerp",
            properties=OperatorProperties(True, True, False, True),
        )
        self.state_key = state_key
        self.action_key = action_key
        self.action_mode = action_mode
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        self.slerp_sigma = float(slerp_sigma)

    def process_episode(self, episode: Episode) -> None:
        if self.action_mode != "next_absolute":
            raise ValueError(
                "SGSlerp action re-derivation requires action_mode='next_absolute', "
                f"got {self.action_mode!r}"
            )
        if self.state_key not in episode.fields:
            raise ValueError(f"episode is missing state field {self.state_key!r}")
        np = import_module("numpy")
        smoothed = smooth_mano_200_sgslerp(
            episode.fields[self.state_key],
            window=self.savgol_window,
            polyorder=self.savgol_polyorder,
            sigma=self.slerp_sigma,
        ).astype(np.float32)
        actions = derive_next_absolute_action(smoothed).astype(np.float32)
        episode.fields[self.state_key] = smoothed.tolist()
        episode.fields[self.action_key] = actions.tolist()
        store_operator_result(
            episode,
            self.name,
            {
                "success": True,
                "num_episodes": 1,
                "num_frames": len(smoothed),
                "num_parquet_files": 1,
                "num_video_files": len(episode.media),
                "savgol_window": self.savgol_window,
                "savgol_polyorder": self.savgol_polyorder,
                "slerp_sigma": self.slerp_sigma,
            },
        )
        episode.record_passed(self.name, f"frames={len(smoothed)}")
