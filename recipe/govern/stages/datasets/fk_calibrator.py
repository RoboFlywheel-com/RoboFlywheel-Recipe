"""One-time LeRobot FK calibration that produces a candidate robot profile."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict
from importlib import import_module
from itertools import permutations, product
from pathlib import Path
from typing import Any

from recipe.common.core import DataInvariantError, DatasetTask
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage, StageRole
from recipe.common.media._artifacts import materialize_input_file
from recipe.common.storage import StoreSet
from recipe.govern.stages.datasets._common import format_for_manifest
from recipe.govern.stages.operators.fk_consistency_validate import (
    ArmMapping,
    RobotProfile,
    StateFieldRef,
    _parse_profile,
)

DEFAULT_CALIB_NUM_FRAMES = 200
DEFAULT_CALIB_NUM_EPISODES = 8
UNIT_DEG_DETECT_THRESHOLD = 2.0 * math.pi + 0.5
FIT_ITERATIONS = 30
IDENTITY_ROT_TOL_DEG = 0.1
ZERO_TRANS_TOL_M = 1e-3
SIGN_SEARCH_NUM_FRAMES = 60
ROT_SCORE_WEIGHT = 0.005


@component(
    name="fk_calibrator",
    kind=ComponentKind.STAGE,
    inject=("dataset_root_resolver", "source_stores_factory"),
)
class FKCalibratorStage(Stage[DatasetTask, DatasetTask]):
    """Fit aidata FK conventions once and return a human-reviewable Profile."""

    CONVERGE_POS_RMS_MM = 5.0
    CONVERGE_ROT_RMS_DEG = 1.0

    @staticmethod
    def validate_configuration(
        *,
        profile: Mapping[str, Any],
        state_key: str = "observation.state",
        num_frames: int = DEFAULT_CALIB_NUM_FRAMES,
        num_episodes: int = DEFAULT_CALIB_NUM_EPISODES,
        allow_arm_swap: bool = True,
        dataset_root_resolver: Callable[[str], Path] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> tuple[RobotProfile, str, Any]:
        if not isinstance(profile, Mapping):
            raise ConfigurationError("profile must be a mapping")
        raw_profile = dict(profile)
        urdf_uri = raw_profile.get("urdf_path")
        if not isinstance(urdf_uri, str) or not urdf_uri.strip():
            raise ConfigurationError("profile.urdf_path must be a non-empty path or URI")
        configured_joint_unit = raw_profile.get("joint_unit")
        if configured_joint_unit is None:
            raw_profile.pop("joint_unit", None)
        elif configured_joint_unit not in {"rad", "deg"}:
            raise ConfigurationError("profile.joint_unit must be 'rad', 'deg', or omitted")
        raw_profile["urdf_path"] = "/recipe/materialized/robot.urdf"
        parsed_profile = _parse_profile(raw_profile)
        if not isinstance(state_key, str) or not state_key.strip():
            raise ConfigurationError("state_key must be a non-empty string")
        for value, label in ((num_frames, "num_frames"), (num_episodes, "num_episodes")):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigurationError(f"{label} must be a positive integer")
        if not isinstance(allow_arm_swap, bool):
            raise ConfigurationError("allow_arm_swap must be a boolean")
        if dataset_root_resolver is not None and not callable(dataset_root_resolver):
            raise ConfigurationError("dataset_root_resolver must be callable or null")
        if source_stores_factory is not None and not callable(source_stores_factory):
            raise ConfigurationError("source_stores_factory must be callable or null")
        return (parsed_profile, urdf_uri, configured_joint_unit)

    def __init__(
        self,
        *,
        profile: Mapping[str, Any],
        state_key: str = "observation.state",
        num_frames: int = DEFAULT_CALIB_NUM_FRAMES,
        num_episodes: int = DEFAULT_CALIB_NUM_EPISODES,
        allow_arm_swap: bool = True,
        dataset_root_resolver: Callable[[str], Path] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        (parsed_profile, urdf_uri, configured_joint_unit) = (
            FKCalibratorStage.validate_configuration(
                profile=profile,
                state_key=state_key,
                num_frames=num_frames,
                num_episodes=num_episodes,
                allow_arm_swap=allow_arm_swap,
                dataset_root_resolver=dataset_root_resolver,
                source_stores_factory=source_stores_factory,
            )
        )
        super().__init__(name="fk_calibrator", role=StageRole.PROCESSOR)
        self.properties = OperatorProperties(True, True, False, True)
        self.profile = parsed_profile
        self.urdf_uri = urdf_uri
        self.state_key = state_key
        self.num_frames = num_frames
        self.num_episodes = num_episodes
        self.allow_arm_swap = allow_arm_swap
        self.configured_joint_unit = configured_joint_unit
        self._dataset_root_resolver = dataset_root_resolver
        self._source_stores_factory = source_stores_factory

    def process(self, task: DatasetTask) -> DatasetTask:
        np, pin = _load_dependencies()
        dataset_format = format_for_manifest(
            task.manifest,
            dataset_root_resolver=self._dataset_root_resolver,
        )
        info = dataset_format.load_info()
        info_document = dataset_format.load_info_document()
        definition = info.features.get(self.state_key, {})
        descriptions = (
            definition.get("field_descriptions") if isinstance(definition, Mapping) else None
        )
        if descriptions is not None and not isinstance(descriptions, Mapping):
            raise DataInvariantError("state field_descriptions must be a mapping")
        states, episodes_used = self._sample_states(np, dataset_format, info)
        joint_unit = self.configured_joint_unit or self._detect_joint_unit(np, states, descriptions)
        unit_scale = math.pi / 180.0 if joint_unit == "deg" else 1.0
        stores = self._source_stores_factory() if self._source_stores_factory else None
        with materialize_input_file(self.urdf_uri, stores) as urdf_path:
            try:
                model = pin.buildModelFromUrdf(str(urdf_path))
            except Exception as error:
                raise ConfigurationError(f"cannot load URDF {self.urdf_uri}: {error}") from error
            _validate_urdf_profile(model, self.profile)
            data = model.createData()
            best: dict[str, Any] | None = None
            orders = (
                permutations(range(len(self.profile.arms)))
                if self.allow_arm_swap
                else [tuple(range(len(self.profile.arms)))]
            )
            for order in orders:
                for quat_order in ("xyzw", "wxyz"):
                    solution = self._solve_assignment(
                        np,
                        pin,
                        states,
                        descriptions,
                        model,
                        data,
                        tuple(order),
                        quat_order,
                        unit_scale,
                    )
                    if best is None or solution["score"] < best["score"]:
                        best = solution
        assert best is not None
        report = self._build_report(
            np,
            best,
            dataset_path=task.manifest.dataset_uri,
            robot_type=str(info_document.get("robot_type", self.profile.robot_type)),
            joint_unit=joint_unit,
            frames_used=len(states),
            episodes_used=episodes_used,
        )
        return task.with_operator_result("fk_calibrator", report)

    def _sample_states(self, np: Any, dataset_format: Any, info: Any) -> tuple[Any, int]:
        refs = tuple(
            dataset_format.iter_episode_refs(keep_first_duplicate=True, allow_index_gaps=True)
        )
        if not refs:
            raise DataInvariantError("FK calibration found no episodes")
        step = max(1, len(refs) // self.num_episodes)
        chosen = refs[::step][: self.num_episodes]
        frames_per_episode = max(1, self.num_frames // len(chosen))
        sampled = []
        for ref in chosen:
            try:
                values = dataset_format.read_episode_columns(
                    ref.source_ref.source_order,
                    columns=(self.state_key,),
                    info=info,
                ).columns[self.state_key]
            except (KeyError, DataInvariantError) as error:
                raise DataInvariantError(
                    f"FK calibration cannot read state field {self.state_key!r}"
                ) from error
            states = np.asarray(values, dtype=np.float64)
            if states.ndim != 2 or not len(states) or not bool(np.isfinite(states).all()):
                continue
            stride = max(1, len(states) // frames_per_episode)
            sampled.append(states[::stride][:frames_per_episode])
        if not sampled:
            raise DataInvariantError("FK calibration found no finite state frames")
        return np.vstack(sampled), len(sampled)

    def _detect_joint_unit(
        self, np: Any, states: Any, descriptions: Mapping[str, Any] | None
    ) -> str:
        max_abs = max(
            float(np.abs(states[:, arm.joint_ref.resolve_indices(descriptions)]).max())
            for arm in self.profile.arms
        )
        return "deg" if max_abs > UNIT_DEG_DETECT_THRESHOLD else "rad"

    def _solve_assignment(
        self,
        np: Any,
        pin: Any,
        states: Any,
        descriptions: Mapping[str, Any] | None,
        model: Any,
        data: Any,
        order: tuple[int, ...],
        quat_order: str,
        unit_scale: float,
    ) -> dict[str, Any]:
        aux_values = self._resolve_aux(np, states, descriptions)
        arm_solutions = []
        total_score = 0.0
        for data_index, urdf_index in enumerate(order):
            data_arm = self.profile.arms[data_index]
            urdf_arm = self.profile.arms[urdf_index]
            joints = states[:, data_arm.joint_ref.resolve_indices(descriptions)] * unit_scale
            logged_pos = states[:, data_arm.ee_pos_ref.resolve_indices(descriptions)]
            logged_quat = states[:, data_arm.ee_quat_ref.resolve_indices(descriptions)]
            if quat_order == "wxyz":
                logged_quat = logged_quat[:, [1, 2, 3, 0]]
            logged_rot = np.asarray([_quat_xyzw_to_matrix(pin, quat) for quat in logged_quat])
            solution = self._solve_arm(
                np,
                pin,
                joints,
                logged_pos,
                logged_rot,
                model,
                data,
                urdf_arm,
                aux_values,
            )
            solution["data_arm"] = data_arm.name
            solution["urdf_arm"] = urdf_arm.name
            arm_solutions.append(solution)
            total_score += solution["score"]
        return {
            "score": total_score,
            "order": order,
            "quat_order": quat_order,
            "arms": arm_solutions,
        }

    def _solve_arm(
        self,
        np: Any,
        pin: Any,
        joints: Any,
        logged_pos: Any,
        logged_rot: Any,
        model: Any,
        data: Any,
        urdf_arm: ArmMapping,
        aux_values: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        q_indices = np.asarray(
            [model.joints[model.getJointId(name)].idx_q for name in urdf_arm.urdf_joint_names]
        )
        frame_id = model.getFrameId(urdf_arm.ee_frame)
        coarse = np.linspace(0, len(joints) - 1, SIGN_SEARCH_NUM_FRAMES).astype(int)
        best_signs = None
        best_score = np.inf
        for signs in product([1.0, -1.0], repeat=joints.shape[1]):
            signs_array = np.asarray(signs)
            fk_pos, fk_rot = self._fk_batch(
                np,
                pin,
                joints[coarse] * signs_array,
                model,
                data,
                q_indices,
                frame_id,
                aux_values,
                coarse,
            )
            score = _joint_score(np, fk_pos, fk_rot, logged_pos[coarse], logged_rot[coarse])
            if score < best_score:
                best_score, best_signs = score, signs_array
        indices = np.arange(len(joints))
        fk_pos, fk_rot = self._fk_batch(
            np,
            pin,
            joints * best_signs,
            model,
            data,
            q_indices,
            frame_id,
            aux_values,
            indices,
        )
        base_rot, base_trans, tcp = _fit_base_and_tcp(fk_pos, fk_rot, logged_pos)
        applied_rot = np.einsum("ij,njk->nik", base_rot, fk_rot)
        relative = np.einsum("nji,njk->nik", applied_rot, logged_rot)
        tool_rot = _orthogonal_mean(np, relative)
        final_pos = (
            np.einsum(
                "ij,nj->ni",
                base_rot,
                fk_pos + np.einsum("nij,j->ni", fk_rot, tcp),
            )
            + base_trans
        )
        final_rot = np.einsum("nij,jk->nik", applied_rot, tool_rot)
        pos_err = np.linalg.norm(final_pos - logged_pos, axis=1)
        rot_err = np.asarray(
            [
                _rotation_angle_deg(np, final_rot[index].T @ logged_rot[index])
                for index in range(len(logged_rot))
            ]
        )
        return {
            "signs": best_signs,
            "base_rot": base_rot,
            "base_trans": base_trans,
            "tcp": tcp,
            "tool_rot": tool_rot,
            "pos_err": pos_err,
            "rot_err": rot_err,
            "score": float(pos_err.mean() + ROT_SCORE_WEIGHT * rot_err.mean()),
        }

    def _resolve_aux(
        self, np: Any, states: Any, descriptions: Mapping[str, Any] | None
    ) -> list[tuple[str, Any]]:
        result = []
        for aux in self.profile.aux_joints:
            if aux.const is not None:
                values = np.full(len(states), aux.const * aux.scale)
            else:
                assert aux.ref is not None
                values = states[:, aux.ref.resolve_indices(descriptions)[0]] * aux.scale
            result.append((aux.urdf_joint, values))
        return result

    @staticmethod
    def _fk_batch(
        np: Any,
        pin: Any,
        arm_joints: Any,
        model: Any,
        data: Any,
        q_indices: Any,
        frame_id: int,
        aux_values: list[tuple[str, Any]],
        frame_indices: Any,
    ) -> tuple[Any, Any]:
        positions = np.zeros((len(arm_joints), 3))
        rotations = np.zeros((len(arm_joints), 3, 3))
        aux_q = [
            (model.joints[model.getJointId(name)].idx_q, values) for name, values in aux_values
        ]
        for index in range(len(arm_joints)):
            q = np.zeros(model.nq)
            q[q_indices] = arm_joints[index]
            for q_index, values in aux_q:
                q[q_index] = values[frame_indices[index]]
            pin.forwardKinematics(model, data, q)
            pin.updateFramePlacement(model, data, frame_id)
            placement = data.oMf[frame_id]
            positions[index] = placement.translation
            rotations[index] = placement.rotation
        return positions, rotations

    def _build_report(
        self,
        np: Any,
        best: Mapping[str, Any],
        *,
        dataset_path: str,
        robot_type: str,
        joint_unit: str,
        frames_used: int,
        episodes_used: int,
    ) -> dict[str, Any]:
        arms = best["arms"]
        base_rotation = arms[0]["base_rot"]
        base_translation = arms[0]["base_trans"]
        warnings = []
        for arm in arms[1:]:
            deviation = _rotation_angle_deg(np, base_rotation.T @ arm["base_rot"])
            if deviation > 1.0 or np.linalg.norm(base_translation - arm["base_trans"]) > 0.01:
                warnings.append(
                    f"arm base transforms disagree by {deviation:.2f} degrees; "
                    "check shoulder-relative poses or auxiliary joints"
                )
                break
        base_rotation_deg = _rotation_angle_deg(np, base_rotation)
        if base_rotation_deg > IDENTITY_ROT_TOL_DEG:
            warnings.append(
                f"base has a {base_rotation_deg:.2f} degree constant rotation; "
                "check unmodeled torso joints"
            )
        arm_results = []
        converged = True
        for arm in arms:
            tool_angle = _rotation_angle_deg(np, arm["tool_rot"])
            result = {
                "arm_name": arm["data_arm"],
                "matched_urdf_arm": arm["urdf_arm"],
                "joint_signs": arm["signs"].tolist(),
                "tcp_offset": arm["tcp"].tolist(),
                "tool_rotation_deg": tool_angle,
                "tool_rotation": (
                    arm["tool_rot"].tolist() if tool_angle > IDENTITY_ROT_TOL_DEG else []
                ),
                "pos_rms_mm": float(np.sqrt((arm["pos_err"] ** 2).mean()) * 1000.0),
                "pos_max_mm": float(arm["pos_err"].max() * 1000.0),
                "rot_rms_deg": float(np.sqrt((arm["rot_err"] ** 2).mean())),
                "rot_max_deg": float(arm["rot_err"].max()),
            }
            arm_results.append(result)
            if (
                result["pos_rms_mm"] > self.CONVERGE_POS_RMS_MM
                or result["rot_rms_deg"] > self.CONVERGE_ROT_RMS_DEG
            ):
                converged = False
        if not converged:
            warnings.append(
                "residuals are not ready to freeze; check URDF, EE frames, and auxiliary joints"
            )
        candidate = self._candidate_profile(best, base_rotation, base_translation, joint_unit)
        return {
            "dataset_path": dataset_path,
            "robot_type": robot_type,
            "urdf_path": self.urdf_uri,
            "num_frames_used": frames_used,
            "num_episodes_used": episodes_used,
            "joint_unit": joint_unit,
            "quat_order": best["quat_order"],
            "base_rotation": base_rotation.tolist(),
            "base_translation": base_translation.tolist(),
            "base_rotation_deg": base_rotation_deg,
            "arm_results": arm_results,
            "converged": converged,
            "warnings": warnings,
            "profile_snippet": json.dumps(candidate, ensure_ascii=False, indent=2),
            "candidate_profile": candidate,
        }

    def _candidate_profile(
        self,
        best: Mapping[str, Any],
        base_rotation: Any,
        base_translation: Any,
        joint_unit: str,
    ) -> dict[str, Any]:
        np = import_module("numpy")
        arm_mappings = []
        for data_index, urdf_index in enumerate(best["order"]):
            data_arm = self.profile.arms[data_index]
            urdf_arm = self.profile.arms[urdf_index]
            solution = best["arms"][data_index]
            arm_mapping: dict[str, Any] = {
                "name": data_arm.name,
                "urdf_joint_names": list(urdf_arm.urdf_joint_names),
                "ee_frame": urdf_arm.ee_frame,
                "joint_ref": _ref_dict(data_arm.joint_ref),
                "ee_pos_ref": _ref_dict(data_arm.ee_pos_ref),
                "ee_quat_ref": _ref_dict(data_arm.ee_quat_ref),
            }
            signs = solution["signs"].tolist()
            if any(sign < 0 for sign in signs):
                arm_mapping["joint_signs"] = signs
            if np.linalg.norm(solution["tcp"]) > ZERO_TRANS_TOL_M:
                arm_mapping["tcp_offset"] = [round(float(value), 5) for value in solution["tcp"]]
            if _rotation_angle_deg(np, solution["tool_rot"]) > IDENTITY_ROT_TOL_DEG:
                arm_mapping["tool_rotation"] = solution["tool_rot"].tolist()
            arm_mappings.append(arm_mapping)
        result: dict[str, Any] = {
            "name": self.profile.name,
            "robot_type": self.profile.robot_type,
            "end_effector": self.profile.end_effector,
            "urdf_path": self.urdf_uri,
            "arms": arm_mappings,
            "quat_order": best["quat_order"],
            "joint_unit": joint_unit,
            "profile_notes": "Generated by fk_calibrator; review before production use.",
        }
        if self.profile.aux_joints:
            result["aux_joints"] = [_json_dataclass(aux) for aux in self.profile.aux_joints]
        if (
            _rotation_angle_deg(np, base_rotation) > IDENTITY_ROT_TOL_DEG
            or np.linalg.norm(base_translation) > ZERO_TRANS_TOL_M
        ):
            result["base_rotation"] = base_rotation.tolist()
            result["base_translation"] = base_translation.tolist()
        if self.profile.base_pose_pos_ref is not None:
            result["base_pose_pos_ref"] = _ref_dict(self.profile.base_pose_pos_ref)
        if self.profile.base_pose_quat_ref is not None:
            result["base_pose_quat_ref"] = _ref_dict(self.profile.base_pose_quat_ref)
        return result


def _load_dependencies() -> tuple[Any, Any]:
    try:
        return import_module("numpy"), import_module("pinocchio")
    except ImportError as error:
        raise ConfigurationError("fk_calibrator requires the 'fk' extra (pin)") from error


def _validate_urdf_profile(model: Any, profile: RobotProfile) -> None:
    for arm in profile.arms:
        if not model.existFrame(arm.ee_frame):
            raise ConfigurationError(f"URDF frame does not exist: {arm.ee_frame}")
        for name in arm.urdf_joint_names:
            if not model.existJointName(name):
                raise ConfigurationError(f"URDF joint does not exist: {name}")
            if model.joints[model.getJointId(name)].nq != 1:
                raise ConfigurationError(f"URDF joint {name!r} must have one coordinate")
    for aux in profile.aux_joints:
        if not model.existJointName(aux.urdf_joint):
            raise ConfigurationError(f"URDF joint does not exist: {aux.urdf_joint}")


def _quat_xyzw_to_matrix(pin: Any, quat: Any) -> Any:
    return pin.Quaternion(
        float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2])
    ).toRotationMatrix()


def _umeyama(source: Any, target: Any) -> tuple[Any, Any]:
    np = import_module("numpy")
    source_mean, target_mean = source.mean(0), target.mean(0)
    u_matrix, _, vt_matrix = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    determinant_sign = np.sign(np.linalg.det(u_matrix @ vt_matrix))
    rotation = (u_matrix @ np.diag([1.0, 1.0, determinant_sign]) @ vt_matrix).T
    translation = target_mean - rotation @ source_mean
    return rotation, translation


def _fit_base_and_tcp(fk_pos: Any, fk_rot: Any, logged_pos: Any) -> tuple[Any, Any, Any]:
    np = import_module("numpy")
    tcp = np.zeros(3)
    base_rotation, base_translation = np.eye(3), np.zeros(3)
    for _ in range(FIT_ITERATIONS):
        adjusted = fk_pos + np.einsum("nij,j->ni", fk_rot, tcp)
        base_rotation, base_translation = _umeyama(adjusted, logged_pos)
        coefficients = np.einsum("ij,njk->nik", base_rotation, fk_rot).reshape(-1, 3)
        residual = (
            logged_pos - np.einsum("ij,nj->ni", base_rotation, fk_pos) - base_translation
        ).reshape(-1)
        tcp, *_ = np.linalg.lstsq(coefficients, residual, rcond=None)
    return base_rotation, base_translation, tcp


def _orthogonal_mean(np: Any, rotations: Any) -> Any:
    u_matrix, _, vt_matrix = np.linalg.svd(rotations.mean(0))
    determinant_sign = np.sign(np.linalg.det(u_matrix @ vt_matrix))
    return u_matrix @ np.diag([1.0, 1.0, determinant_sign]) @ vt_matrix


def _rotation_angle_deg(np: Any, rotation: Any) -> float:
    cosine = (np.trace(rotation) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _joint_score(np: Any, fk_pos: Any, fk_rot: Any, logged_pos: Any, logged_rot: Any) -> float:
    base_rotation, base_translation, tcp = _fit_base_and_tcp(fk_pos, fk_rot, logged_pos)
    adjusted = fk_pos + np.einsum("nij,j->ni", fk_rot, tcp)
    position_error = np.linalg.norm(
        np.einsum("ij,nj->ni", base_rotation, adjusted) + base_translation - logged_pos,
        axis=1,
    ).mean()
    applied_rotation = np.einsum("ij,njk->nik", base_rotation, fk_rot)
    relative = np.einsum("nji,njk->nik", applied_rotation, logged_rot)
    tool_rotation = _orthogonal_mean(np, relative)
    rotation_deviation = np.mean(
        [_rotation_angle_deg(np, tool_rotation.T @ rotation) for rotation in relative]
    )
    return float(position_error + ROT_SCORE_WEIGHT * rotation_deviation)


def _ref_dict(ref: StateFieldRef) -> dict[str, Any]:
    return {key: value for key, value in asdict(ref).items() if value is not None}


def _json_dataclass(value: Any) -> dict[str, Any]:
    raw = asdict(value)
    if raw.get("ref") is None:
        raw.pop("ref", None)
    if raw.get("const") is None:
        raw.pop("const", None)
    return raw
