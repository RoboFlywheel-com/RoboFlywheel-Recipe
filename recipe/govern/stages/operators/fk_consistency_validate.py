"""Episode FK consistency validation with explicit robot profiles."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.models import Episode
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.media._artifacts import materialize_input_file
from recipe.common.storage import StoreSet


@dataclass(frozen=True, slots=True)
class StateFieldRef:
    field: str | None = None
    start: int | None = None
    end: int | None = None
    abs_start: int | None = None
    abs_end: int | None = None

    def resolve_indices(
        self,
        field_descriptions: Mapping[str, Any] | None,
    ) -> tuple[int, ...]:
        if self.field is not None and field_descriptions:
            description = field_descriptions.get(self.field)
            if not isinstance(description, Mapping):
                raise ValueError(f"field_descriptions is missing {self.field!r}")
            indices = description.get("indices")
            if not isinstance(indices, list) or any(
                not isinstance(index, int) or isinstance(index, bool) or index < 0
                for index in indices
            ):
                raise ValueError(f"field_descriptions entry {self.field!r} has invalid indices")
            start = self.start if self.start is not None else 0
            end = self.end if self.end is not None else len(indices)
            resolved = tuple(indices[start:end])
            if not resolved:
                raise ValueError(f"field reference {self.field!r} resolved to no indices")
            return resolved
        if self.abs_start is not None and self.abs_end is not None:
            return tuple(range(self.abs_start, self.abs_end))
        raise ValueError(f"cannot resolve state field reference {self.field!r}")


@dataclass(frozen=True, slots=True)
class AuxJointValue:
    urdf_joint: str
    ref: StateFieldRef | None = None
    const: float | None = None
    scale: float = 1.0


@dataclass(frozen=True, slots=True)
class ArmMapping:
    name: str
    urdf_joint_names: tuple[str, ...]
    ee_frame: str
    joint_ref: StateFieldRef
    ee_pos_ref: StateFieldRef
    ee_quat_ref: StateFieldRef
    joint_signs: tuple[float, ...] | None = None
    tcp_offset: tuple[float, float, float] | None = None
    tool_rotation: tuple[tuple[float, float, float], ...] | None = None


@dataclass(frozen=True, slots=True)
class RobotProfile:
    name: str
    robot_type: str
    end_effector: str
    urdf_path: str
    arms: tuple[ArmMapping, ...]
    quat_order: str = "xyzw"
    joint_unit: str = "rad"
    aux_joints: tuple[AuxJointValue, ...] = ()
    base_pose_pos_ref: StateFieldRef | None = None
    base_pose_quat_ref: StateFieldRef | None = None
    base_rotation: tuple[tuple[float, float, float], ...] | None = None
    base_translation: tuple[float, float, float] | None = None
    profile_notes: str = ""


@dataclass(slots=True)
class _FKRuntime:
    np: Any
    pin: Any
    model: Any
    data: Any
    arms: dict[str, tuple[tuple[int, ...], int]]
    aux: dict[str, int]


@component(
    name="fk_consistency_validate", kind=ComponentKind.OPERATOR, inject=("source_stores_factory",)
)
class FKConsistencyValidateOperator(Operator):
    """Compare logged end-effector poses with URDF forward kinematics."""

    @staticmethod
    def validate_configuration(
        *,
        profile: Mapping[str, Any],
        state_key: str = "observation.state",
        pos_err_threshold_mm: float = 5.0,
        rot_err_threshold_deg: float = 1.0,
        frame_stride: int = 1,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> RobotProfile:
        parsed_profile = _parse_profile(profile)
        _non_empty_string(state_key, "state_key")
        for label, value in (
            ("pos_err_threshold_mm", pos_err_threshold_mm),
            ("rot_err_threshold_deg", rot_err_threshold_deg),
        ):
            if _finite_number(value, label) < 0:
                raise ConfigurationError(f"{label} must be non-negative")
        if not isinstance(frame_stride, int) or isinstance(frame_stride, bool) or frame_stride < 1:
            raise ConfigurationError("frame_stride must be a positive integer")
        if source_stores_factory is not None and not callable(source_stores_factory):
            raise ConfigurationError("source_stores_factory must be callable or null")
        return parsed_profile

    def __init__(
        self,
        *,
        profile: Mapping[str, Any],
        state_key: str = "observation.state",
        pos_err_threshold_mm: float = 5.0,
        rot_err_threshold_deg: float = 1.0,
        frame_stride: int = 1,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> None:
        parsed_profile = FKConsistencyValidateOperator.validate_configuration(
            profile=profile,
            state_key=state_key,
            pos_err_threshold_mm=pos_err_threshold_mm,
            rot_err_threshold_deg=rot_err_threshold_deg,
            frame_stride=frame_stride,
            source_stores_factory=source_stores_factory,
        )
        super().__init__(
            name="fk_consistency_validate",
            properties=OperatorProperties(
                deterministic=True, idempotent=True, has_side_effects=False, allows_retry=True
            ),
        )
        self.profile = parsed_profile
        self.state_key = state_key
        self.pos_err_threshold_mm = float(pos_err_threshold_mm)
        self.rot_err_threshold_deg = float(rot_err_threshold_deg)
        self.frame_stride = frame_stride
        self._source_stores_factory = source_stores_factory
        self._source_stores: StoreSet | None = None
        self._runtime: _FKRuntime | None = None

    def setup_on_node(self) -> None:
        if self._source_stores_factory is not None:
            self._source_stores = self._source_stores_factory()

    def setup(self) -> None:
        np, pin = _load_fk_dependencies()
        try:
            with materialize_input_file(self.profile.urdf_path, self._source_stores) as urdf_path:
                model = pin.buildModelFromUrdf(str(urdf_path))
        except Exception as error:
            raise ConfigurationError(
                f"cannot load URDF {self.profile.urdf_path}: {error}"
            ) from error
        self._runtime = _build_fk_runtime(np, pin, model, self.profile)

    def process_episode(self, episode: Episode) -> None:
        if self._runtime is None:
            raise ConfigurationError("fk_consistency_validate requires setup before processing")
        try:
            result = self._analyze_episode(episode)
        except (DataInvariantError, TypeError, ValueError, IndexError) as error:
            message = str(error).strip() or "FK episode data validation failed"
            store_operator_result(
                episode,
                self.name,
                {
                    "robot_type": self.profile.robot_type,
                    "profile_name": self.profile.name,
                    "passed": False,
                    "num_frames": 0,
                    "pos_err_mm_p95": 0.0,
                    "rot_err_deg_p95": 0.0,
                    "flag_reasons": [],
                    "error": message,
                    "details": [],
                },
            )
            episode.add_tag("fk_evaluated", stage_name=self.name)
            episode.record_attribute("fk_frame_count", 0, stage_name=self.name)
            episode.record_passed(self.name, f"error={message}")
            return
        store_operator_result(episode, self.name, result)
        episode.add_tag("fk_evaluated", stage_name=self.name)
        if result["passed"]:
            episode.add_tag("fk_passed", stage_name=self.name)
        episode.record_score(
            "fk_position_error_p95_mm",
            result["pos_err_mm_p95"],
            stage_name=self.name,
        )
        episode.record_score(
            "fk_rotation_error_p95_deg",
            result["rot_err_deg_p95"],
            stage_name=self.name,
        )
        episode.record_attribute("fk_frame_count", result["num_frames"], stage_name=self.name)
        episode.record_passed(self.name, f"passed={str(result['passed']).lower()}")

    def _analyze_episode(self, episode: Episode) -> dict[str, Any]:
        runtime = self._runtime
        assert runtime is not None
        np, profile = runtime.np, self.profile
        if self.state_key not in episode.fields:
            raise DataInvariantError(f"episode is missing state field {self.state_key!r}")
        try:
            states = np.asarray(episode.fields[self.state_key], dtype=np.float64)
        except OverflowError as error:
            raise DataInvariantError("state values exceed the float64 range") from error
        if states.ndim != 2 or not states.size or not np.isfinite(states).all():
            raise DataInvariantError("state must be a finite, non-empty 2-D array")
        states = states[:: self.frame_stride]
        field_metadata = episode.metadata.get("field_metadata", {})
        if not isinstance(field_metadata, Mapping):
            raise DataInvariantError("field_metadata must be a mapping")
        state_metadata = field_metadata.get(self.state_key, {})
        if not isinstance(state_metadata, Mapping):
            raise DataInvariantError("state field metadata must be a mapping")
        descriptions = state_metadata.get("field_descriptions")
        if descriptions is not None and not isinstance(descriptions, Mapping):
            raise DataInvariantError("field_descriptions must be a mapping")

        q_batch = np.zeros((len(states), runtime.model.nq), dtype=np.float64)
        for arm in profile.arms:
            joints = _state_values(states, arm.joint_ref, descriptions, len(arm.urdf_joint_names))
            if profile.joint_unit == "deg":
                joints = np.deg2rad(joints)
            if arm.joint_signs is not None:
                joints = joints * np.asarray(arm.joint_signs)
            q_indices, _ = runtime.arms[arm.name]
            q_batch[:, q_indices] = joints
        for aux in profile.aux_joints:
            if aux.ref is not None:
                values = _state_values(states, aux.ref, descriptions, 1)[:, 0]
            else:
                values = aux.const
            q_batch[:, runtime.aux[aux.urdf_joint]] = values * aux.scale
        if not np.isfinite(q_batch).all():
            raise DataInvariantError("joint configurations must be finite")

        odom_pos = odom_rot = None
        if profile.base_pose_pos_ref is not None:
            odom_pos = _state_values(states, profile.base_pose_pos_ref, descriptions, 3)
        if profile.base_pose_quat_ref is not None:
            odom_rot = _quaternion_rotations(
                runtime,
                _state_values(states, profile.base_pose_quat_ref, descriptions, 4),
                profile.quat_order,
            )
        details = [
            self._compute_arm_errors(
                runtime, arm, states, descriptions, q_batch, odom_pos, odom_rot
            )
            for arm in profile.arms
        ]
        pos_p95 = max(detail["pos_err_mm_p95"] for detail in details)
        rot_p95 = max(detail["rot_err_deg_p95"] for detail in details)
        flag_reasons: list[str] = []
        for detail in details:
            if detail["pos_err_mm_p95"] > self.pos_err_threshold_mm:
                flag_reasons.append(
                    f"{detail['arm_name']} position residual p95="
                    f"{detail['pos_err_mm_p95']:.2f}mm exceeds "
                    f"{self.pos_err_threshold_mm:g}mm"
                )
            if detail["rot_err_deg_p95"] > self.rot_err_threshold_deg:
                flag_reasons.append(
                    f"{detail['arm_name']} rotation residual p95="
                    f"{detail['rot_err_deg_p95']:.3f}deg exceeds "
                    f"{self.rot_err_threshold_deg:g}deg"
                )
        return {
            "robot_type": profile.robot_type,
            "profile_name": profile.name,
            "passed": not flag_reasons,
            "num_frames": len(states),
            "pos_err_mm_p95": pos_p95,
            "rot_err_deg_p95": rot_p95,
            "flag_reasons": flag_reasons,
            "error": "",
            "details": details,
        }

    def _compute_arm_errors(
        self,
        runtime: _FKRuntime,
        arm: ArmMapping,
        states: Any,
        descriptions: Mapping[str, Any] | None,
        q_batch: Any,
        odom_pos: Any,
        odom_rot: Any,
    ) -> dict[str, Any]:
        np, pin, profile = runtime.np, runtime.pin, self.profile
        logged_pos = _state_values(states, arm.ee_pos_ref, descriptions, 3)
        logged_rot = _quaternion_rotations(
            runtime, _state_values(states, arm.ee_quat_ref, descriptions, 4), profile.quat_order
        )
        base_rot = (
            np.asarray(profile.base_rotation) if profile.base_rotation is not None else np.eye(3)
        )
        base_trans = (
            np.asarray(profile.base_translation)
            if profile.base_translation is not None
            else np.zeros(3)
        )
        tcp_offset = np.asarray(arm.tcp_offset) if arm.tcp_offset is not None else None
        tool_rot = np.asarray(arm.tool_rotation) if arm.tool_rotation is not None else None
        _, frame_id = runtime.arms[arm.name]
        pos_err_mm = np.zeros(len(states))
        rot_err_deg = np.zeros(len(states))
        for index, q in enumerate(q_batch):
            pin.forwardKinematics(runtime.model, runtime.data, q)
            pin.updateFramePlacement(runtime.model, runtime.data, frame_id)
            placement = runtime.data.oMf[frame_id]
            fk_pos, fk_rot = placement.translation, placement.rotation
            if tcp_offset is not None:
                fk_pos = fk_pos + fk_rot @ tcp_offset
            if tool_rot is not None:
                fk_rot = fk_rot @ tool_rot
            fk_pos = base_rot @ fk_pos + base_trans
            fk_rot = base_rot @ fk_rot
            if odom_rot is not None:
                fk_pos = odom_rot[index] @ fk_pos
                fk_rot = odom_rot[index] @ fk_rot
            if odom_pos is not None:
                fk_pos = fk_pos + odom_pos[index]
            pos_err_mm[index] = np.linalg.norm(fk_pos - logged_pos[index]) * 1000.0
            cos_angle = (np.trace(fk_rot.T @ logged_rot[index]) - 1.0) / 2.0
            rot_err_deg[index] = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        detail: dict[str, Any] = {"arm_name": arm.name, "num_frames": len(states)}
        for name, errors in (("pos_err_mm", pos_err_mm), ("rot_err_deg", rot_err_deg)):
            if not np.isfinite(errors).all():
                raise DataInvariantError(f"{arm.name} FK residuals must be finite")
            detail[f"{name}_p50"] = float(np.percentile(errors, 50))
            detail[f"{name}_p95"] = float(np.percentile(errors, 95))
            detail[f"{name}_max"] = float(errors.max())
        return detail


def _load_fk_dependencies() -> tuple[Any, Any]:
    try:
        return import_module("numpy"), import_module("pinocchio")
    except ImportError as error:
        raise ConfigurationError("fk_consistency_validate requires the 'fk' extra (pin)") from error


def _build_fk_runtime(np: Any, pin: Any, model: Any, profile: RobotProfile) -> _FKRuntime:
    joint_indices: dict[str, int] = {}
    names = [name for arm in profile.arms for name in arm.urdf_joint_names]
    names.extend(aux.urdf_joint for aux in profile.aux_joints)
    for name in names:
        if not model.existJointName(name):
            raise ConfigurationError(f"URDF joint does not exist: {name}")
        joint = model.joints[model.getJointId(name)]
        if joint.nq != 1:
            raise ConfigurationError(f"URDF joint {name!r} must have one configuration coordinate")
        joint_indices[name] = int(joint.idx_q)
    arms = {}
    for arm in profile.arms:
        if not model.existFrame(arm.ee_frame):
            raise ConfigurationError(f"URDF frame does not exist: {arm.ee_frame}")
        arms[arm.name] = (
            tuple(joint_indices[name] for name in arm.urdf_joint_names),
            int(model.getFrameId(arm.ee_frame)),
        )
    return _FKRuntime(
        np,
        pin,
        model,
        model.createData(),
        arms,
        {aux.urdf_joint: joint_indices[aux.urdf_joint] for aux in profile.aux_joints},
    )


def _state_values(
    states: Any,
    ref: StateFieldRef,
    descriptions: Mapping[str, Any] | None,
    width: int,
) -> Any:
    indices = ref.resolve_indices(descriptions)
    if len(indices) != width:
        raise DataInvariantError(
            f"state reference must resolve to {width} values, got {len(indices)}"
        )
    if any(index < 0 or index >= states.shape[1] for index in indices):
        raise DataInvariantError("state reference indices are out of bounds")
    return states[:, indices]


def _quaternion_rotations(runtime: _FKRuntime, values: Any, order: str) -> Any:
    np, pin = runtime.np, runtime.pin
    if order == "wxyz":
        values = values[:, [1, 2, 3, 0]]
    if not np.isfinite(values).all() or (np.linalg.norm(values, axis=1) == 0).any():
        raise DataInvariantError("quaternions must be finite and non-zero")
    return np.asarray(
        [
            pin.Quaternion(float(w), float(x), float(y), float(z)).toRotationMatrix()
            for x, y, z, w in values
        ]
    )


def _parse_profile(value: Mapping[str, Any]) -> RobotProfile:
    raw = _mapping(value, "profile")
    _reject_unknown_keys(
        raw,
        {
            "name",
            "robot_type",
            "end_effector",
            "urdf_path",
            "arms",
            "quat_order",
            "joint_unit",
            "aux_joints",
            "base_pose_pos_ref",
            "base_pose_quat_ref",
            "base_rotation",
            "base_translation",
            "profile_notes",
        },
        "profile",
    )
    name = _non_empty_string(raw.get("name"), "profile.name")
    robot_type = _non_empty_string(raw.get("robot_type"), "profile.robot_type")
    end_effector = _non_empty_string(raw.get("end_effector"), "profile.end_effector")
    urdf_path = _non_empty_string(raw.get("urdf_path"), "profile.urdf_path")
    quat_order = raw.get("quat_order", "xyzw")
    if not isinstance(quat_order, str) or quat_order not in {"xyzw", "wxyz"}:
        raise ConfigurationError("profile.quat_order must be 'xyzw' or 'wxyz'")
    joint_unit = raw.get("joint_unit", "rad")
    if not isinstance(joint_unit, str) or joint_unit not in {"rad", "deg"}:
        raise ConfigurationError("profile.joint_unit must be 'rad' or 'deg'")
    arms_raw = _non_empty_list(raw.get("arms"), "profile.arms")
    arms = tuple(_parse_arm(item, index) for index, item in enumerate(arms_raw))
    _require_unique((arm.name for arm in arms), "arm names")
    arm_joints = tuple(joint for arm in arms for joint in arm.urdf_joint_names)
    _require_unique(arm_joints, "joint mappings")

    aux_raw = raw.get("aux_joints", [])
    if not isinstance(aux_raw, list):
        raise ConfigurationError("profile.aux_joints must be a list")
    aux_joints = tuple(_parse_aux_joint(item, index) for index, item in enumerate(aux_raw))
    _require_unique((item.urdf_joint for item in aux_joints), "auxiliary joint mappings")
    _require_unique((*arm_joints, *(item.urdf_joint for item in aux_joints)), "joint mappings")

    base_pose_pos_ref = _optional_ref(raw.get("base_pose_pos_ref"), "profile.base_pose_pos_ref")
    base_pose_quat_ref = _optional_ref(raw.get("base_pose_quat_ref"), "profile.base_pose_quat_ref")
    if base_pose_pos_ref is not None:
        _require_ref_width(base_pose_pos_ref, 3, "profile.base_pose_pos_ref")
    if base_pose_quat_ref is not None:
        _require_ref_width(base_pose_quat_ref, 4, "profile.base_pose_quat_ref")
    base_rotation = _optional_matrix(raw.get("base_rotation"), "profile.base_rotation")
    base_translation = _optional_vector(raw.get("base_translation"), 3, "profile.base_translation")
    profile_notes = raw.get("profile_notes", "")
    if not isinstance(profile_notes, str):
        raise ConfigurationError("profile.profile_notes must be a string")
    return RobotProfile(
        name=name,
        robot_type=robot_type,
        end_effector=end_effector,
        urdf_path=urdf_path,
        arms=arms,
        quat_order=quat_order,
        joint_unit=joint_unit,
        aux_joints=aux_joints,
        base_pose_pos_ref=base_pose_pos_ref,
        base_pose_quat_ref=base_pose_quat_ref,
        base_rotation=base_rotation,
        base_translation=base_translation,
        profile_notes=profile_notes,
    )


def _parse_arm(value: object, index: int) -> ArmMapping:
    raw = _mapping(value, f"profile.arms[{index}]")
    _reject_unknown_keys(
        raw,
        {
            "name",
            "urdf_joint_names",
            "ee_frame",
            "joint_ref",
            "ee_pos_ref",
            "ee_quat_ref",
            "joint_signs",
            "tcp_offset",
            "tool_rotation",
        },
        f"profile.arms[{index}]",
    )
    name = _non_empty_string(raw.get("name"), f"profile.arms[{index}].name")
    joints = _non_empty_string_tuple(
        raw.get("urdf_joint_names"), f"profile.arms[{index}].urdf_joint_names"
    )
    _require_unique(joints, f"profile.arms[{index}].urdf_joint_names")
    joint_ref = _parse_ref(raw.get("joint_ref"), f"profile.arms[{index}].joint_ref")
    ee_pos_ref = _parse_ref(raw.get("ee_pos_ref"), f"profile.arms[{index}].ee_pos_ref")
    ee_quat_ref = _parse_ref(raw.get("ee_quat_ref"), f"profile.arms[{index}].ee_quat_ref")
    _require_ref_width(joint_ref, len(joints), f"profile.arms[{index}].joint_ref")
    _require_ref_width(ee_pos_ref, 3, f"profile.arms[{index}].ee_pos_ref")
    _require_ref_width(ee_quat_ref, 4, f"profile.arms[{index}].ee_quat_ref")
    joint_signs = _optional_float_tuple(
        raw.get("joint_signs"), f"profile.arms[{index}].joint_signs"
    )
    if joint_signs is not None and len(joint_signs) != len(joints):
        raise ConfigurationError(
            f"profile.arms[{index}].joint_signs length must match urdf_joint_names"
        )
    return ArmMapping(
        name=name,
        urdf_joint_names=joints,
        ee_frame=_non_empty_string(raw.get("ee_frame"), f"profile.arms[{index}].ee_frame"),
        joint_ref=joint_ref,
        ee_pos_ref=ee_pos_ref,
        ee_quat_ref=ee_quat_ref,
        joint_signs=joint_signs,
        tcp_offset=_optional_vector(raw.get("tcp_offset"), 3, f"profile.arms[{index}].tcp_offset"),
        tool_rotation=_optional_matrix(
            raw.get("tool_rotation"), f"profile.arms[{index}].tool_rotation"
        ),
    )


def _parse_aux_joint(value: object, index: int) -> AuxJointValue:
    raw = _mapping(value, f"profile.aux_joints[{index}]")
    _reject_unknown_keys(
        raw, {"urdf_joint", "ref", "const", "scale"}, f"profile.aux_joints[{index}]"
    )
    has_ref = "ref" in raw
    has_const = "const" in raw
    if has_ref == has_const:
        raise ConfigurationError(
            f"profile.aux_joints[{index}] requires exactly one of ref or const"
        )
    ref = _parse_ref(raw["ref"], f"profile.aux_joints[{index}].ref") if has_ref else None
    if ref is not None:
        _require_ref_width(ref, 1, f"profile.aux_joints[{index}].ref")
    return AuxJointValue(
        urdf_joint=_non_empty_string(
            raw.get("urdf_joint"), f"profile.aux_joints[{index}].urdf_joint"
        ),
        ref=ref,
        const=_finite_number(raw["const"], f"profile.aux_joints[{index}].const")
        if has_const
        else None,
        scale=_finite_number(raw.get("scale", 1.0), f"profile.aux_joints[{index}].scale"),
    )


def _optional_ref(value: object, label: str) -> StateFieldRef | None:
    return None if value is None else _parse_ref(value, label)


def _parse_ref(value: object, label: str) -> StateFieldRef:
    raw = _mapping(value, label)
    _reject_unknown_keys(raw, {"field", "start", "end", "abs_start", "abs_end"}, label)
    field = raw.get("field")
    if field is not None:
        field = _non_empty_string(field, f"{label}.field")
    start = _optional_index(raw.get("start"), f"{label}.start")
    end = _optional_index(raw.get("end"), f"{label}.end")
    if start is not None and end is not None and end <= start:
        raise ConfigurationError(f"{label} has an invalid half-open range")
    abs_start = _optional_index(raw.get("abs_start"), f"{label}.abs_start")
    abs_end = _optional_index(raw.get("abs_end"), f"{label}.abs_end")
    if (abs_start is None) != (abs_end is None):
        raise ConfigurationError(f"{label} has an incomplete absolute range")
    if abs_start is not None and abs_end is not None and abs_end <= abs_start:
        raise ConfigurationError(f"{label} has an invalid absolute half-open range")
    if field is None and abs_start is None:
        raise ConfigurationError(f"{label} requires field or an absolute range")
    return StateFieldRef(field, start, end, abs_start, abs_end)


def _require_ref_width(reference: StateFieldRef, width: int, label: str) -> None:
    for start, end in ((reference.start, reference.end), (reference.abs_start, reference.abs_end)):
        if end is not None and end - (start or 0) != width:
            raise ConfigurationError(f"{label} must resolve to {width} values")


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ConfigurationError(f"{label} must be a mapping")
    return value


def _reject_unknown_keys(raw: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(raw).difference(allowed)
    if unknown:
        raise ConfigurationError(f"{label} contains unknown keys: {', '.join(sorted(unknown))}")


def _non_empty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{label} must be a non-empty string")
    return value


def _non_empty_list(value: object, label: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ConfigurationError(f"{label} must be a non-empty list")
    return value


def _non_empty_string_tuple(value: object, label: str) -> tuple[str, ...]:
    return tuple(
        _non_empty_string(item, f"{label}[{index}]")
        for index, item in enumerate(_non_empty_list(value, label))
    )


def _require_unique(values: Iterable[str], label: str) -> None:
    items = tuple(values)
    if len(items) != len(set(items)):
        raise ConfigurationError(f"duplicate {label}")


def _optional_index(value: object, label: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigurationError(f"{label} must be a non-negative integer")
    return value


def _finite_number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigurationError(f"{label} must be finite")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ConfigurationError(f"{label} must be finite")
    return float(value)


def _optional_float_tuple(value: object, label: str) -> tuple[float, ...] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ConfigurationError(f"{label} must be a list")
    return tuple(_finite_number(item, f"{label}[{index}]") for index, item in enumerate(value))


def _optional_vector(value: object, width: int, label: str) -> tuple[float, float, float] | None:
    if value is None:
        return None
    values = _optional_float_tuple(value, label)
    if values is None or len(values) != width:
        raise ConfigurationError(f"{label} must contain exactly three values")
    return values[0], values[1], values[2]


def _optional_matrix(
    value: object,
    label: str,
) -> tuple[tuple[float, float, float], ...] | None:
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ConfigurationError(f"{label} must be a 3x3 matrix")
    rows: list[tuple[float, float, float]] = []
    for index, row in enumerate(value):
        parsed_row = _optional_vector(row, 3, f"{label}[{index}]")
        if parsed_row is None:  # pragma: no cover - value is a matrix row
            raise ConfigurationError(f"{label} must be a 3x3 matrix")
        rows.append(parsed_row)
    matrix = tuple(rows)
    tolerance = 1e-5
    for left in range(3):
        for right in range(3):
            product = sum(matrix[index][left] * matrix[index][right] for index in range(3))
            if not math.isclose(
                product,
                1.0 if left == right else 0.0,
                rel_tol=0.0,
                abs_tol=tolerance,
            ):
                raise ConfigurationError(f"{label} must be a proper rotation matrix")
    determinant = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    if not math.isclose(determinant, 1.0, rel_tol=0.0, abs_tol=tolerance):
        raise ConfigurationError(f"{label} must be a proper rotation matrix")
    return matrix
