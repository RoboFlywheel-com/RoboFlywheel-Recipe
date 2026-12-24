from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.models import Episode, EpisodeRef, GovernanceOutcome, SourceRef
from recipe.common.core.tasks import EpisodeTask
from recipe.govern.stages.operators.fk_consistency_validate import StateFieldRef, _parse_profile


def _minimal_profile(urdf_path: Path) -> dict[str, object]:
    return {
        "name": "test_gripper",
        "robot_type": "test",
        "end_effector": "gripper",
        "urdf_path": str(urdf_path),
        "quat_order": "xyzw",
        "joint_unit": "rad",
        "arms": [
            {
                "name": "left",
                "urdf_joint_names": ["arm_joint"],
                "ee_frame": "tool",
                "joint_ref": {
                    "field": "state/joint/position",
                    "start": 0,
                    "end": 1,
                    "abs_start": 0,
                    "abs_end": 1,
                },
                "ee_pos_ref": {
                    "field": "state/end/position",
                    "start": 0,
                    "end": 3,
                    "abs_start": 1,
                    "abs_end": 4,
                },
                "ee_quat_ref": {
                    "field": "state/end/orientation",
                    "start": 0,
                    "end": 4,
                    "abs_start": 4,
                    "abs_end": 8,
                },
            }
        ],
    }


def test_state_field_ref_prefers_semantic_indices_and_supports_absolute_fallback() -> None:
    semantic = StateFieldRef(
        field="state/joint/position",
        start=1,
        end=3,
        abs_start=8,
        abs_end=10,
    )
    descriptions = {"state/joint/position": {"indices": [4, 5, 6, 7]}}

    assert semantic.resolve_indices(descriptions) == (5, 6)
    assert semantic.resolve_indices(None) == (8, 9)


def test_profile_parser_retains_aidata_names_and_rejects_invalid_shapes(tmp_path: Path) -> None:
    profile = _parse_profile(_minimal_profile(tmp_path / "robot.urdf"))

    assert profile.quat_order == "xyzw"
    assert profile.arms[0].ee_pos_ref.field == "state/end/position"
    assert profile.arms[0].ee_quat_ref.abs_start == 4

    invalid = _minimal_profile(tmp_path / "robot.urdf")
    invalid["quat_order"] = "zwxy"
    with pytest.raises(ConfigurationError, match="quat_order"):
        _parse_profile(invalid)


def test_profile_parser_preserves_remote_urdf_uri() -> None:
    profile = _minimal_profile(Path("robot.urdf"))
    profile["urdf_path"] = "oss://example-bucket/models/a2d.urdf"

    assert _parse_profile(profile).urdf_path == "oss://example-bucket/models/a2d.urdf"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda profile: profile.update(unexpected=True), "unknown"),
        (lambda profile: profile.update(name=""), "name"),
        (lambda profile: profile.update(arms=[]), "arms"),
        (lambda profile: profile["arms"][0].update(ee_pos_ref={"abs_start": 1}), "abs"),
        (lambda profile: profile["arms"][0]["joint_ref"].update(end=0), "range"),
        (lambda profile: profile["arms"][0].update(joint_signs=[float("nan")]), "finite"),
        (lambda profile: profile["arms"][0].update(tcp_offset=[0, 0]), "three"),
        (lambda profile: profile["arms"][0].update(tool_rotation=[[1, 0, 0]] * 2), "3x3"),
        (lambda profile: profile.update(base_translation=[0, 0, float("inf")]), "finite"),
        (lambda profile: profile.update(cameras=[]), "cameras"),
        (lambda profile: profile.update(finger_geom_pattern="x"), "finger_geom_pattern"),
    ],
)
def test_profile_parser_rejects_invalid_configuration(
    tmp_path: Path,
    mutate: object,
    match: str,
) -> None:
    profile = deepcopy(_minimal_profile(tmp_path / "robot.urdf"))
    assert callable(mutate)
    mutate(profile)

    with pytest.raises(ConfigurationError, match=match):
        _parse_profile(profile)


def test_profile_parser_rejects_duplicate_mappings_and_ambiguous_aux(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    arms = profile["arms"]
    assert isinstance(arms, list)
    duplicated_arm = deepcopy(arms[0])
    assert isinstance(duplicated_arm, dict)
    duplicated_arm["name"] = "right"
    profile["arms"] = [arms[0], duplicated_arm]
    with pytest.raises(ConfigurationError, match="duplicate joint"):
        _parse_profile(profile)

    profile = _minimal_profile(tmp_path / "robot.urdf")
    profile["aux_joints"] = [
        {
            "urdf_joint": "finger_joint",
            "ref": {"abs_start": 8, "abs_end": 9},
            "const": 0.0,
        }
    ]
    with pytest.raises(ConfigurationError, match="exactly one"):
        _parse_profile(profile)


def test_profile_parser_rejects_joint_sign_length_mismatch(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    arms = profile["arms"]
    assert isinstance(arms, list)
    arm = arms[0]
    assert isinstance(arm, dict)
    arm["joint_signs"] = [1.0, -1.0]

    with pytest.raises(ConfigurationError, match="joint_signs"):
        _parse_profile(profile)


def test_profile_parser_validates_implicit_reference_start_width(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    arms = profile["arms"]
    assert isinstance(arms, list)
    arm = arms[0]
    assert isinstance(arm, dict)
    arm["ee_pos_ref"] = {"field": "state/end/position", "end": 4}

    with pytest.raises(ConfigurationError, match="3 values"):
        _parse_profile(profile)


def test_profile_parser_validates_auxiliary_reference_width(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    profile["aux_joints"] = [
        {
            "urdf_joint": "finger_joint",
            "ref": {"field": "state/finger/position", "start": 0, "end": 2},
        }
    ]

    with pytest.raises(ConfigurationError, match="1 values"):
        _parse_profile(profile)


@pytest.mark.parametrize(("field", "invalid"), [("quat_order", []), ("joint_unit", {})])
def test_profile_parser_rejects_non_string_conventions(
    tmp_path: Path,
    field: str,
    invalid: object,
) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    profile[field] = invalid

    with pytest.raises(ConfigurationError, match=field):
        _parse_profile(profile)


def test_profile_parser_rejects_unrepresentable_numbers(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    arms = profile["arms"]
    assert isinstance(arms, list)
    arm = arms[0]
    assert isinstance(arm, dict)
    arm["joint_signs"] = [10**400]

    with pytest.raises(ConfigurationError, match="finite"):
        _parse_profile(profile)


@pytest.mark.parametrize(
    ("location", "matrix"),
    [
        ("base", [[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
        ("base", [[1, 0.1, 0], [0, 1, 0], [0, 0, 1]]),
        ("tool", [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ],
)
def test_profile_parser_rejects_improper_rotation_matrices(
    tmp_path: Path, location: str, matrix: list[list[float]]
) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    if location == "base":
        profile["base_rotation"] = matrix
    else:
        arms = profile["arms"]
        assert isinstance(arms, list)
        arms[0]["tool_rotation"] = matrix

    with pytest.raises(ConfigurationError, match="proper rotation"):
        _parse_profile(profile)


def test_profile_parser_accepts_rounded_rotation_matrix(tmp_path: Path) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    profile["base_rotation"] = [
        [0.707107, -0.707107, 0],
        [0.707107, 0.707107, 0],
        [0, 0, 1],
    ]

    parsed = _parse_profile(profile)

    assert parsed.base_rotation is not None


def _write_test_urdf(path: Path) -> None:
    path.write_text(
        """<?xml version="1.0"?>
<robot name="test_robot">
  <link name="base"/>
  <link name="tool"/>
  <joint name="arm_joint" type="revolute">
    <parent link="base"/>
    <child link="tool"/>
    <origin xyz="1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )


def _episode(states: list[list[float]], *, episode_index: int = 0) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key=str(episode_index),
        source_order=episode_index,
    )
    return Episode(
        EpisodeRef.from_source(source, frame_count=len(states)),
        fields={"observation.state": states},
        metadata={
            "field_metadata": {
                "observation.state": {
                    "field_descriptions": {
                        "state/joint/position": {"indices": [0]},
                        "state/end/position": {"indices": [1, 2, 3]},
                        "state/end/orientation": {"indices": [4, 5, 6, 7]},
                    }
                }
            }
        },
    )


def _operator(tmp_path: Path, **kwargs: Any) -> Any:
    pytest.importorskip("pinocchio")
    from recipe.govern.stages.operators.fk_consistency_validate import FKConsistencyValidateOperator

    path = tmp_path / "robot.urdf"
    _write_test_urdf(path)
    profile = kwargs.pop("profile", _minimal_profile(path))
    operator = FKConsistencyValidateOperator(profile=profile, **kwargs)
    operator.setup()
    return operator


@pytest.mark.parametrize(("x", "passed", "error_mm"), [(1, True, 0), (1.01, False, 10)])
def test_fk_happy_path_and_threshold_preserve_active_episode(
    tmp_path: Path, x: float, passed: bool, error_mm: float
) -> None:
    operator = _operator(tmp_path)
    episode = _episode([[0, x, 0, 0, 0, 0, 0, 1]] * 3)

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"][operator.name]
    assert set(result) == {
        "robot_type",
        "profile_name",
        "passed",
        "num_frames",
        "pos_err_mm_p95",
        "rot_err_deg_p95",
        "flag_reasons",
        "error",
        "details",
    }
    assert result["passed"] is passed
    assert result["num_frames"] == 3
    assert result["pos_err_mm_p95"] == pytest.approx(error_mm)
    assert result["rot_err_deg_p95"] == pytest.approx(0)
    assert result["error"] == ""
    assert bool(result["flag_reasons"]) is (not passed)
    assert result["details"] == [
        {
            "arm_name": "left",
            "num_frames": 3,
            "pos_err_mm_p50": pytest.approx(error_mm),
            "pos_err_mm_p95": pytest.approx(error_mm),
            "pos_err_mm_max": pytest.approx(error_mm),
            "rot_err_deg_p50": pytest.approx(0),
            "rot_err_deg_p95": pytest.approx(0),
            "rot_err_deg_max": pytest.approx(0),
        }
    ]
    assert episode.is_active
    assert len(episode.governance) == 1
    assert episode.governance[0].outcome is GovernanceOutcome.PASSED


@pytest.mark.parametrize(
    ("joint_unit", "joint_value"),
    [("rad", math.pi / 2), ("deg", 90.0)],
)
def test_fk_applies_joint_units(tmp_path: Path, joint_unit: str, joint_value: float) -> None:
    profile = _minimal_profile(tmp_path / "robot.urdf")
    profile["joint_unit"] = joint_unit
    operator = _operator(tmp_path, profile=profile)
    angle = math.pi / 2
    state = [joint_value, 1.0, 0.0, 0.0, 0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]
    episode = _episode([state, state, state])

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"][operator.name]
    assert result["pos_err_mm_p95"] == pytest.approx(0.0, abs=1e-8)
    assert result["rot_err_deg_p95"] == pytest.approx(0.0, abs=1e-8)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("state_key", ""),
        ("pos_err_threshold_mm", -1),
        ("rot_err_threshold_deg", float("nan")),
        ("frame_stride", 0),
        ("frame_stride", True),
    ],
)
def test_fk_constructor_rejects_invalid_options(tmp_path: Path, option: str, value: Any) -> None:
    from recipe.govern.stages.operators.fk_consistency_validate import FKConsistencyValidateOperator

    with pytest.raises(ConfigurationError, match=option):
        FKConsistencyValidateOperator(
            profile=_minimal_profile(tmp_path / "robot.urdf"), **{option: value}
        )


@pytest.mark.parametrize("target", ["urdf_path", "urdf_joint_names", "ee_frame"])
def test_fk_setup_rejects_missing_model_references(tmp_path: Path, target: str) -> None:
    profile: Any = _minimal_profile(tmp_path / "robot.urdf")
    if target == "urdf_path":
        profile[target] = str(tmp_path / "missing.urdf")
    else:
        profile["arms"][0][target] = ["missing"] if target == "urdf_joint_names" else "missing"
    with pytest.raises(ConfigurationError):
        _operator(tmp_path, profile=profile)


@pytest.mark.parametrize(
    ("states", "message"),
    [
        ([], "non-empty"),
        ([[0.0], [math.nan]], "finite"),
        ([[0.0, 1.0]], "out of bounds"),
        ([[0, 1, 0, 0, 0, 0, 0, 0]], "non-zero"),
    ],
)
def test_fk_bad_episode_keeps_error_result_without_failing_episode(
    tmp_path: Path, states: list[list[float]], message: str
) -> None:
    operator = _operator(tmp_path)
    bad = _episode(states)
    good = _episode([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], episode_index=1)
    operator.process(EpisodeTask.from_episodes([bad, good]))

    result = bad.metadata["operator_results"][operator.name]
    assert result["passed"] is False
    assert message in result["error"]
    assert result["num_frames"] == 0
    assert result["details"] == []
    assert result["flag_reasons"] == []
    assert bad.is_active
    assert len(bad.governance) == 1
    assert bad.governance[0].outcome is GovernanceOutcome.PASSED
    assert good.metadata["operator_results"][operator.name]["passed"] is True


def test_fk_ragged_state_keeps_error_result_without_failing_episode(tmp_path: Path) -> None:
    operator = _operator(tmp_path)
    valid_state = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    bad = _episode([valid_state, [0.0]])
    good = _episode([valid_state], episode_index=1)

    operator.process(EpisodeTask.from_episodes([bad, good]))

    result = bad.metadata["operator_results"][operator.name]
    assert result["passed"] is False
    assert result["error"]
    assert result["num_frames"] == 0
    assert result["details"] == []
    assert result["flag_reasons"] == []
    assert bad.is_active
    assert len(bad.governance) == 1
    assert bad.governance[0].outcome is GovernanceOutcome.PASSED
    assert good.metadata["operator_results"][operator.name]["passed"] is True
    assert good.is_active


def test_fk_state_overflow_records_bad_episode_and_continues_task(tmp_path: Path) -> None:
    operator = _operator(tmp_path)
    bad = _episode([[10**400, 1, 0, 0, 0, 0, 0, 1]])
    good = _episode([[0, 1, 0, 0, 0, 0, 0, 1]], episode_index=1)

    operator.process(EpisodeTask.from_episodes([bad, good]))

    bad_result = bad.metadata["operator_results"][operator.name]
    assert bad_result["passed"] is False
    assert bad_result["error"]
    assert bad_result["num_frames"] == 0
    assert bad_result["details"] == []
    assert bad_result["flag_reasons"] == []
    assert bad.is_active
    assert len(bad.governance) == 1
    assert bad.governance[0].outcome is GovernanceOutcome.PASSED
    assert good.metadata["operator_results"][operator.name]["passed"] is True
    assert good.is_active
    assert len(good.governance) == 1
    assert good.governance[0].outcome is GovernanceOutcome.PASSED


def test_fk_applies_joint_tool_base_and_odom_transforms_in_order(tmp_path: Path) -> None:
    profile: Any = _minimal_profile(tmp_path / "robot.urdf")
    profile.update(
        joint_unit="deg",
        quat_order="wxyz",
        base_rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        base_translation=[2, 0, 0],
        base_pose_pos_ref={"abs_start": 8, "abs_end": 11},
        base_pose_quat_ref={"abs_start": 11, "abs_end": 15},
    )
    profile["arms"][0].update(
        joint_signs=[-1],
        tcp_offset=[1, 0, 0],
        tool_rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    )
    operator = _operator(tmp_path, profile=profile, frame_stride=2)
    # Joint +90°, TCP=(1,1,0), base=(1,1,0), odom Rz(180°)+(3,4,0)=(2,3,0).
    # Orientation is 90+90+90+180=450°; prototype expects unit quaternions.
    half = math.sqrt(0.5)
    row: list[float] = [-90, 2, 3, 0, half, 0, 0, half, 3, 4, 0, 0, 0, 0, 1]
    episode = _episode([row, [0] * 15, row, [0] * 15, row, [0] * 15])
    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"][operator.name]
    assert result["passed"] is True
    assert result["num_frames"] == 3
    assert result["pos_err_mm_p95"] == pytest.approx(0, abs=1e-9)
    assert result["rot_err_deg_p95"] == pytest.approx(0, abs=2e-6)


@pytest.mark.parametrize("source", ["ref", "const"])
def test_fk_auxiliary_joint_scale_affects_real_fk(tmp_path: Path, source: str) -> None:
    pytest.importorskip("pinocchio")
    from recipe.govern.stages.operators.fk_consistency_validate import FKConsistencyValidateOperator

    path = tmp_path / "robot.urdf"
    _write_test_urdf(path)
    path.write_text(
        path.read_text().replace(
            '<link name="tool"/>',
            '<link name="tool"/><link name="tcp"/>'
            '<joint name="extension" type="prismatic">'
            '<parent link="tool"/><child link="tcp"/><axis xyz="1 0 0"/>'
            '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>',
        )
    )
    profile: Any = _minimal_profile(path)
    profile["arms"][0]["ee_frame"] = "tcp"
    aux: dict[str, Any] = {"urdf_joint": "extension", "scale": 2}
    aux[source] = {"abs_start": 8, "abs_end": 9} if source == "ref" else 0.25
    profile["aux_joints"] = [aux]
    operator = FKConsistencyValidateOperator(profile=profile)
    operator.setup()
    episode = _episode([[0, 1.5, 0, 0, 0, 0, 0, 1, 0.25]])
    operator.process(EpisodeTask.from_episodes([episode]))
    result = episode.metadata["operator_results"][operator.name]
    assert result["pos_err_mm_p95"] == pytest.approx(0.0, abs=1e-8)
    assert result["rot_err_deg_p95"] == pytest.approx(0.0, abs=1e-8)


def test_fk_double_arm_reports_nonuniform_statistics_and_worst_arm(tmp_path: Path) -> None:
    pytest.importorskip("pinocchio")
    from recipe.govern.stages.operators.fk_consistency_validate import FKConsistencyValidateOperator

    path = tmp_path / "double-arm.urdf"
    path.write_text(
        """<robot name="double_arm">
  <link name="base"/><link name="left_pivot"/><link name="left_tool"/>
  <link name="right_pivot"/><link name="right_tool"/>
  <joint name="left_z" type="revolute"><parent link="base"/><child link="left_pivot"/>
    <origin xyz="1 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/></joint>
  <joint name="left_y" type="revolute"><parent link="left_pivot"/><child link="left_tool"/>
    <origin xyz="1 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/></joint>
  <joint name="right_x" type="revolute"><parent link="base"/><child link="right_pivot"/>
    <origin xyz="0 1 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/></joint>
  <joint name="right_z" type="revolute"><parent link="right_pivot"/><child link="right_tool"/>
    <origin xyz="0 1 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/></joint>
</robot>""",
        encoding="utf-8",
    )
    profile: dict[str, object] = {
        "name": "double_arm",
        "robot_type": "test",
        "end_effector": "gripper",
        "urdf_path": str(path),
        "quat_order": "xyzw",
        "joint_unit": "rad",
        "arms": [
            {
                "name": "left",
                "urdf_joint_names": ["left_z", "left_y"],
                "ee_frame": "left_tool",
                "joint_ref": {"abs_start": 0, "abs_end": 2},
                "ee_pos_ref": {"abs_start": 2, "abs_end": 5},
                "ee_quat_ref": {"abs_start": 5, "abs_end": 9},
            },
            {
                "name": "right",
                "urdf_joint_names": ["right_x", "right_z"],
                "ee_frame": "right_tool",
                "joint_ref": {"abs_start": 9, "abs_end": 11},
                "ee_pos_ref": {"abs_start": 11, "abs_end": 14},
                "ee_quat_ref": {"abs_start": 14, "abs_end": 18},
            },
        ],
    }
    left_quaternions = [
        [-0.5, 0.5, 0.5, 0.5],
        [-0.4545194776720438, 0.541675220419702, 0.541675220419702, 0.4545194776720438],
        [-0.4055797876726389, 0.5792279653395693, 0.5792279653395693, 0.4055797876726389],
        [-0.29883623873011994, 0.6408563820557887, 0.6408563820557887, 0.29883623873011994],
    ]
    right_quaternions = [
        [0.477714417108261, -0.521333804473597, 0.521333804473597, 0.477714417108261],
        [0.4304593345768795, -0.5609855267969311, 0.5609855267969311, 0.4304593345768795],
        [0.3799281965909153, -0.5963678105290182, 0.5963678105290182, 0.3799281965909153],
        [0.2418447626479753, -0.6644630243886749, 0.6644630243886749, 0.2418447626479753],
    ]
    states = [
        [
            math.pi / 2,
            math.pi / 2,
            1 + left_mm / 1000,
            1,
            0,
            *left_quaternions[index],
            math.pi / 2,
            math.pi / 2,
            right_mm / 1000,
            1,
            1,
            *right_quaternions[index],
        ]
        for index, (left_mm, right_mm) in enumerate(
            zip((0, 10, 20, 40), (5, 15, 25, 35), strict=True)
        )
    ]
    source = SourceRef("lerobot_v21", "file:///dataset", "double", 0)
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=4),
        fields={"observation.state": states},
    )
    operator = FKConsistencyValidateOperator(
        profile=profile,
        pos_err_threshold_mm=100,
        rot_err_threshold_deg=100,
    )
    operator.setup()

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"][operator.name]
    assert result["pos_err_mm_p95"] == pytest.approx(37.0)
    assert result["rot_err_deg_p95"] == pytest.approx(46.25)
    assert result["details"] == [
        {
            "arm_name": "left",
            "num_frames": 4,
            "pos_err_mm_p50": pytest.approx(15.0),
            "pos_err_mm_p95": pytest.approx(37.0),
            "pos_err_mm_max": pytest.approx(40.0),
            "rot_err_deg_p50": pytest.approx(15.0),
            "rot_err_deg_p95": pytest.approx(37.0),
            "rot_err_deg_max": pytest.approx(40.0),
        },
        {
            "arm_name": "right",
            "num_frames": 4,
            "pos_err_mm_p50": pytest.approx(20.0),
            "pos_err_mm_p95": pytest.approx(33.5),
            "pos_err_mm_max": pytest.approx(35.0),
            "rot_err_deg_p50": pytest.approx(20.0),
            "rot_err_deg_p95": pytest.approx(46.25),
            "rot_err_deg_max": pytest.approx(50.0),
        },
    ]
