import hashlib
import json
from copy import deepcopy

import pytest
from tests.robot_alignment_fixtures import alignment_contract
from tests.unit.govern.stages.operators.test_robot_alignment import make_episode, make_operator

from recipe.common.core import EpisodeTask
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.media._artifacts import read_operator_file
from recipe.govern.stages.operators.robot_alignment import RobotAlignmentOperator

np = pytest.importorskip("numpy")


def recorded_contract():
    contract = alignment_contract()
    contract["arms"][0]["action"]["semantics"] = "recorded_absolute_target"
    for role in ("state", "action"):
        rotation = contract["arms"][0][role]["pose"]["input"]["rotation"]
        rotation.update(encoding="quaternion_xyzw", unit="unitless")
        rotation["input"].update(column="quaternion", slice=[0, 4])
    contract["arms"][0]["action"]["hand"][0]["map"].update(
        input={"column": "command", "slice": [0, 1], "layout": "scalar_or_width1"},
        a=0.5,
        b=0.5,
        allowed_input_values=[-1.0, 1.0],
    )
    for view in contract["views"]:
        view["camera"]["distortion"] = None
    contract["views"][0]["camera"].update(
        axes="opengl", extrinsics={"mode": "fixed", "T_base_camera": np.eye(4).tolist()}
    )
    mounted = np.eye(4)
    mounted[0, 3] = 0.2
    contract["views"][1]["camera"]["extrinsics"] = dict(
        mode="tcp_mounted", arm="arm0", T_tcp_camera=mounted.tolist()
    )
    return contract


def test_recorded_quaternion_scalar_hand_and_supplied_camera_geometry():
    episode = make_episode()
    episode.fields["quaternion"] = [[0, 0, 0, 1]] * 3
    episode.fields["command"] = [1.0, -1.0, 1.0]
    operator = make_operator(recorded_contract())
    operator.process_episode(episode)
    np.testing.assert_allclose(np.asarray(episode.fields["action"])[:, -1], [1, 0, 1])
    cameras = episode.metadata["operator_results"]["robot_alignment"]["cameras"]
    assert cameras["main"]["axes"] == "opengl"
    assert cameras["main"]["distortion"] is None
    assert cameras["wrist"]["T_tcp_camera"][0][3] == 0.2
    assert operator.semantics["action"]["semantics"] == "recorded_absolute_target"


def fk_contract():
    contract = alignment_contract()
    document = (
        '<robot name="test"><link name="base"/><link name="hand"/>'
        '<joint name="joint" type="revolute"><parent link="base"/>'
        '<child link="hand"/><origin xyz="1 0 0" rpy="0 0 0"/>'
        '<axis xyz="0 0 1"/></joint></robot>'
    )
    model = dict(uri="toy.urdf", sha256=hashlib.sha256(document.encode()).hexdigest())
    for role in ("state", "action"):
        contract["arms"][0][role]["pose"] = dict(
            mode="fk",
            source_frame="base",
            link="hand",
            fk=dict(
                model=model,
                joints=dict(
                    input=dict(column="joints", slice=[0, 1], layout="vector"),
                    names=["joint"],
                    unit="rad",
                ),
            ),
            T_source_pose_parent=np.eye(4).tolist(),
        )
    contract["arms"][0]["tcp"]["T_parent_tcp"] = np.eye(4).tolist()
    contract["arms"][0]["tcp"]["T_parent_tcp"][0][3] = 0.5
    for view in contract["views"]:
        view["camera"] = None
    return contract, {"urdf_documents": {"toy.urdf": document}}


def test_fk_uses_model_joint_axis_origin_and_tcp_without_guessing_cameras():
    contract, resources = fk_contract()
    episode = make_episode()
    episode.fields["joints"] = [[0], [np.pi / 2], [np.pi]]
    make_operator(contract, resources=resources, episode_keys=["0"]).process_episode(episode)
    state = np.asarray(episode.fields["observation.state"])
    np.testing.assert_allclose(state[:, :3], [[1.5, 0, 0], [1, 0.5, 0], [0.5, 0, 0]], atol=1e-7)
    assert (
        episode.metadata["operator_results"]["robot_alignment"]["cameras"]["main"]["camera"] is None
    )
    resources["urdf_documents"]["toy.urdf"] += " "
    with pytest.raises(ConfigurationError, match="SHA|sha|hash"):
        make_operator(contract, resources=resources, episode_keys=["0"])


def test_unit_selection_filters_before_fk_and_emits_only_null_invalid_placeholders():
    contract, resources = fk_contract()
    resources["unit_selection"] = dict(
        input_uri="file:///dataset",
        unit=contract["unit"],
        all_rows_must_match=True,
        required_views=["main", "wrist"],
        on_other="exclude_from_this_unit",
        predicates=[dict(columns=["feedback"], op="all_rows_equal", value=[99])],
    )
    episode = make_episode()
    operator = make_operator(contract, resources=resources)
    operator.process(EpisodeTask.from_episodes([episode]))
    assert not episode.is_active
    assert episode.terminal_outcome.value == "filtered"
    assert episode.fields["observation.state"] == [[None] * 8] * 3
    assert episode.fields["state_valid"] == [[False]] * 3
    assert episode.fields["action_hand_valid"] == [[False]] * 3
    assert "operator_artifacts" not in episode.metadata


def test_relative_urdf_is_hash_checked_and_frozen_with_alignment_file(tmp_path):
    contract, resources = fk_contract()
    model = tmp_path / "toy.urdf"
    model.write_text(resources["urdf_documents"]["toy.urdf"])
    path = tmp_path / "alignment.json"
    path.write_text(json.dumps(contract))
    operator = RobotAlignmentOperator(alignment_path=str(path), episode_keys=["0"])
    model.write_text("<robot/>")
    path.unlink()
    episode = make_episode()
    episode.fields["joints"] = [[0]] * 3
    operator.process_episode(episode)
    assert episode.fields["observation.state"][0][0] == 1.5


def test_declared_fixed_joint_fills_omitted_urdf_dof_without_guessing():
    contract, resources = fk_contract()
    doc = resources["urdf_documents"]["toy.urdf"]
    doc = doc.replace('<parent link="base"/>', '<parent link="mount"/>').replace(
        "</robot>",
        '<link name="mount"/><joint name="lift" type="prismatic">'
        '<parent link="base"/><child link="mount"/><axis xyz="0 0 1"/></joint></robot>',
    )
    resources["urdf_documents"]["toy.urdf"] = doc
    for role in ("state", "action"):
        contract["arms"][0][role]["pose"]["fk"]["model"]["sha256"] = hashlib.sha256(
            doc.encode()
        ).hexdigest()
    with pytest.raises(ConfigurationError, match="FK joint names"):
        make_operator(contract, resources=resources, episode_keys=["0"])
    resources["fixed_joint_positions"] = {"lift": 0.25}
    result = make_episode()
    result.fields["joints"] = [[0.0]] * 3
    make_operator(contract, resources=resources, episode_keys=["0"]).process_episode(result)
    assert result.fields["observation.state"][0][:3] == [1.5, 0.0, 0.25]


def test_fk_source_link_is_bound_separately_from_logical_frame(tmp_path):
    contract, resources = fk_contract()
    frames = contract["base"]["source_frames"]
    frames["logical_base"] = frames.pop("base")
    frames["logical_base"]["T_base_source"][0][3] = 3.0
    for role in ("state", "action"):
        contract["arms"][0][role]["pose"]["source_frame"] = "logical_base"
    with pytest.raises(ConfigurationError, match="link is absent"):
        make_operator(contract, resources=resources, episode_keys=["0"])
    (tmp_path / "toy.urdf").write_text(resources["urdf_documents"]["toy.urdf"])
    (tmp_path / "alignment.json").write_text(json.dumps(contract))
    links = tmp_path / "links.json"
    links.write_text(json.dumps({"logical_base": "base"}))
    execution = tmp_path / "execution.json"
    execution.write_text(
        json.dumps(
            {
                "schema_version": "curator.robot_alignment.v1",
                "alignment": "alignment.json",
                "source_uri": "file:///dataset",
                "episode_keys": ["0"],
                "resource_paths": {"fk_source_links": links.name},
            }
        )
    )
    operator = make_operator(alignment_path=str(execution))
    for invalid in ({"logical_base": "wrong"}, {"logical_base": "base", "extra": "base"}):
        links.write_text(json.dumps(invalid))
        with pytest.raises(ConfigurationError, match="link is absent|source frames not used"):
            make_operator(alignment_path=str(execution))
    episode = make_episode()
    episode.fields["joints"] = [[0]] * 3
    operator.process_episode(episode)
    assert episode.fields["observation.state"][0][:3] == [4.5, 0.0, 0.0]
    assert episode.fields["action"][0][:3] == [4.5, 0.0, 0.0]


def quality_case():
    contract = alignment_contract()
    left = contract["arms"][0]
    left["side"] = "left"
    right = deepcopy(left)
    right.update(id="arm1", side="right")
    for role in ("state", "action"):
        right[role]["pose"]["input"]["position"]["input"]["column"] = "missing_invalid_arm"
    contract["arms"].append(right)
    contract["output"]["hand_validity_columns"] = dict(
        state="state_hand_valid", action="action_hand_valid"
    )
    policy = dict(
        unit=contract["unit"],
        source_uri="file:///dataset",
        chassis=dict(used_in_state_or_action=False),
        pose_and_command_validity=dict(
            source="explicit_episode_arm_quality_metadata",
            scope="sample_confirmed",
            arm_order=["left", "right"],
            dims_per_arm=8,
            valid_rows=dict(state="state_valid", action="action_valid"),
            hand_valid_rows=dict(state="state_hand_valid", action="action_hand_valid"),
            missing_arm_value="null_with_false_validity",
            sample_records=[
                dict(
                    sample_episode=0,
                    source_episode=0,
                    arms=dict(
                        left=dict(valid=True, reason=None), right=dict(valid=False, reason="frozen")
                    ),
                )
            ],
        ),
    )
    episode = make_episode()
    return contract, policy, episode


def test_explicit_arm_quality_produces_null_slots_and_separate_training_validity():
    contract, policy, episode = quality_case()
    make_operator(
        contract, resources={"quality_policy": policy}, training_valid=False
    ).process_episode(episode)
    assert all(row[8:] == [None] * 8 for row in episode.fields["observation.state"])
    assert episode.fields["state_valid"] == [[True, False]] * 3
    assert episode.fields["action_hand_valid"] == [[True, False]] * 3
    assert episode.fields["state_training_valid"] == [[False, False]] * 3


@pytest.mark.parametrize("kind", ["pose", "role", "hand"])
def test_validity_column_collisions_fail_during_static_validation(kind):
    contract, policy, _ = quality_case()
    rules = policy["pose_and_command_validity"]
    if kind == "pose":
        rules["valid_rows"]["state"] = "observation.state"
    elif kind == "role":
        rules["valid_rows"]["action"] = rules["valid_rows"]["state"]
    else:
        contract["output"]["hand_validity_columns"]["action"] = "state_hand_valid"
        rules["hand_valid_rows"]["action"] = "state_hand_valid"
    with pytest.raises(ConfigurationError, match="collision|distinct|conflict"):
        RobotAlignmentOperator.validate_configuration(
            alignment=contract, resources={"quality_policy": policy}
        )


def osc_case():
    contract = recorded_contract()
    action = contract["arms"][0]["action"]["pose"]["input"]
    action["position"]["input"] = dict(
        column="__alignment.osc_goal_world", slice=[0, 3], layout="vector"
    )
    action["rotation"]["input"] = dict(
        column="__alignment.osc_goal_world", slice=[3, 7], layout="vector"
    )
    params = dict(
        controller=dict(
            kind="OSC_POSE",
            delta_frame="world",
            rotation_multiplication="left",
            zero_rotation_goal="previous_goal_orientation",
            initial_goal_orientation="first_state_grip_site_orientation",
            time_offset=0,
            input_min=-1.0,
            input_max=1.0,
            delta_scale=[0.05] * 3 + [0.5] * 3,
        ),
        inputs=dict(
            parquet=dict(
                position="position",
                orientation="quaternion",
                position_delta="dx",
                rotation_delta="dr",
            )
        ),
        T_right_hand_grip_site=np.eye(4).tolist(),
        prepared_pose=dict(column="__alignment.osc_goal_world"),
    )
    episode = make_episode()
    episode.fields.update(
        position=[[1, 2, 3]] * 3,
        quaternion=[[0, 0, 0, 1]] * 3,
        dx=[[2, 0, 0]] * 3,
        dr=[[0, 0, 1], [0, 0, 0], [0, 0, 0]],
        command=[1.0] * 3,
        frame_index=[0, 1, 2],
        episode_index=[0] * 3,
    )
    return contract, params, episode


def test_osc_world_delta_and_consecutive_zero_rotation_hold_previous_goal():
    contract, params, episode = osc_case()
    make_operator(contract, resources={"osc_action_params": params}).process_episode(episode)
    output = np.asarray(episode.fields["action"])
    np.testing.assert_allclose(output[:, 0], [1.05] * 3, atol=1e-7)
    np.testing.assert_allclose(output[:, 3:7], [[np.cos(0.25), 0, 0, np.sin(0.25)]] * 3, atol=1e-7)


@pytest.mark.parametrize("bad_column", ["frame_index", "episode_index"])
def test_osc_rejects_disordered_frames_or_mixed_episode_identity(bad_column):
    contract, params, episode = osc_case()
    episode.fields[bad_column] = [0, 2, 1]
    with pytest.raises(EpisodeDataError, match="complete|ordered|identity"):
        make_operator(contract, resources={"osc_action_params": params}).process_episode(episode)
    assert not episode.dataset_outputs


def test_osc_resource_path_is_frozen_before_component_binding(tmp_path):
    contract, params, episode = osc_case()
    path = tmp_path / "osc.json"
    path.write_text(json.dumps(params))
    operator = make_operator(contract, resource_paths={"osc_action_params": str(path)})
    path.unlink()
    operator.process_episode(episode)
    assert episode.fields["action"][0][0] == pytest.approx(1.05)


@pytest.mark.parametrize("tail", ["null", "repeat_last_state"])
def test_next_frame_labels_keep_episode_length_and_mark_the_tail_invalid(tail):
    contract = alignment_contract()
    arm = contract["arms"][0]
    arm["action"].update(
        pose=deepcopy(arm["state"]["pose"]), row_offset=1, semantics="next_observation_label"
    )
    episode = make_episode()
    episode.fields.update(frame_index=[0, 1, 2], episode_index=[0, 0, 0])
    episode.fields["state_pose"] = [[x, 0, 0, 0, 0, 0] for x in (0.0, 2.0, 4.0)]
    make_operator(contract, terminal_action=tail).process_episode(episode)
    state = episode.fields["observation.state"]
    action = episode.fields["action"]
    assert episode.ref.frame_count == len(action) == len(state) == 3
    assert [row[0] for row in action[:2]] == [2.0, 4.0]
    assert action[-1] == ([None] * 8 if tail == "null" else state[-1])
    assert episode.fields["action_valid"] == [[True], [True], [False]]
    assert episode.fields["action_hand_valid"] == [[True], [True], [tail == "repeat_last_state"]]


def test_same_row_next_observation_labels_include_the_recorded_last_frame():
    contract = alignment_contract()
    action = contract["arms"][0]["action"]
    action["semantics"] = action["hand"][0]["role"] = "next_observation_label"
    contract["output"]["hand_validity_columns"] = {
        "state": "state_hand_valid",
        "action": "action_hand_valid",
    }
    episode = make_episode()
    episode.fields["action_pose"] = [[x, 0, 0, 0, 0, 0] for x in (4, 5, 6)]
    make_operator(contract).process_episode(episode)
    np.testing.assert_allclose(
        np.asarray(episode.fields["action"])[:, [0, 7]], [[4, 0.2], [5, 0.4], [6, 0.8]]
    )
    assert episode.fields["action_hand_valid"] == [[True]] * 3


@pytest.mark.parametrize(
    ("layout", "command"),
    [
        ("vector", [[0.2], None, [float("inf")]]),
        ("scalar_or_width1", [0.2, None, float("nan")]),
        ("vector", None),
    ],
)
def test_missing_hand_can_be_invalid_without_invalidating_either_pose(layout, command):
    contract = alignment_contract()
    hand = contract["arms"][0]["action"]["hand"][0]["map"]
    hand["input"]["layout"] = layout
    hand["allowed_input_values"] = [0.2]
    episode = make_episode()
    if command is None:
        del episode.fields["command"]
    else:
        episode.fields["command"] = command
    with pytest.raises(EpisodeDataError, match="alignment"):
        make_operator(contract).process_episode(episode)
    resources = {"missing_hand_policy": "null_with_false_validity"}
    make_operator(contract, resources=resources).process_episode(episode)
    actions = episode.fields["action"]
    assert all(all(value is not None for value in row[:7]) for row in actions)
    assert [row[7] for row in actions[1:]] == [None, None]
    assert actions[0][7] == (None if command is None else pytest.approx(0.2))
    assert episode.fields["action_hand_valid"] == [[command is not None], [False], [False]]
    assert episode.fields["state_hand_valid"] == [[True]] * 3


def test_missing_hand_policy_still_rejects_invalid_values_and_shapes():
    contract = alignment_contract()
    hand = contract["arms"][0]["action"]["hand"][0]["map"]
    hand["allowed_input_values"] = [0.2]
    operator = make_operator(
        contract, resources={"missing_hand_policy": "null_with_false_validity"}
    )
    episode = make_episode()
    with pytest.raises(EpisodeDataError, match="allowed_input_values"):
        operator.process_episode(episode)
    episode.fields["command"] = [[0.2], [], None]
    with pytest.raises(EpisodeDataError):
        operator.process_episode(episode)
    episode.fields["command"] = [None] * 3
    episode.fields["action_pose"][0][0] = float("inf")
    with pytest.raises(EpisodeDataError, match="action_pose: nonfinite"):
        operator.process_episode(episode)


def test_offset_refuses_sparse_source_indices_without_publishing_outputs():
    contract = alignment_contract()
    contract["arms"][0]["action"].update(row_offset=1, semantics="next_observation_label")
    episode = make_episode()
    episode.fields.update(frame_index=[0, 2, 3], episode_index=[0, 0, 0])
    with pytest.raises(EpisodeDataError, match="ordered"):
        make_operator(contract, terminal_action="null").process_episode(episode)
    assert not episode.dataset_outputs


def test_terminal_filled_pose_uses_the_action_quaternion_sign():
    contract = alignment_contract()
    arm = contract["arms"][0]
    arm["action"].update(
        pose=deepcopy(arm["state"]["pose"]), row_offset=1, semantics="next_observation_label"
    )
    episode = make_episode()
    episode.fields.update(frame_index=[0, 1, 2], episode_index=[0, 0, 0])
    episode.fields["state_pose"] = [[0, 0, 0, 0, 0, yaw] for yaw in (3.0, 3.3, 3.6)]
    make_operator(contract, terminal_action="repeat_last_state").process_episode(episode)
    action = episode.fields["action"]
    np.testing.assert_allclose(action[-1][3:7], action[-2][3:7])
    assert episode.fields["action_valid"][-1] == [False]


def test_v11_missing_channels_and_placeholder_rows_have_separate_masks():
    contract = alignment_contract()
    contract["schema_version"] = "1.1.0"
    contract["output"].update(
        action_pose_validity_column="action_pose_valid",
        hand_validity_columns={"state": "state_hand_valid", "action": "action_hand_valid"},
    )
    left = contract["arms"][0]
    left["side"] = "left"
    left["action"]["row_validity"] = {
        "mode": "source_vector_nonzero",
        "input": {"column": "mask_input", "slice": [0, 1], "layout": "vector"},
    }
    right = deepcopy(left)
    right.update(id="right", side="right")
    right["action"].pop("row_validity")
    right["action"].update(pose={"mode": "unavailable"}, semantics="unavailable")
    right["action"]["hand"][0].update(role="unavailable", map={"mode": "unavailable"})
    contract["arms"].append(right)
    episode = make_episode()
    episode.fields["mask_input"] = [[1], [0], [1]]
    make_operator(contract).process_episode(episode)
    assert episode.fields["action_pose_valid"] == [[True, False], [False, False], [True, False]]
    assert episode.fields["action_hand_valid"] == episode.fields["action_pose_valid"]
    assert episode.fields["action"][1] == [None] * 16
    assert all(row[8:] == [None] * 8 for row in episode.fields["action"])


def test_versioned_bundle_binds_source_and_reads_relative_urdf(tmp_path):
    contract, resources = fk_contract()
    contract["source"] = {"uri": "sample://signed/unit", "version": "a" * 64}
    directory = tmp_path / "contract"
    directory.mkdir()
    (directory / "toy.urdf").write_text(resources["urdf_documents"]["toy.urdf"])
    (directory / "alignment.json").write_text(json.dumps(contract))
    bundle = tmp_path / "execution.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": "curator.robot_alignment.v1",
                "alignment": "contract/alignment.json",
                "source_uri": "file:///dataset",
                "episode_keys": ["0"],
                "output_columns": {"state": "aligned.state", "action": "aligned.action"},
            }
        )
    )
    operator = make_operator(alignment_path=str(bundle))
    (directory / "toy.urdf").unlink()
    episode = make_episode()
    episode.fields["joints"] = [[0]] * 3
    operator.process_episode(episode)
    assert episode.fields["aligned.state"][0][0] == 1.5
    assert "state_pose" in episode.fields
    with pytest.raises(ConfigurationError, match="source_uri|binding"):
        make_operator(alignment_path=str(directory / "alignment.json"))


def test_v12_camera_intrinsics_read_the_declared_source_column():
    contract = alignment_contract()
    contract["schema_version"] = "1.2.0"
    contract["views"][0]["camera"]["K_source_image"] = {
        "mode": "source_column",
        "input": {"column": "intrinsics", "slice": [0, 4], "layout": "vector"},
        "encoding": "fx_fy_cx_cy",
        "sampling": "per_episode_first_row",
    }
    episode = make_episode()
    episode.fields["intrinsics"] = [[100, 110, 10, 20], [120, 130, 11, 21], [1, 2, 3, 4]]
    make_operator(contract).process_episode(episode)
    geometry = episode.metadata["operator_results"]["robot_alignment"]["cameras"]
    assert geometry["main"]["K_source_image"] == [[100, 0, 10], [0, 110, 20], [0, 0, 1]]


def test_v13_pose_pair_uses_the_source_row_for_actions_and_keeps_camera_rows():
    contract = alignment_contract()
    frames = contract["base"]["source_frames"]
    arm = contract["arms"][0]

    def pose(column):
        result = deepcopy(arm["state"]["pose"]["input"])
        for selector in result.values():
            selector["input"]["column"] = column
        return result

    frames["row_anchor"] = {"mode": "row_pose", "T_base_source": pose("row_anchor_pose")}
    frames["source"] = {
        "mode": "pose_pair",
        "anchor_frame": "row_anchor",
        "anchor_pose": pose("anchor_pose"),
        "source_pose": pose("source_pose"),
    }
    arm["state"]["pose"]["source_frame"] = "source"
    arm["action"].update(
        pose=deepcopy(arm["state"]["pose"]), semantics="next_observation_label", row_offset=1
    )
    contract["views"] = contract["views"][:1]
    camera = contract["views"][0]["camera"]
    camera["extrinsics"].update(source_frame="source", sampling="per_row")
    camera["K_source_image"] = {
        "mode": "source_column",
        "input": {"column": "intrinsics", "slice": [0, 4], "layout": "vector"},
        "encoding": "fx_fy_cx_cy",
        "sampling": "per_episode_first_row",
    }
    with pytest.raises(ConfigurationError, match="pose_pair"):
        make_operator(contract, terminal_action="null")
    contract["schema_version"] = "1.3.0"
    for invalid in ("unknown", "source"):
        frames["source"]["anchor_frame"] = invalid
        with pytest.raises(ConfigurationError, match="anchor_frame|cycle"):
            make_operator(contract, terminal_action="null")
    frames["source"]["anchor_frame"] = "row_anchor"
    episode = make_episode()
    episode.fields.update(
        frame_index=[0, 1, 2],
        episode_index=[0, 0, 0],
        row_anchor_pose=[[10, 0, 0, 0, 0, 0]] * 3,
        anchor_pose=[[0, y, 0, 0, 0, np.pi / 2] for y in (1, 3, 5)],
        source_pose=[[1, 0, 0, 0, 0, 0]] * 3,
        state_pose=[[2, 0, 0, 0, 0, 0]] * 3,
        camera_main=[[3, 0, 0, 0, 0, 0]] * 3,
        intrinsics=[[100, 110, 10, 20], [120, 130, 11, 21], [1, 2, 3, 4]],
    )
    make_operator(contract, terminal_action="null").process_episode(episode)
    np.testing.assert_allclose(
        np.asarray(episode.fields["observation.state"])[:, :3],
        [[10, y, 0.159] for y in (2, 4, 6)],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(episode.fields["action"][:2])[:, :3], [[10, 4, 0.159], [10, 6, 0.159]], atol=1e-7
    )
    assert episode.fields["action"][-1] == [None] * 8
    assert episode.fields["action_valid"][-1] == [False]
    import pyarrow as pa
    import pyarrow.parquet as pq

    artifacts = episode.metadata["operator_artifacts"]["robot_alignment"]["files"]
    files = {file["name"]: file for file in artifacts}
    aligned = pq.read_table(pa.BufferReader(read_operator_file(files["alignment.parquet"], None)))
    assert aligned.schema.field("action_valid").type == pa.list_(pa.bool_(), 1)
    assert aligned["action_valid"].to_pylist() == [[True], [True], [False]]
    assert aligned["action"].to_pylist()[-1] == [None] * 8
    geometry = json.loads(read_operator_file(files["camera_geometry.json"], None))["views"]["main"]
    np.testing.assert_allclose(
        np.asarray(geometry["T_base_camera_by_frame"])[:, :3, 3], [[10, y, 0] for y in (3, 5, 7)]
    )
    assert geometry["K_source_image"] == [[100, 0, 10], [0, 110, 20], [0, 0, 1]]


def test_float64_and_per_row_nonnegative_w_with_row_dependent_base():
    contract = alignment_contract()
    contract["output"].update(dtype="float64", quaternion_sign="nonnegative_w")
    contract["base"]["source_frames"]["base"] = {
        "mode": "row_pose",
        "T_base_source": {
            "position": {
                "input": {"column": "base_xyz", "slice": [0, 3], "layout": "vector"},
                "unit": "m",
            },
            "rotation": {
                "input": {"column": "base_q", "slice": [0, 4], "layout": "vector"},
                "unit": "unitless",
                "encoding": "quaternion_wxyz",
            },
        },
    }
    contract["views"] = []
    episode = make_episode()
    episode.fields.update(base_xyz=[[0, 0, 0], [10, 0, 0], [20, 0, 0]], base_q=[[1, 0, 0, 0]] * 3)
    operator = make_operator(contract)
    operator.process_episode(episode)
    assert episode.fields["observation.state"][0][0] == pytest.approx(1.159, abs=1e-13)
    assert episode.fields["observation.state"][2][0] == pytest.approx(21.159, abs=1e-13)
    assert all(row[3] >= 0 for row in episode.fields["action"])


def test_molmo_native_adapter_uses_same_row_delta_and_preserves_native_delta():
    contract = alignment_contract()
    contract["views"] = []
    arm = contract["arms"][0]
    for role, field in (("state", "state_pose"), ("action", "goal_pose")):
        pose = arm[role]["pose"]["input"]
        pose["position"]["input"]["column"] = "_native_alignment." + field
        pose["rotation"].update(encoding="quaternion_wxyz", unit="unitless")
        pose["rotation"]["input"].update(column="_native_alignment." + field, slice=[3, 7])
    arm["state"]["hand"][0]["map"]["input"]["column"] = "_native_alignment.state_gripper"
    arm["action"]["hand"][0]["map"]["input"]["column"] = "_native_alignment.command_gripper"
    episode = make_episode()
    source_state = [[1, 2, 3, 0, 0, 0, 0.3]] * 3
    episode.fields.update(
        {
            "observation.state": source_state,
            "action.del_ee_action": [
                [2, 0, 0, 0, 0, 0, 1],
                [3, 0, 0, 0, 0, 0, 0],
                [4, 0, 0, 0, 0, 0, 1],
            ],
        }
    )
    make_operator(
        contract,
        resources={
            "source_adapter": {
                "schema": "native_action_preparation.v1",
                "profile": "molmo_component_delta",
            }
        },
    ).process_episode(episode)
    assert [row[0] for row in episode.fields["action"]] == [3, 4, 5]
    assert [row[-1] for row in episode.fields["action"]] == [1, 0, 1]
    assert episode.fields["observation.state"][0][:3] == pytest.approx([1, 2, 3.159])
    assert episode.fields["action.del_ee_action"][0] == [2, 0, 0, 0, 0, 0, 1]
    assert source_state[0] == [1, 2, 3, 0, 0, 0, 0.3]
    assert "_native_alignment.state_pose" not in episode.fields


def test_native_g1_uses_current_feedback_base_for_state_and_command():
    contract, _, episode = quality_case()
    contract["views"] = []
    contract["base"]["origin"] = {
        "mode": "midpoint",
        "links": ["arm_l_link1", "arm_r_link1"],
        "orientation_link": "arm_base_link",
    }

    def position_and_quaternion(column):
        return {
            "position": {
                "input": {"column": column, "slice": [0, 3], "layout": "vector"},
                "unit": "m",
            },
            "rotation": {
                "input": {"column": column, "slice": [3, 7], "layout": "vector"},
                "encoding": "quaternion_wxyz",
                "unit": "unitless",
            },
        }

    contract["base"]["source_frames"]["base"] = {
        "mode": "row_pose",
        "T_base_source": position_and_quaternion("_g1_alignment.current_base_to_model"),
    }
    for arm in contract["arms"]:
        arm["tcp"]["T_parent_tcp"] = np.eye(4).tolist()
        for role in ("state", "action"):
            arm[role]["pose"]["input"] = position_and_quaternion(
                f"_g1_alignment.{role}_{arm['side']}_parent"
            )
    doc = (
        '<robot name="toy"><link name="base_link"/><link name="arm_base_link"/>'
        '<link name="arm_l_link1"/><link name="arm_r_link1"/>'
        '<link name="gripper_l_base_link"/><link name="gripper_r_base_link"/>'
        '<joint name="idx01_body_joint1" type="prismatic"><parent link="base_link"/>'
        '<child link="arm_base_link"/><axis xyz="0 0 1"/></joint>'
        '<joint name="left_mount" type="fixed"><parent link="arm_base_link"/>'
        '<child link="arm_l_link1"/><origin xyz="0 1 0"/></joint>'
        '<joint name="right_mount" type="fixed"><parent link="arm_base_link"/>'
        '<child link="arm_r_link1"/><origin xyz="0 -1 0"/></joint>'
        '<joint name="left_tool" type="fixed"><parent link="arm_l_link1"/>'
        '<child link="gripper_l_base_link"/><origin xyz="1 0 0"/></joint>'
        '<joint name="right_tool" type="fixed"><parent link="arm_r_link1"/>'
        '<child link="gripper_r_base_link"/><origin xyz="2 0 0"/></joint></robot>'
    )
    feedback, target = [0.0] * 34, [0.0] * 34
    feedback[29], target[29] = 0.1, 0.3
    episode.fields.update({"observation.state": [feedback] * 3, "action": [target] * 3})
    resources = {
        "source_adapter": {
            "schema": "native_action_preparation.v1",
            "profile": "agibot_g1_8cam_fk",
            "model": {"uri": "g1.urdf", "sha256": hashlib.sha256(doc.encode()).hexdigest()},
        },
        "urdf_documents": {"g1.urdf": doc},
    }
    make_operator(contract, resources=resources, episode_keys=["0"]).process_episode(episode)
    a, b = episode.fields["observation.state"][0], episode.fields["action"][0]
    assert a[:3] == pytest.approx([1, 1, 0])
    assert b[:3] == pytest.approx([1, 1, 0.2])
    assert b[8:11] == pytest.approx([2, -1, 0.2])
    assert target[29] == 0.3 and len(target) == 34
