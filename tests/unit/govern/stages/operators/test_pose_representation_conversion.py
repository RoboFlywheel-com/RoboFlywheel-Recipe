from __future__ import annotations

import math
from copy import deepcopy

import pytest

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.govern.stages.operators import PoseRepresentationConversionOperator

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def _episode(values: list[list[float]]) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key="0",
        source_order=0,
    )
    return Episode(EpisodeRef.from_source(source), fields={"action": values})


def _semantic_episode(values: list[list[float]]) -> Episode:
    episode = _episode(values)
    episode.metadata = {
        "dataset_operator_results": {
            "dataset_semantic_parsing": {
                "ee_pose": [
                    {
                        "side": "right",
                        "rotation_type": "quaternion",
                        "rotation_order": "xyzw",
                        "rotation_confidence": "high",
                        "action": [
                            {
                                "pair_id": "right_ee",
                                "data": [
                                    {
                                        "col_name": "raw_action",
                                        "col_idx": 0,
                                        "shape": [7],
                                        "col_arr_idx": [0, 7],
                                    }
                                ],
                            }
                        ],
                        "observation": [],
                    }
                ]
            }
        },
        "source_to_episode_fields": {"raw_action": "action"},
    }
    return episode


def test_pose_conversion_writes_governance_result_without_mutating_field() -> None:
    values = [
        [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 2.0, 3.0, 0.0, 0.0, 2**-0.5, 2**-0.5],
    ]
    original = deepcopy(values)
    episode = _episode(values)
    operator = PoseRepresentationConversionOperator(
        conversions=[
            {
                "name": "action_rotation",
                "field": "action",
                "rotation_slice": [3, 7],
                "source_type": "quaternion",
                "source_order": "xyzw",
                "target_type": "euler",
                "target_order": "xyz",
            }
        ]
    )

    operator.process(EpisodeTask.from_episodes([episode]))

    assert episode.fields["action"] == original
    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["success"] is True
    (conversion,) = result["conversions"]
    assert conversion["frame_count"] == 2
    assert conversion["converted_rotations"][0] == pytest.approx([0.0, 0.0, 0.0])
    assert conversion["converted_rotations"][1] == pytest.approx([0.0, 0.0, math.pi / 2])


@pytest.mark.parametrize(
    "source_type,source_order,source_value,target_type,target_order,expected",
    [
        (
            "quaternion",
            "wxyz",
            [2**-0.5, 0.0, 0.0, 2**-0.5],
            "axis_angle",
            None,
            [0.0, 0.0, math.pi / 2],
        ),
        (
            "axis_angle",
            None,
            [0.0, 0.0, math.pi / 2],
            "quaternion",
            "xyzw",
            [0.0, 0.0, 2**-0.5, 2**-0.5],
        ),
        ("euler", "xyz", [0.0, 0.0, math.pi / 2], "axis_angle", None, [0.0, 0.0, math.pi / 2]),
        ("axis_angle", None, [0.0, 0.0, math.pi / 2], "euler", "xyz", [0.0, 0.0, math.pi / 2]),
    ],
)
def test_pose_conversion_supports_quaternion_euler_axis_angle_pairs(
    source_type: str,
    source_order: str | None,
    source_value: list[float],
    target_type: str,
    target_order: str | None,
    expected: list[float],
) -> None:
    episode = _episode([source_value])
    config: dict[str, object] = {
        "name": "rotation",
        "field": "action",
        "rotation_slice": [0, len(source_value)],
        "source_type": source_type,
        "target_type": target_type,
    }
    if source_order is not None:
        config["source_order"] = source_order
    if target_order is not None:
        config["target_order"] = target_order

    PoseRepresentationConversionOperator(conversions=[config]).process(
        EpisodeTask.from_episodes([episode])
    )

    converted = episode.metadata["operator_results"]["pose_representation_conversion"][
        "conversions"
    ][0]["converted_rotations"][0]
    assert converted == pytest.approx(expected)


def test_pose_conversion_supports_matrix_input_and_output() -> None:
    quaternion = [0.0, 0.0, 2**-0.5, 2**-0.5]
    from_quaternion = _episode([quaternion])
    PoseRepresentationConversionOperator(
        conversions=[
            {
                "name": "to_matrix",
                "field": "action",
                "rotation_slice": [0, 4],
                "source_type": "quaternion",
                "target_type": "matrix",
            }
        ]
    ).process(EpisodeTask.from_episodes([from_quaternion]))
    matrix = from_quaternion.metadata["operator_results"]["pose_representation_conversion"][
        "conversions"
    ][0]["converted_rotations"][0]
    np.testing.assert_allclose(matrix, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    from_matrix = _episode([matrix])
    PoseRepresentationConversionOperator(
        conversions=[
            {
                "name": "to_quaternion",
                "field": "action",
                "rotation_slice": [0, 9],
                "source_type": "matrix",
                "target_type": "quaternion",
            }
        ]
    ).process(EpisodeTask.from_episodes([from_matrix]))
    converted = from_matrix.metadata["operator_results"]["pose_representation_conversion"][
        "conversions"
    ][0]["converted_rotations"][0]
    np.testing.assert_allclose(converted, quaternion)
    assert from_matrix.fields["action"] == [matrix]


def test_pose_conversion_matrix_config_validates_width_and_order() -> None:
    config = {
        "name": "rotation",
        "field": "action",
        "rotation_slice": [0, 9],
        "source_type": "matrix",
        "target_type": "euler",
    }
    with pytest.raises(ValueError, match="rotation_slice width"):
        PoseRepresentationConversionOperator(conversions=[{**config, "rotation_slice": [0, 8]}])
    with pytest.raises(ValueError, match="source_order"):
        PoseRepresentationConversionOperator(conversions=[{**config, "source_order": "xyz"}])
    with pytest.raises(ValueError, match="target_order"):
        PoseRepresentationConversionOperator(target_type="matrix", target_order="xyz")


def test_semantic_pose_can_convert_quaternion_to_matrix() -> None:
    episode = _semantic_episode([[1, 2, 3, 0, 0, 0, 1]])
    PoseRepresentationConversionOperator(target_type="matrix").process(
        EpisodeTask.from_episodes([episode])
    )
    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["selection_source"] == "dataset_semantic_parsing"
    np.testing.assert_allclose(result["conversions"][0]["converted_rotations"][0], np.eye(3))


def test_pose_conversion_marks_ragged_or_zero_quaternion_episode_failed() -> None:
    episode = _episode([[0.0, 0.0, 0.0, 0.0]])
    operator = PoseRepresentationConversionOperator(
        conversions=[
            {
                "name": "rotation",
                "field": "action",
                "rotation_slice": [0, 4],
                "source_type": "quaternion",
                "source_order": "xyzw",
                "target_type": "axis_angle",
            }
        ]
    )

    operator.process(EpisodeTask.from_episodes([episode]))

    assert not episode.is_active
    assert episode.governance[-1].stage_name == "pose_representation_conversion"


def test_pose_conversion_rejects_slice_width_mismatch() -> None:
    with pytest.raises(ValueError, match="rotation_slice"):
        PoseRepresentationConversionOperator(
            conversions=[
                {
                    "name": "rotation",
                    "field": "action",
                    "rotation_slice": [0, 3],
                    "source_type": "quaternion",
                    "target_type": "euler",
                    "target_order": "xyz",
                }
            ]
        )


def test_pose_conversion_derives_rotation_slice_from_dataset_semantics() -> None:
    episode = _semantic_episode(
        [
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 2.0, 3.0, 0.0, 0.0, 2**-0.5, 2**-0.5],
        ]
    )
    operator = PoseRepresentationConversionOperator(
        target_type="euler",
        target_order="xyz",
    )

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["selection_source"] == "dataset_semantic_parsing"
    (conversion,) = result["conversions"]
    assert conversion["field"] == "action"
    assert conversion["rotation_slice"] == [3, 7]
    assert conversion["source_type"] == "quaternion"
    assert conversion["source_order"] == "xyzw"
    assert conversion["target_type"] == "euler"
    assert conversion["target_order"] == "xyz"
    assert conversion["rotation_sources"] == [
        {"field": "action", "index": index} for index in (3, 4, 5, 6)
    ]


def test_semantic_pose_rotation_uses_ordered_noncontiguous_components() -> None:
    episode = _semantic_episode([[9, 0, 8, 0, 0, 0, 0, 1]])
    episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0][
        "action"
    ] = [
        {
            "pair_id": "right_ee",
            "data": [
                {"col_name": "raw_action", "col_idx": 0, "shape": [8], "col_arr_idx": [0, 3]},
                {"col_name": "raw_action", "col_idx": 0, "shape": [8], "col_arr_idx": [4, 8]},
            ],
        }
    ]
    original = deepcopy(episode.fields["action"])

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["conversions"][0]["rotation_sources"] == [
        {"field": "action", "index": index} for index in (4, 5, 6, 7)
    ]
    assert result["conversions"][0]["converted_rotations"][0] == pytest.approx([0, 0, 0])
    assert episode.fields["action"] == original


def test_semantic_pose_rotation_reads_noncontiguous_nd_components() -> None:
    values = [[[9, 8, 7, 0], [0, 6, 2**-0.5, 2**-0.5]]]
    episode = _semantic_episode(values)
    group = episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0]
    group["action"] = [
        {
            "pair_id": "right_ee",
            "data": [
                {
                    "col_name": "raw_action",
                    "col_idx": 0,
                    "shape": [2, 4],
                    "col_arr_idx": [[0, 1], [0, 3]],
                },
                {
                    "col_name": "raw_action",
                    "col_idx": 0,
                    "shape": [2, 4],
                    "col_arr_idx": [[0, 1], [3, 4]],
                },
                {
                    "col_name": "raw_action",
                    "col_idx": 0,
                    "shape": [2, 4],
                    "col_arr_idx": [[1, 2], [0, 1]],
                },
                {
                    "col_name": "raw_action",
                    "col_idx": 0,
                    "shape": [2, 4],
                    "col_arr_idx": [[1, 2], [2, 4]],
                },
            ],
        }
    ]
    original = deepcopy(values)

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["conversions"][0]["rotation_sources"] == [
        {"field": "action", "index": index} for index in (3, 4, 6, 7)
    ]
    assert result["conversions"][0]["converted_rotations"][0] == pytest.approx([0, 0, math.pi / 2])
    assert episode.fields["action"] == original


def test_semantic_pose_rotation_can_span_fields() -> None:
    episode = _semantic_episode([[1, 2, 3]])
    episode.fields["rotation_head"] = [[0, 0]]
    episode.fields["rotation_tail"] = [[2**-0.5, 2**-0.5]]
    group = episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0]
    group["action"] = [
        {
            "pair_id": "right_ee",
            "data": [
                {"col_name": "raw_action", "col_idx": 0, "shape": [3], "col_arr_idx": [0, 3]},
                {
                    "col_name": "raw_rotation_head",
                    "col_idx": 1,
                    "shape": [2],
                    "col_arr_idx": [0, 2],
                },
                {
                    "col_name": "raw_rotation_tail",
                    "col_idx": 2,
                    "shape": [2],
                    "col_arr_idx": [0, 2],
                },
            ],
        }
    ]
    episode.metadata["source_to_episode_fields"].update(
        raw_rotation_head="rotation_head", raw_rotation_tail="rotation_tail"
    )

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["conversions"][0]["rotation_sources"] == [
        {"field": field, "index": index}
        for field in ("rotation_head", "rotation_tail")
        for index in range(2)
    ]
    assert result["conversions"][0]["converted_rotations"][0] == pytest.approx([0, 0, math.pi / 2])
    assert episode.fields["rotation_head"] == [[0, 0]]
    assert episode.fields["rotation_tail"] == [[2**-0.5, 2**-0.5]]


def test_semantic_pose_rotation_can_span_scalar_fields() -> None:
    episode = _semantic_episode([[1, 2, 3]])
    group = episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0]
    group["action"] = []
    group["observation"] = [
        {
            "pair_id": "right_ee",
            "data": [
                {"col_name": f"raw_q{i}", "col_idx": i, "shape": [1], "col_arr_idx": 0}
                for i in range(4)
            ],
        }
    ]
    for i, value in enumerate((0.0, 0.0, 2**-0.5, 2**-0.5)):
        episode.fields[f"q{i}"] = [value, value]
        episode.metadata["source_to_episode_fields"][f"raw_q{i}"] = f"q{i}"

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert episode.is_active
    for rotation in result["conversions"][0]["converted_rotations"]:
        assert rotation == pytest.approx([0, 0, math.pi / 2])


def test_semantic_rotation_6d_is_skipped_without_availability_tag() -> None:
    episode = _semantic_episode([[1, 2, 3, 1, 0, 0, 0, 1, 0]])
    group = episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0]
    group["rotation_type"] = "rotation_6d"
    group["action"][0]["data"][0]["shape"] = [9]
    group["action"][0]["data"][0]["col_arr_idx"] = [0, 9]

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert episode.is_active
    assert result["success"] is False
    assert result["skipped"] is True
    assert result["reason"] == "rotation_6d_unsupported"
    assert result["conversions"] == []
    assert "pose_conversion_available" not in episode.tags


def test_semantic_rotation_6d_group_is_reported_among_successful_groups() -> None:
    episode = _semantic_episode([[1, 2, 3, 0, 0, 0, 1]])
    group = episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"][0]
    six_d = deepcopy(group)
    six_d["side"] = "left"
    six_d["rotation_type"] = "rotation_6d"
    episode.metadata["dataset_operator_results"]["dataset_semantic_parsing"]["ee_pose"].append(
        six_d
    )

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert result["success"] is True
    assert len(result["conversions"]) == 1
    assert result["skipped_conversions"] == [
        {"name": "semantic_left_1", "reason": "rotation_6d_unsupported"}
    ]
    assert "pose_conversion_available" in episode.tags


def test_semantic_pose_absent_does_not_claim_conversion() -> None:
    episode = _episode([[1, 2, 3]])

    PoseRepresentationConversionOperator(target_type="euler").process(
        EpisodeTask.from_episodes([episode])
    )

    assert not episode.is_active
    assert "pose_conversion_available" not in episode.tags


def test_semantic_pose_absent_can_be_recorded_as_not_applicable() -> None:
    episode = _episode([[1, 2, 3]])

    PoseRepresentationConversionOperator(target_type="euler", skip_missing_semantics=True).process(
        EpisodeTask.from_episodes([episode])
    )

    result = episode.metadata["operator_results"]["pose_representation_conversion"]
    assert episode.is_active
    assert result["success"] is False
    assert result["skipped"] is True
    assert result["reason"] == "no_convertible_ee_pose"
    assert "pose_conversion_available" not in episode.tags
