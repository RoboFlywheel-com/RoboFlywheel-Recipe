from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from recipe.govern.stages.aggregates.trajectory_clustering import (
    TrajectorySimilarityConfig,
    compute_trajectory_similarity,
)


def test_config_is_immutable_and_uses_aidata_defaults() -> None:
    config = TrajectorySimilarityConfig()

    assert (config.w_pos, config.w_rot, config.w_grip) == (1.0, 1.0, 0.5)
    with pytest.raises(FrozenInstanceError):
        config.w_pos = 2.0  # type: ignore[misc]


def test_position_cost_and_component_means() -> None:
    first = np.array([[0, 0, 0, 0, 0, 0, 1, 0]], dtype=float)
    second = np.array([[3, 4, 0, 0, 0, 0, 1, 0]], dtype=float)

    result = compute_trajectory_similarity(first, second, TrajectorySimilarityConfig())

    assert result.valid is True
    assert result.dtw_distance == pytest.approx(5.0)
    assert result.normalized_distance == pytest.approx(5.0)
    assert result.path_length == 1
    assert result.mean_position_cost == pytest.approx(5.0)
    assert result.mean_rotation_cost == pytest.approx(0.0)
    assert result.mean_gripper_cost == pytest.approx(0.0)


def test_quaternion_sign_represents_zero_rotation_distance() -> None:
    first = np.array([[0, 0, 0, 0, 0, 0, 1, 0]], dtype=float)
    second = np.array([[0, 0, 0, 0, 0, 0, -1, 0]], dtype=float)

    result = compute_trajectory_similarity(first, second, TrajectorySimilarityConfig())

    assert result.valid is True
    assert result.normalized_distance == pytest.approx(0.0)
    assert result.mean_rotation_cost == pytest.approx(0.0)


def test_gripper_cost_uses_vector_l2_norm() -> None:
    config = TrajectorySimilarityConfig(
        position_indices=(), rotation_indices=(), gripper_indices=(0, 1)
    )

    result = compute_trajectory_similarity(
        np.array([[0, 0]], dtype=float), np.array([[3, 4]], dtype=float), config
    )

    assert result.dtw_distance == pytest.approx(2.5)
    assert result.mean_gripper_cost == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("mode", "first", "second", "expected"),
    [
        ("euler", [[0, 0, 0]], [[np.pi / 2, 0, 0]], np.pi / 2),
        ("axis_angle", [[0, 0, 0]], [[np.pi / 2, 0, 0]], np.pi / 2),
    ],
)
def test_rotation_modes_use_scipy_geodesic_cost(
    mode: str, first: list[list[float]], second: list[list[float]], expected: float
) -> None:
    pytest.importorskip("scipy")
    config = TrajectorySimilarityConfig(
        position_indices=(),
        rotation_indices=(0, 1, 2),
        gripper_indices=(),
        rotation_mode=mode,  # type: ignore[arg-type]
    )

    result = compute_trajectory_similarity(np.array(first), np.array(second), config)

    assert result.dtw_distance == pytest.approx(expected)
    assert result.mean_rotation_cost == pytest.approx(expected)


def test_window_expands_for_unequal_lengths_and_normalizes_by_path_length() -> None:
    config = TrajectorySimilarityConfig(
        window=0, position_indices=(0,), rotation_indices=(), gripper_indices=()
    )

    result = compute_trajectory_similarity(
        np.array([[0], [1]], dtype=float),
        np.array([[0], [1], [2]], dtype=float),
        config,
    )

    assert result.valid is True
    assert result.dtw_distance == pytest.approx(1.0)
    assert result.path_length == 3
    assert result.normalized_distance == pytest.approx(1 / 3)


def test_normalize_false_keeps_raw_distance() -> None:
    config = TrajectorySimilarityConfig(
        normalize=False, position_indices=(0,), rotation_indices=(), gripper_indices=()
    )

    result = compute_trajectory_similarity(
        np.array([[0], [1]], dtype=float),
        np.array([[0], [1], [2]], dtype=float),
        config,
    )

    assert result.dtw_distance == pytest.approx(1.0)
    assert result.normalized_distance == pytest.approx(1.0)


def test_empty_trajectory_is_invalid() -> None:
    result = compute_trajectory_similarity(
        np.zeros((0, 8)), np.zeros((1, 8)), TrajectorySimilarityConfig()
    )

    assert result.valid is False
    assert result.message == "输入轨迹长度不能为 0"


@pytest.mark.parametrize(("value", "assertion"), [(np.nan, np.isnan), (np.inf, np.isinf)])
def test_nonfinite_input_preserves_aidata_numeric_behavior(value: float, assertion: object) -> None:
    first = np.array([[value, 0, 0, 0, 0, 0, 1, 0]], dtype=float)
    second = np.array([[0, 0, 0, 0, 0, 0, 1, 0]], dtype=float)

    result = compute_trajectory_similarity(first, second, TrajectorySimilarityConfig())

    assert result.valid is True
    assert assertion(result.dtw_distance)  # type: ignore[operator]
    assert assertion(result.normalized_distance)  # type: ignore[operator]
