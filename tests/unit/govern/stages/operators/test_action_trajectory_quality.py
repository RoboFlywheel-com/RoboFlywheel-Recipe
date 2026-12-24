from __future__ import annotations

from base64 import b64decode
from typing import Any

import pytest

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import ActionTrajectoryQualityOperator

np = pytest.importorskip("numpy")


def _episode(action: Any) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21", dataset_uri="file:///fixture", episode_key="0", source_order=0
    )
    array = np.asarray(action, dtype=float)
    return Episode(
        EpisodeRef.from_source(source, frame_count=len(array)),
        fields={"action": array},
        metadata={},
    )


def _run(action: Any, **params: Any) -> dict[str, Any]:
    operator = ActionTrajectoryQualityOperator(**params)
    episode = _episode(action)
    operator.process_episode(episode)
    return episode.metadata["operator_results"][operator.name]


def _normal(frames: int = 200, dims: int = 2) -> Any:
    t = np.linspace(0.0, 4.0 * np.pi, frames)
    return np.column_stack([np.sin(t + 0.3 * d) for d in range(dims)])


def _spiked(base: Any, dim: int = 0, frame: int = 100, amount: float = 5.0) -> Any:
    array = np.asarray(base, dtype=float).copy()
    array[frame, dim] += amount
    return array


def test_detection_passes_normal_fast_motion() -> None:
    report = _run(_normal())
    assert report["success"] is True
    assert report["sudden_change_score"] == pytest.approx(1.0)
    assert report["sudden_change_frames"] == []


def test_detection_ignores_short_smooth_motion_with_long_near_static_context() -> None:
    frames = np.arange(5000)
    t = np.clip((frames - 2500) / 39, 0, 1)
    motion = 10 * (10 * t**3 - 15 * t**4 + 6 * t**5 - 0.5)
    action = (motion + 0.01 * np.sin(frames / 100))[:, None]

    report = _run(action)

    assert report["sudden_change_score"] == 1.0
    assert report["sudden_change_frames"] == []


def test_detection_passes_brief_smooth_motion_in_static_episode() -> None:
    # 40 frames of smooth motion amid 5000 near-static frames is normal motion, not a
    # sudden change. A static-majority global quantile and static local neighbors must
    # not dilute the threshold so far that the smooth bump is flagged.
    frames = np.arange(5000)
    bump = np.zeros(5000)
    bump[2000:2040] = np.sin(np.linspace(0.0, np.pi, 40))
    action = (0.00002 * frames + bump)[:, None]

    report = _run(action)

    assert report["sudden_change_score"] == pytest.approx(1.0)
    assert report["sudden_change_frames"] == []


def test_detection_catches_isolated_spike() -> None:
    report = _run(_spiked(_normal()))
    assert report["sudden_change_score"] < 1.0
    assert report["sudden_change_frames"]
    assert 100 in report["sudden_change_frames"]


def test_t7_startup_marker_isolates_prefix_and_detects_first_valid_spike() -> None:
    action = np.zeros((200, 1))
    action[4, 0] = 100.0
    action[8, 0] = 5.0
    action[150, 0] = 5.0
    episode = _episode(action)
    episode.fields["source_action_valid"] = np.arange(len(action)) >= 8
    operator = ActionTrajectoryQualityOperator(sudden_change_validity_key="source_action_valid")

    operator.process_episode(episode)

    report = episode.metadata["operator_results"][operator.name]
    assert report["sudden_change_frames"] == [8, 150]
    assert report["frame_count"] == len(action)
    attributes = {a.name: a.value for a in episode.attributes}
    assert attributes["action_sudden_change_evaluation_start_frame"] == 8
    bitmap = b64decode(episode.metadata["_frame_detections"][operator.name]["sudden_change_frames"])
    assert [f for f in range(len(action)) if bitmap[f // 8] & (1 << (f % 8))] == [8, 150]
    assert report["collision_frames"] == _run(action)["collision_frames"]


def test_t7_startup_reset_does_not_create_hits_inside_valid_suffix() -> None:
    action = np.zeros((200, 1))
    action[:8] = 100.0
    episode = _episode(action)
    episode.fields["source_action_valid"] = np.arange(len(action)) >= 8
    operator = ActionTrajectoryQualityOperator(sudden_change_validity_key="source_action_valid")

    operator.process_episode(episode)

    report = episode.metadata["operator_results"][operator.name]
    assert report["sudden_change_score"] == 1.0
    assert report["sudden_change_frames"] == []


@pytest.mark.parametrize("start", [36, 40])
def test_t7_startup_marker_returns_unscored_when_suffix_is_too_short(start: int) -> None:
    episode = _episode(np.zeros((40, 1)))
    episode.fields["source_action_valid"] = np.arange(40) >= start
    operator = ActionTrajectoryQualityOperator(sudden_change_validity_key="source_action_valid")

    operator.process_episode(episode)

    report = episode.metadata["operator_results"][operator.name]
    assert report["success"]
    assert report["sudden_change_score"] is None
    assert report["sudden_change_frames"] == []
    assert all(a.name != "action_sudden_change_evaluation_start_frame" for a in episode.attributes)


def test_t7_startup_marker_missing_uses_original_trajectory() -> None:
    action = _spiked(np.zeros((200, 1)), frame=8)

    result = _run(action, sudden_change_validity_key="source_action_valid")
    baseline = _run(action)

    assert result["sudden_change_score"] == baseline["sudden_change_score"]
    assert result["sudden_change_frames"] == baseline["sudden_change_frames"] == [8]


@pytest.mark.parametrize(
    "invalid", [[True] * 39, [1] * 40, [False] + [True] * 38 + [False], [True, [False]]]
)
def test_t7_accepts_only_aligned_contiguous_boolean_startup_markers(invalid: list[Any]) -> None:
    episode = _episode(np.zeros((40, 1)))
    episode.fields["source_action_valid"] = invalid
    operator = ActionTrajectoryQualityOperator(sudden_change_validity_key="source_action_valid")

    with pytest.raises(EpisodeDataError, match="source_action_valid"):
        operator.process_episode(episode)
    operator.process(EpisodeTask((episode,)))
    assert episode.terminal_outcome.value == "failed"


def _short_trajectory_with_calibration(action: Any, *, fps: int = 30) -> dict[str, Any]:
    episode = _episode(action)
    episode.metadata.update(
        fps=fps,
        dataset_operator_results={
            "action_trajectory_statistics": {
                "success": True,
                "short_sequence_jerk_floor": {"fps": 30, "columns": {"action": {"0": 0.01}}},
            }
        },
    )
    operator = ActionTrajectoryQualityOperator()
    operator.process_episode(episode)
    return episode.metadata["operator_results"][operator.name]


def test_short_motion_uses_pooled_jerk_floor_at_matching_sample_rate() -> None:
    action = [[0.05511], [0.06736], [0.06629], [0.08933], [0.08933]]

    calibrated = _short_trajectory_with_calibration(action)
    unmatched = _short_trajectory_with_calibration(action, fps=60)

    assert calibrated["sudden_change_score"] == 1.0
    assert calibrated["sudden_change_frames"] == []
    assert unmatched["sudden_change_score"] < 0.5


@pytest.mark.parametrize("frames", [5, 6])
def test_pooled_jerk_floor_keeps_a_true_short_spike(frames: int) -> None:
    action = _spiked(np.zeros((frames, 1)), frame=frames // 2, amount=0.05)

    report = _short_trajectory_with_calibration(action)

    assert report["sudden_change_score"] < 0.5
    assert frames // 2 in report["sudden_change_frames"]


def test_trend_alignment_skips_a_joint_with_only_one_aligned_active_frame() -> None:
    action_steps = np.zeros(48)
    action_steps[[9, 16, 19]] = -1.0
    state_steps = np.zeros(48)
    state_steps[[25, 36, 37]] = [1.0, -1.0, -1.0]
    moving_joint = _normal(48, 1)[:, 0]
    episode = _episode(np.column_stack([action_steps.cumsum(), moving_joint]))
    episode.fields["observation.state"] = np.column_stack([state_steps.cumsum(), moving_joint])

    operator = ActionTrajectoryQualityOperator()
    operator.process_episode(episode)

    report = episode.metadata["operator_results"][operator.name]
    assert report["trend_alignment_da"] == [-1.0, 1.0]
    assert report["trend_alignment_score"] == 1.0


@pytest.mark.parametrize("background", ["short_motion", "static"])
def test_detection_does_not_estimate_background_from_spike(background: str) -> None:
    base = _normal(frames=50, dims=1) if background == "short_motion" else np.zeros((200, 1))
    index = len(base) // 2

    report = _run(_spiked(base, frame=index, amount=100))

    assert report["sudden_change_score"] < 1.0
    assert index in report["sudden_change_frames"]


@pytest.mark.parametrize("frames", [20, 50, 200])
def test_detection_catches_an_abrupt_step_between_holds(frames: int) -> None:
    action = np.zeros((frames, 1))
    index = frames // 2
    action[index:] = 5.0

    report = _run(action)

    assert report["sudden_change_score"] < 1.0
    assert index in report["sudden_change_frames"]


def test_detection_does_not_use_repeated_isolated_spikes_as_quantization() -> None:
    action = np.zeros((200, 1))
    action[[60, 140], 0] = 5.0

    report = _run(action)

    assert {60, 140} <= set(report["sudden_change_frames"])


def test_detection_keeps_evidence_of_a_sparse_quantization_step() -> None:
    action = np.full((1500, 1), 0.4586583)
    action[250:255] += 0.0001534
    action[251:254] += 0.0003068
    action[255] += 0.0003068

    report = _run(action)

    assert report["sudden_change_score"] == 1.0
    assert report["sudden_change_frames"] == []


def test_detection_uses_two_separated_transitions_as_quantization_evidence() -> None:
    action = np.full((2400, 1), -0.0377743)
    action[1621:1995] += 0.0000959

    report = _run(action)

    assert report["sudden_change_score"] == 1.0
    assert report["sudden_change_frames"] == []


def _with_dataset_quantization_floor(action: Any, fps: int = 30, step: float = 0.0001) -> Episode:
    episode = _episode(action)
    episode.metadata.update(
        fps=fps,
        source_to_episode_fields={"action.raw": "action"},
        dataset_operator_results={
            "action_trajectory_statistics": {
                "success": True,
                "quantization_step_floor": {"fps": 30, "columns": {"action.raw": {"0": step}}},
            }
        },
    )
    ActionTrajectoryQualityOperator().process_episode(episode)
    return episode


def test_dataset_quantization_floor_suppresses_one_lsb_between_holds() -> None:
    action = np.zeros((200, 1))
    action[100:] = 0.0001
    matched = _with_dataset_quantization_floor(action)
    unmatched = _with_dataset_quantization_floor(action, fps=60)

    report = matched.metadata["operator_results"]["action_trajectory_quality"]
    assert report["sudden_change_score"] == 1.0
    assert report["sudden_change_frames"] == []
    assert "action_sudden_change_detected" not in matched.tags
    assert "action_sudden_change_detected" in unmatched.tags


@pytest.mark.parametrize("event", ["spike", "step"])
def test_dataset_quantization_floor_keeps_true_events_in_static_trace(event: str) -> None:
    action = np.zeros((200, 1))
    if event == "spike":
        action[100, 0] = 0.01
    else:
        action[100:, 0] = 0.01
    episode = _with_dataset_quantization_floor(action)

    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["sudden_change_score"] < 0.5
    assert 100 in report["sudden_change_frames"]
    assert "action_sudden_change_detected" in episode.tags


def test_dataset_quantization_floor_leaves_the_short_sequence_contract_intact() -> None:
    action = _spiked(np.zeros((5, 1)), frame=2, amount=0.00005)
    baseline = _run(action)
    episode = _with_dataset_quantization_floor(action)

    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert report["sudden_change_score"] == baseline["sudden_change_score"]
    assert report["sudden_change_frames"] == baseline["sudden_change_frames"] == [2]


def test_dataset_quantization_floor_preserves_a_usable_episode_scale() -> None:
    action = _spiked(_normal(dims=1))
    baseline = _run(action)
    episode = _with_dataset_quantization_floor(action, step=100.0)

    report = episode.metadata["operator_results"]["action_trajectory_quality"]
    assert 100 in baseline["sudden_change_frames"]
    assert report == baseline


def test_detection_worst_joint_preserves_single_joint_anomaly() -> None:
    # Anomaly confined to one of three joints; worst-joint aggregation must still catch it.
    action = _spiked(_normal(dims=3), dim=2)
    report = _run(action)
    assert report["sudden_change_score"] < 1.0
    assert report["sudden_change_frames"]


def test_detection_reports_both_joint_events_without_adding_their_scores() -> None:
    base = _normal(dims=2)
    left = _spiked(base, frame=60)
    right = _spiked(base, dim=1, frame=140, amount=10)
    both = _spiked(left, dim=1, frame=140, amount=10)

    left_report = _run(left)
    right_report = _run(right)
    report = _run(both)

    assert {60, 140} <= set(report["sudden_change_frames"])
    assert report["sudden_change_score"] == min(
        left_report["sudden_change_score"], right_report["sudden_change_score"]
    )


def test_detection_quantization_deadzone_suppresses_near_static() -> None:
    # Near-static quantized channel: tiny 0.001 steps must not collapse the threshold to ~1e-6.
    t = np.linspace(0.0, 1.0, 200)
    quantized = np.round(t, 3)
    action = np.column_stack([quantized, quantized])
    report = _run(action)
    assert report["sudden_change_score"] == pytest.approx(1.0)
    assert report["sudden_change_frames"] == []


def test_detection_score_is_severity_based_and_monotonic() -> None:
    mild = _run(_spiked(_normal(), amount=2.0))
    strong = _run(_spiked(_normal(), amount=8.0))
    assert strong["sudden_change_score"] <= mild["sudden_change_score"] < 1.0


def test_detection_publishes_scores_tag_and_bitmap_without_method() -> None:
    operator = ActionTrajectoryQualityOperator()
    episode = _episode(_spiked(np.zeros((200, 1))))
    operator.process_episode(episode)
    scores = {s.name: s.value for s in episode.scores}
    report = episode.metadata["operator_results"][operator.name]
    findings = episode.metadata["_frame_detections"][operator.name]
    bitmap = b64decode(findings["sudden_change_frames"])
    assert 0.0 <= scores["action_sudden_change_score"] < 0.5
    assert scores["action_quality_score"] == pytest.approx(
        sum(value for key, value in scores.items() if key != "action_quality_score")
        / (len(scores) - 1)
    )
    assert "action_sudden_change_detected" in episode.tags
    assert bitmap[100 // 8] & (1 << (100 % 8))
    assert "sudden_change_method" not in report
    assert all(a.name != "action_sudden_change_method" for a in episode.attributes)


def _trajectory_quality_recipe() -> GovernSpec:
    return GovernSpec.from_dict(
        {
            "name": "trajectory_quality",
            "reader": {"type": "lerobot", "paths": ["/fixture"]},
            "pipeline": [
                {
                    "action_trajectory_quality": {},
                    "outputs": {"scores": ["action_sudden_change_score"]},
                }
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )


def test_recipe_rejects_removed_method_attribute() -> None:
    document = _trajectory_quality_recipe().to_dict()
    document["pipeline"][0]["outputs"]["attributes"] = [
        {"key": "action_sudden_change_method", "type": "string"}
    ]
    with pytest.raises(ConfigurationError, match="action_sudden_change_method"):
        GovernSpec.from_dict(document).compile_plan(create_builtin_registry())


def test_startup_recipe_requires_int64_evaluation_start() -> None:
    document = _trajectory_quality_recipe().to_dict()
    stage = document["pipeline"][0]
    stage["action_trajectory_quality"]["sudden_change_validity_key"] = "source_action_valid"
    with pytest.raises(ConfigurationError, match="action_sudden_change_evaluation_start_frame"):
        GovernSpec.from_dict(document).compile_plan(create_builtin_registry())
    stage["outputs"]["attributes"] = [
        {"key": "action_sudden_change_evaluation_start_frame", "type": "string"}
    ]
    with pytest.raises(ConfigurationError, match="action_sudden_change_evaluation_start_frame"):
        GovernSpec.from_dict(document).compile_plan(create_builtin_registry())
    stage["outputs"]["attributes"][0]["type"] = "int64"
    GovernSpec.from_dict(document).compile_plan(create_builtin_registry())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sudden_change_method", "detection"),
        ("sudden_change_residual_sigma", 4.0),
        ("sudden_change_derivative_sigma", 4.0),
    ],
)
def test_recipe_rejects_removed_sudden_change_parameters(key: str, value: float | str) -> None:
    document = _trajectory_quality_recipe().to_dict()
    document["pipeline"][0]["action_trajectory_quality"][key] = value
    with pytest.raises(ConfigurationError, match=key):
        GovernSpec.from_dict(document).compile_plan(create_builtin_registry())


@pytest.mark.parametrize(
    "params",
    [
        {"sudden_change_motion_scale": 0},
        {"sudden_change_noise_scale": -1},
        {"sudden_change_quant_scale": 0},
        {"sudden_change_severity_threshold": 0},
        {"sudden_change_motion_scale": True},
    ],
)
def test_detection_configuration_is_validated(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ActionTrajectoryQualityOperator.validate_configuration(**params)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize(
    "parameter",
    [
        "sudden_change_motion_scale",
        "sudden_change_noise_scale",
        "sudden_change_quant_scale",
        "sudden_change_severity_threshold",
    ],
)
def test_detection_rejects_nonfinite_parameters(parameter: str, value: float) -> None:
    with pytest.raises(ValueError, match=parameter):
        ActionTrajectoryQualityOperator.validate_configuration(**{parameter: value})
