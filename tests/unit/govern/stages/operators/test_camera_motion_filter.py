from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from recipe.common.core import ComponentKind, Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.errors import ConfigurationError, EpisodeDataError
from recipe.common.core.registry import ComponentRegistry, discover_components
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.operators import camera_motion_filter as motion

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def textured_frame() -> Any:
    return np.random.default_rng(42).integers(0, 256, (128, 192), dtype=np.uint8)


def write_video(path: Path, frames: list[Any]) -> None:
    height, width = frames[0].shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()


def episode_for(media: dict[str, Path]) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21", dataset_uri="file:///fixture", episode_key="0", source_order=0
    )
    return Episode(
        EpisodeRef.from_source(source, frame_count=5),
        media={key: path.as_uri() for key, path in media.items()},  # type: ignore[misc]
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"skip_frames": True},
        {"skip_frames": 0},
        {"decode_width": 0},
        {"min_inlier_ratio": 2},
        {"flow_quality_level": 0},
        {"ransac_reproj_thresh": 0},
        {"flow_min_distance": -1},
        {"flow_min_tracked": 1},
        {"flow_max_corners": 10},
        {"flow_block_size": True},
        {"streams": "head"},
        {"streams": []},
        {"streams": ["head", "head"]},
        {"streams": [1]},
    ],
)
def test_registry_validates_without_constructing(parameters: dict[str, Any]) -> None:
    registry = create_builtin_registry()
    with pytest.raises(ConfigurationError):
        registry.validate_parameters(
            "camera_motion_filter", kind=ComponentKind.OPERATOR, parameters=parameters
        )


def test_registry_and_imported_single_file_plugin(tmp_path: Path) -> None:
    path = tmp_path / "ego_motion_plugin.py"
    shutil.copyfile(motion.__file__, path)
    spec = importlib.util.spec_from_file_location("ego_motion_plugin", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        factories = discover_components((module,))
        assert factories == (module.CameraMotionFilterOperator,)
        registry = ComponentRegistry()
        registry.register_declared(factories[0], dependencies={"media_accessor_factory": None})
        instance = registry.create("camera_motion_filter", kind=ComponentKind.OPERATOR)
        assert instance.name == "camera_motion_filter"
    finally:
        del sys.modules[spec.name]
    discovered = create_builtin_registry().resolve(
        "camera_motion_filter", kind=ComponentKind.OPERATOR
    )
    assert discovered.component is motion.CameraMotionFilterOperator


def test_import_and_configuration_do_not_load_opencv() -> None:
    code = """
import sys
sys.modules['cv2'] = None
from recipe.govern.registry import create_builtin_registry
from recipe.common.core import ComponentKind
r = create_builtin_registry()
r.validate_parameters('camera_motion_filter', kind=ComponentKind.OPERATOR)
r.create('camera_motion_filter', kind=ComponentKind.OPERATOR)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.parametrize(
    "retired",
    [
        ("scores", "camera_motion_px_mean"),
        ("attributes", "camera_motion_report"),
        ("scores", "camera_stable_ratio"),
    ],
)
def test_retired_output_declarations_fail_before_processing(retired: tuple[str, str]) -> None:
    operator = motion.CameraMotionFilterOperator()
    operator._selected_governance_outputs = frozenset({retired})  # type: ignore[attr-defined]
    with pytest.raises(ConfigurationError, match="use a new Execution"):
        operator.setup()


def test_real_lk_translation_and_foreground_motion() -> None:
    frame = textured_frame()
    settings = motion.MotionSettings()
    stable = motion.compute_motion_signals(frame, frame.copy(), settings=settings)
    assert stable["reason"] == "estimated"
    assert stable["camera_motion_px"] == pytest.approx(0, abs=0.1)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 7], [0, 1, 0]]), (192, 128))
    result = motion.compute_motion_signals(frame, moved, settings=settings)
    assert result["camera_motion_px"] == pytest.approx(7, abs=0.8)
    assert result["reason"] == "estimated"
    foreground = frame.copy()
    foreground[45:70, 65:90] = 0
    result = motion.compute_motion_signals(frame, foreground, settings=settings)
    assert result["reason"] == "estimated"
    assert result["camera_motion_px"] < 1
    assert result["diff_score"] > 0


@pytest.mark.parametrize("next_intensity", [0, 255])
def test_low_texture_is_explicit_and_unmeasured(next_intensity: int) -> None:
    frame = np.zeros((128, 192), np.uint8)
    result = motion.compute_motion_signals(
        frame,
        np.full_like(frame, next_intensity),
        settings=motion.MotionSettings(),
    )
    assert "stable_camera" not in result
    assert result["reason"] == "insufficient_corners"
    assert result["camera_motion_px"] is None and result["inlier_ratio"] is None
    assert result["diff_score"] == pytest.approx(next_intensity / 255)


@pytest.mark.parametrize(
    "failure", ["no_flow", "lost_tracks", "no_model", "no_inliers", "incoherent"]
)
def test_unreliable_flow_preserves_unknown_or_low_inlier_evidence(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    frame = textured_frame()
    points = np.arange(48, dtype=np.float32).reshape(24, 1, 2)
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", lambda *a, **k: points)
    status = np.ones((24, 1), np.uint8)
    if failure == "lost_tracks":
        status[:] = 0
    monkeypatch.setattr(
        cv2,
        "calcOpticalFlowPyrLK",
        lambda *a, **k: (None if failure == "no_flow" else points.copy(), status, None),
    )
    mask = np.ones((24, 1), np.uint8)
    if failure in ("no_inliers", "incoherent"):
        mask[:] = 0
    if failure == "incoherent":
        mask[:2] = 1
    monkeypatch.setattr(
        cv2,
        "estimateAffinePartial2D",
        lambda *a, **k: (
            None if failure == "no_model" else np.float64([[1, 0, 0], [0, 1, 0]]),
            mask,
        ),
    )
    result = motion.compute_motion_signals(frame, frame, settings=motion.MotionSettings())
    assert result["inlier_ratio"] is None or result["inlier_ratio"] < 0.3
    if failure == "incoherent":
        assert result["reason"] == "incoherent_motion"


def test_real_video_measurement_weighting_and_provenance(tmp_path: Path) -> None:
    frame = textured_frame()
    still, flat = tmp_path / "still.avi", tmp_path / "flat.avi"
    write_video(still, [frame] * 7)
    write_video(flat, [np.zeros_like(frame)] * 3)
    episode = episode_for({"head": still, "other": flat})
    operator = motion.CameraMotionFilterOperator(
        skip_frames=2,
        decode_width=192,
        decode_height=128,
    )
    operator.process(EpisodeTask(episodes=(episode,)))
    result = episode.metadata["operator_results"][operator.name]
    assert result["camera_motion_sampled_pairs"] == 4
    assert result["camera_motion_unestimated_pairs"] == 1
    assert result["camera_motion_low_texture_ratio"] == 0.25
    assert "camera_motion_stable_pairs" not in result
    assert "camera_motion_low_texture_pairs" not in result
    assert "camera_stable_ratio" not in result
    assert result["camera_motion_reliable_ratio"] == 0.75
    scores = {score.name: score.value for score in episode.scores}
    assert scores["camera_motion_reliable_ratio"] == 0.75
    assert set(scores) == {
        "camera_motion_reliable_ratio",
        "camera_large_motion_ratio",
        "camera_motion_ratio_mean",
    }
    assert scores["camera_large_motion_ratio"] == 0
    assert {attribute.name for attribute in episode.attributes} == {"camera_motion_sampled_pairs"}
    assert not episode.tags
    assert episode.is_active and len(episode.governance) == 1
    assert episode.governance[0].outcome.value == "passed"
    assert 0.9 <= result["camera_inlier_ratio_mean"] <= 1.0
    assert result["camera_motion_ratio_mean"] == scores["camera_motion_ratio_mean"]
    assert result["camera_motion_ratio_mean"] == pytest.approx(0, abs=0.001)
    assert "camera_motion_report" not in result
    assert "camera_motion_px_mean" not in result
    assert still.exists() and flat.exists()
    operator = motion.CameraMotionFilterOperator(streams=["head"], skip_frames=2)
    episode = episode_for({"head": still})
    operator.process(EpisodeTask(episodes=(episode,)))
    assert episode.is_active
    assert next(s.value for s in episode.scores if s.name == "camera_motion_reliable_ratio") == 1
    operator._selected_governance_outputs = frozenset()  # type: ignore[attr-defined]
    episode = episode_for({"head": still})
    operator.process(EpisodeTask(episodes=(episode,)))
    assert not episode.scores and not episode.attributes and not episode.tags
    assert episode.metadata["operator_results"]


def test_no_pairs_complete_with_null_measurements(tmp_path: Path) -> None:
    path = tmp_path / "one.avi"
    write_video(path, [textured_frame()])
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator().process(EpisodeTask(episodes=(episode,)))
    assert episode.is_active
    assert "sampled_pairs=0" in episode.governance[0].message
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_motion_sampled_pairs"] == 0
    assert result["camera_large_motion_ratio"] is None
    assert result["camera_motion_reliable_ratio"] is None
    assert not episode.scores
    assert result["camera_motion_unestimated_pairs"] == 0
    assert result["camera_motion_low_texture_ratio"] == 0
    assert result["camera_inlier_ratio_mean"] is None
    assert result["camera_motion_ratio_mean"] is None


def test_low_texture_ratio_is_diagnostic_and_motion_stays_unknown(tmp_path: Path) -> None:
    path = tmp_path / "flat.avi"
    write_video(path, [np.zeros((128, 192), np.uint8)] * 5)
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator(skip_frames=1).process(EpisodeTask(episodes=(episode,)))
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_motion_low_texture_ratio"] == 1.0
    assert "camera_stable_ratio" not in result
    assert result["camera_large_motion_ratio"] is None
    assert result["camera_motion_reliable_ratio"] == 0
    assert result["camera_inlier_ratio_mean"] is None
    assert result["camera_motion_ratio_mean"] is None
    assert result["camera_motion_unestimated_pairs"] == 4
    assert {score.name for score in episode.scores} == {"camera_motion_reliable_ratio"}
    assert episode.is_active
    assert "camera_motion_stable_pairs" not in result
    assert "camera_motion_low_texture_pairs" not in result


@pytest.mark.parametrize(
    "unknown_reason", ["insufficient_corners", "lost_tracks", "invalid_global_model"]
)
def test_means_pool_all_estimates_including_rejected_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unknown_reason: str
) -> None:
    head, other = tmp_path / "head.avi", tmp_path / "other.avi"
    write_video(head, [textured_frame()] * 3)
    write_video(other, [textured_frame()] * 5)
    measurements = iter([(0.9, 0), (0.3, 90), (None, None), (0.8, 6), (0.2, 10), (0.4, 14)])

    def signals(*args: Any, **kwargs: Any) -> dict[str, Any]:
        r, d = next(measurements)
        if r is None:
            reason = unknown_reason
        elif r < 0.3:
            reason = "incoherent_motion"
        else:
            reason = "estimated"
        return {
            "reason": reason,
            "tracked_points": 0 if r is None else 100,
            "camera_motion_px": d,
            "inlier_ratio": r,
            "diff_score": 0.0,
        }

    monkeypatch.setattr(motion, "compute_motion_signals", signals)
    episode = episode_for({"head": head, "other": other})
    motion.CameraMotionFilterOperator(skip_frames=1).process(EpisodeTask(episodes=(episode,)))
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_motion_sampled_pairs"] == 6
    assert result["camera_motion_unestimated_pairs"] == 1
    assert result["camera_motion_low_texture_ratio"] == pytest.approx(
        1 / 6 if unknown_reason == "insufficient_corners" else 0
    )
    assert result["camera_inlier_ratio_mean"] == pytest.approx(0.52)
    assert result["camera_motion_ratio_mean"] == pytest.approx(24 / 448)
    assert result["camera_motion_reliable_ratio"] == pytest.approx(4 / 6)
    assert episode.is_active


def test_missing_or_corrupt_media_has_no_success_results(tmp_path: Path) -> None:
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"not video")
    for media in ({}, {"head": bad}):
        episode = episode_for(media)
        motion.CameraMotionFilterOperator().process(EpisodeTask(episodes=(episode,)))
        assert episode.governance[0].outcome.value == "failed"
        assert "operator_results" not in episode.metadata
    episode = episode_for({"head": bad})
    with pytest.raises(EpisodeDataError, match="missing"):
        motion.CameraMotionFilterOperator(streams=["missing"]).process_episode(episode)


@pytest.mark.parametrize("decode_size", [(192, 128), (384, 256), (128, 192)])
@pytest.mark.parametrize("expected_ratio", [0.25, 1.25])
def test_motion_ratio_uses_long_edge_and_does_not_clip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decode_size: tuple[int, int],
    expected_ratio: float,
) -> None:
    path = tmp_path / "motion.avi"
    write_video(path, [textured_frame()] * 3)

    def signals(previous: Any, current: Any, **kwargs: Any) -> dict[str, Any]:
        assert previous.shape == current.shape == (decode_size[1], decode_size[0])
        return {
            "reason": "estimated",
            "camera_motion_px": max(decode_size) * expected_ratio,
            "inlier_ratio": 0.9,
        }

    monkeypatch.setattr(motion, "compute_motion_signals", signals)
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator(
        skip_frames=1, decode_width=decode_size[0], decode_height=decode_size[1]
    ).process_episode(episode)
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_motion_ratio_mean"] == pytest.approx(expected_ratio)
    assert episode.is_active


def test_summary_is_strict_json_and_exact_repeat(tmp_path: Path) -> None:
    path = tmp_path / "repeat.avi"
    write_video(path, [textured_frame()] * 5)
    results = []
    for _ in range(2):
        episode = episode_for({"head": path})
        motion.CameraMotionFilterOperator(skip_frames=1).process_episode(episode)
        summary = episode.metadata["operator_results"]["camera_motion_filter"]
        assert set(summary) == {
            "camera_motion_low_texture_ratio",
            "camera_motion_sampled_pairs",
            "camera_motion_unestimated_pairs",
            "camera_inlier_ratio_mean",
            "camera_motion_ratio_mean",
            "camera_large_motion_ratio",
            "camera_motion_reliable_ratio",
            "motion_support",
        }
        assert summary["motion_support"]["reliable_pairs"] == 4
        results.append(
            json.dumps(episode.metadata["operator_results"], allow_nan=False, sort_keys=True)
        )
    assert results[0] == results[1]


def test_large_motion_ratio_excludes_unreliable_pairs_and_has_distinct_coverage(
    tmp_path, monkeypatch
):
    path = tmp_path / "ratio.avi"
    write_video(path, [textured_frame()] * 5)
    pairs = iter([(0.9, 0.0), (0.9, 0.02), (0.9, 0.05), (0.1, 0.1)])

    def signals(previous, current, **kwargs):
        ratio, displacement = next(pairs)
        return {
            "reason": "estimated",
            "inlier_ratio": ratio,
            "camera_motion_px": displacement * max(previous.shape),
        }

    monkeypatch.setattr(motion, "compute_motion_signals", signals)
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator(skip_frames=1, large_motion_threshold=0.02).process_episode(
        episode
    )
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_large_motion_ratio"] == pytest.approx(1 / 3)
    assert result["camera_motion_reliable_ratio"] == 0.75
    assert result["motion_support"] == {
        "large_motion_threshold": 0.02,
        "reliable_pairs": 3,
        "large_motion_pairs": 1,
    }
    scores = {s.name: s.value for s in episode.scores}
    assert scores["camera_large_motion_ratio"] == pytest.approx(1 / 3)


def test_large_motion_unknown_is_null_and_outputs_are_always_declared(tmp_path):
    path = tmp_path / "flat-ratio.avi"
    write_video(path, [np.zeros((128, 192), np.uint8)] * 5)
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator(skip_frames=1, large_motion_threshold=0.02).process_episode(
        episode
    )
    result = episode.metadata["operator_results"]["camera_motion_filter"]
    assert result["camera_large_motion_ratio"] is None
    assert result["camera_motion_reliable_ratio"] == 0
    assert "camera_large_motion_ratio" not in {s.name for s in episode.scores}
    declared = motion.CameraMotionFilterOperator.GOVERNANCE_OUTPUTS
    assert {s.key for s in declared.scores} >= {
        "camera_large_motion_ratio",
        "camera_motion_reliable_ratio",
    }


def test_large_motion_threshold_never_changes_mean_or_coverage(tmp_path, monkeypatch):
    path = tmp_path / "thresholds.avi"
    write_video(path, [textured_frame()] * 5)
    results = []
    for threshold in (0.02, 0.06, 0.2):
        displacements = iter([0.01, 0.03, 0.1, None])

        def signals(previous, current, _displacements=displacements, **kwargs):
            displacement = next(_displacements)
            return {
                "reason": "lost_tracks" if displacement is None else "estimated",
                "inlier_ratio": None if displacement is None else 0.9,
                "camera_motion_px": None
                if displacement is None
                else displacement * max(previous.shape),
            }

        monkeypatch.setattr(motion, "compute_motion_signals", signals)
        episode = episode_for({"head": path})
        motion.CameraMotionFilterOperator(
            skip_frames=1, large_motion_threshold=threshold
        ).process_episode(episode)
        results.append(episode.metadata["operator_results"]["camera_motion_filter"])
        assert episode.is_active
    assert [result["camera_large_motion_ratio"] for result in results] == pytest.approx(
        [2 / 3, 1 / 3, 0]
    )
    assert [result["camera_motion_ratio_mean"] for result in results] == pytest.approx(
        [0.14 / 3] * 3
    )
    assert [result["camera_motion_reliable_ratio"] for result in results] == [0.75] * 3


@pytest.mark.parametrize("threshold", [None, True, -0.1, float("nan"), float("inf")])
def test_invalid_large_motion_threshold_is_rejected(threshold):
    with pytest.raises(ConfigurationError):
        create_builtin_registry().validate_parameters(
            "camera_motion_filter",
            kind=ComponentKind.OPERATOR,
            parameters={"large_motion_threshold": threshold},
        )


def test_four_public_outputs_keep_internal_diagnostics(tmp_path: Path) -> None:
    path = tmp_path / "five-outputs.avi"
    write_video(path, [textured_frame()] * 5)
    episode = episode_for({"head": path})
    motion.CameraMotionFilterOperator(skip_frames=1, large_motion_threshold=0.02).process_episode(
        episode
    )
    scores = {item.name for item in episode.scores}
    attributes = {item.name for item in episode.attributes}
    assert scores == {
        "camera_motion_ratio_mean",
        "camera_large_motion_ratio",
        "camera_motion_reliable_ratio",
    }
    assert attributes == {"camera_motion_sampled_pairs"}
    assert len(scores) + len(attributes) == 4
    assert not episode.tags
    internal = episode.metadata["operator_results"]["camera_motion_filter"]
    assert internal["camera_motion_unestimated_pairs"] == 0
    assert internal["camera_motion_low_texture_ratio"] == 0
    assert internal["camera_inlier_ratio_mean"] > 0.9
    assert episode.is_active
    declared = motion.CameraMotionFilterOperator.GOVERNANCE_OUTPUTS
    assert len(declared.scores) + len(declared.attributes) == 4
    assert not declared.tags


@pytest.mark.parametrize(
    "kind,key",
    [
        ("scores", "camera_inlier_ratio_mean"),
        ("scores", "camera_motion_low_texture_ratio"),
        ("attributes", "camera_motion_unestimated_pairs"),
        ("tags", "camera_motion_evaluated"),
        ("scores", "camera_stable_ratio"),
    ],
)
def test_internal_diagnostics_cannot_be_reenabled_by_explicit_outputs(kind: str, key: str) -> None:
    from recipe.govern.spec import GovernSpec

    declaration = {"key": key}
    if kind == "attributes":
        declaration["type"] = "int64"
    spec = GovernSpec.from_dict(
        {
            "name": "retired_camera_output",
            "reader": {"type": "lerobot", "paths": ["unused"]},
            "pipeline": [{"camera_motion_filter": {}, "outputs": {kind: [declaration]}}],
            "writer": {"type": "governance_sidecar"},
        }
    )
    with pytest.raises(ConfigurationError, match="internal diagnostics"):
        spec.validate_registry(create_builtin_registry())


@pytest.mark.parametrize(
    "parameters",
    [
        {"filter_enabled": False},
        {"filter_enabled": True},
        {"min_stable_ratio": 0.8},
        {"camera_motion_thresh": 0.2},
        {"low_texture_policy": "pass"},
    ],
)
def test_retired_stability_parameters_are_rejected(parameters):
    with pytest.raises(ConfigurationError):
        create_builtin_registry().validate_parameters(
            "camera_motion_filter",
            kind=ComponentKind.OPERATOR,
            parameters=parameters,
        )


def test_removed_hand_prefilter_is_rejected_before_execution():
    with pytest.raises(ConfigurationError, match="hand_motion_prefilter"):
        create_builtin_registry().validate_parameters(
            "camera_motion_filter",
            kind=ComponentKind.OPERATOR,
            parameters={"hand_motion_prefilter": {}},
        )


@pytest.mark.parametrize("scenario", ["unstable", "no_pairs", "low_texture"])
def test_measurements_only_keep_episode_and_ignore_hand_metadata(tmp_path, monkeypatch, scenario):
    path = tmp_path / "measurements.avi"
    frame = np.zeros((128, 192), np.uint8) if scenario == "low_texture" else textured_frame()
    write_video(path, [frame] * 5)
    if scenario == "unstable":
        monkeypatch.setattr(
            motion,
            "compute_motion_signals",
            lambda previous, current, **kwargs: {
                "reason": "estimated",
                "inlier_ratio": 0.9,
                "camera_motion_px": max(previous.shape) * 0.1,
            },
        )
    observations = []
    for metadata in ({}, {"operator_results": {"unrelated_stage": "malformed irrelevant input"}}):
        episode = episode_for({"head": path})
        episode.metadata.update(metadata)
        motion.CameraMotionFilterOperator(
            large_motion_threshold=0.02,
            skip_frames=500 if scenario == "no_pairs" else 1,
        ).process_episode(episode)
        result = episode.metadata["operator_results"]["camera_motion_filter"]
        assert episode.is_active
        assert "filter_enabled" not in result and "camera_stable_ratio" not in result
        assert "hand_motion_prefilter" not in result
        assert "motion measurements completed" in episode.governance[-1].message
        if scenario == "no_pairs":
            assert result["camera_motion_sampled_pairs"] == 0
            assert result["camera_large_motion_ratio"] is None
            assert result["camera_motion_reliable_ratio"] is None
        elif scenario == "unstable":
            assert result["camera_large_motion_ratio"] == 1
        else:
            assert result["camera_large_motion_ratio"] is None
            assert result["camera_motion_reliable_ratio"] == 0
        observations.append(result)
    assert observations[0] == observations[1]


def test_measurements_only_still_reports_invalid_media(tmp_path):
    path = tmp_path / "missing.avi"
    episode = episode_for({"head": path})
    with pytest.raises(EpisodeDataError):
        motion.CameraMotionFilterOperator().process_episode(episode)
