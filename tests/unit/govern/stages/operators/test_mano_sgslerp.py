from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy.signal import savgol_filter

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.govern.stages.operators.mano_sgslerp import (
    SLOTS,
    ManoSGSlerpOperator,
    derive_next_absolute_action,
    smooth_mano_200_sgslerp,
)


def _episode(states: np.ndarray) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key="0",
        source_order=0,
    )
    return Episode(
        EpisodeRef.from_source(source, frame_count=len(states)),
        fields={"observation.state": states.tolist(), "action": states.tolist()},
    )


def test_smooth_mano_200_matches_scipy_and_preserves_reserved_slots() -> None:
    states = np.zeros((21, 200), dtype=np.float64)
    signal = np.linspace(0.0, 1.0, 21) ** 2
    states[:, 0] = signal
    states[:, 90:110] = np.arange(20)
    states[:, 40] = np.arange(21)

    result = smooth_mano_200_sgslerp(states, window=15, polyorder=3, sigma=4.0)

    assert result[:, 0] == pytest.approx(savgol_filter(signal, 15, 3))
    assert result[:, 90:110] == pytest.approx(states[:, 90:110])
    assert result[:, 40] == pytest.approx(states[:, 40])


def test_mano_sgslerp_updates_state_and_next_absolute_action() -> None:
    states = np.zeros((5, 200), dtype=np.float32)
    states[:, slice(*SLOTS["right_wrist_pos"])] = np.arange(5)[:, None]
    episode = _episode(states)

    ManoSGSlerpOperator(savgol_window=3, savgol_polyorder=1).process(
        EpisodeTask.from_episodes([episode])
    )

    smoothed = np.asarray(episode.fields["observation.state"])
    actions = np.asarray(episode.fields["action"])
    assert actions == pytest.approx(derive_next_absolute_action(smoothed))
    report = episode.metadata["operator_results"]["mano_sgslerp"]
    assert report == {
        "success": True,
        "num_episodes": 1,
        "num_frames": 5,
        "num_parquet_files": 1,
        "num_video_files": 0,
        "savgol_window": 3,
        "savgol_polyorder": 1,
        "slerp_sigma": 4.0,
    }


def test_mano_sgslerp_rejects_non_200d_state() -> None:
    episode = _episode(np.zeros((3, 199), dtype=np.float32))

    with pytest.raises(ValueError, match="200"):
        ManoSGSlerpOperator().process(EpisodeTask.from_episodes([episode]))


def test_mano_sgslerp_requires_next_absolute_action_mode() -> None:
    episode = _episode(np.zeros((3, 200), dtype=np.float32))

    with pytest.raises(ValueError, match="next_absolute"):
        ManoSGSlerpOperator(action_mode="current_absolute").process(
            EpisodeTask.from_episodes([episode])
        )
