from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from recipe.govern.stages.operators.vipe_camera_pose import log_episode_duration


def test_timing_reaches_worker_stderr_when_info_logging_is_disabled(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    logger = logging.getLogger(__name__)
    monkeypatch.setattr(logger, "level", logging.WARNING)

    @log_episode_duration
    def process(self: Any, episode: Any) -> None:
        assert episode.episode_uid == "ep_test"

    process(SimpleNamespace(name="vipe_camera_pose"), SimpleNamespace(episode_uid="ep_test"))

    stderr = capsys.readouterr().err
    assert "INFO pose episode timing stage=vipe_camera_pose episode_uid=ep_test" in stderr
    assert "elapsed_seconds=" in stderr
