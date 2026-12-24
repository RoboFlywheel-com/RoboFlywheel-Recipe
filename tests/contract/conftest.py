from __future__ import annotations

import pytest
from tests.contract.support.operator_contracts import EpisodeTaskFactory, make_episode_task


@pytest.fixture
def episode_task_factory() -> EpisodeTaskFactory:
    """Return the shared constructor for non-empty, deterministic EpisodeTasks."""

    return make_episode_task
