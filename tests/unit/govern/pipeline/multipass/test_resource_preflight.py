from __future__ import annotations

from types import SimpleNamespace

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.executor.ray_data.run_resources import RunResourceBroker
from recipe.govern.pipeline.multipass.pass1 import _PASS1_COMPLETION_FILENAME
from recipe.govern.pipeline.multipass.resource_preflight import (
    needs_stage1_compute,
    summarize_resources,
)


def test_completed_stage1_resume_does_not_require_gpu_actor_coexistence(tmp_path):
    source = SimpleNamespace(
        collection=SimpleNamespace(
            datasets=(
                SimpleNamespace(task_count=1, manifest=SimpleNamespace(dataset_id="dataset")),
            )
        )
    )

    def broker_with_actual_frontiers():
        broker = RunResourceBroker({"node": {"CPU": 2, "GPU": 1}})
        if needs_stage1_compute(source, tmp_path):
            broker.register_group(
                {"phase": "stage1", "generation": "stage1", "group": "actor"},
                cap=1,
                resources={"GPU": 1},
                actor_min=1,
                actor_max=1,
            )
        broker.register_group(
            {"phase": "stage2", "generation": "0", "group": "task"},
            cap=1,
            resources={"GPU": 0.5},
            actor_min=0,
            actor_max=0,
        )
        return broker

    assert needs_stage1_compute(source, tmp_path)
    with pytest.raises(ConfigurationError):
        broker_with_actual_frontiers().preflight()
    control = tmp_path / "dataset" / _PASS1_COMPLETION_FILENAME
    control.parent.mkdir()
    control.write_text("completion is still validated by Pass1")
    assert not needs_stage1_compute(source, tmp_path)
    broker_with_actual_frontiers().preflight()


def test_resource_diagnostics_omit_individual_grants_and_work_keys():
    summary = summarize_resources(
        {
            "grants": [{"token": "private", "work_key": "task"}],
            "pending": [{"work_key": "another-task"}],
            "grant_count": 512,
            "pending_count": 42,
            "counters": {"grants_started": 1024},
        }
    )
    assert summary == {
        "grant_count": 512,
        "pending_count": 42,
        "counters": {"grants_started": 1024},
    }
