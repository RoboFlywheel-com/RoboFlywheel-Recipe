from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.models import DatasetManifest, EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.checkpoint import (
    RunCheckpointRecord,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
)
from recipe.govern.pipeline.multipass.dataset_runtime import _initialize_stage2_layout
from recipe.govern.pipeline.task_plan_store import TaskPlanStore


def _source(tmp_path):
    uri = (tmp_path / "data").as_uri()
    manifest = DatasetManifest(
        format_name="lerobot_v2.1",
        dataset_uri=uri,
        episode_index_uri=f"{uri}/meta/episodes.jsonl",
        expected_episode_count=1,
    )
    task = EpisodeRefTask.from_refs(
        (
            EpisodeRef.from_source(
                SourceRef(manifest.format_name, uri, "0", 0),
                frame_count=1,
                task_names=("test",),
            ),
        )
    )
    return (
        TaskPlanStore(tmp_path / "plan")
        .prepare(
            SimpleNamespace(
                manifests=(manifest,),
                source_identity="1" * 64,
                iter_dataset_tasks=lambda _: iter((task,)),
            ),
            memory_budget_bytes=1024,
            force_spill=True,
        )
        .source
    )


def test_new_shared_layout_is_stable_before_datasets_are_ready(tmp_path: Path) -> None:
    source = _source(tmp_path)
    root, checkpoints = tmp_path / "run", tmp_path / "checkpoints"
    plan = cast(Any, SimpleNamespace(fingerprint="2" * 64))
    recipe = cast(Any, SimpleNamespace(to_dict=lambda: {"recipe": 1}))
    shared, record = _initialize_stage2_layout(
        root,
        checkpoints,
        source=source,
        plan=plan,
        recipe=recipe,
        run_id="run",
    )
    assert shared == checkpoints / "stage2"
    assert record is not None and record.status == "running"
    assert record.source_fingerprint == source.full_plan_fingerprint
    assert load_run_checkpoint(shared, run_id="run") == record
    assert _initialize_stage2_layout(
        root,
        checkpoints,
        source=source,
        plan=plan,
        recipe=recipe,
        run_id="run",
    ) == (shared, record)
    marker = json.loads((root / "stage2-layout.json").read_text())
    marker["layout"] = "unknown"
    (root / "stage2-layout.json").write_text(json.dumps(marker))
    with pytest.raises(ConfigurationError, match="layout"):
        _initialize_stage2_layout(
            root,
            checkpoints,
            source=source,
            plan=plan,
            recipe=recipe,
            run_id="run",
        )


def test_existing_per_dataset_checkpoint_keeps_its_layout(tmp_path: Path) -> None:
    source = _source(tmp_path)
    root, checkpoints = tmp_path / "run", tmp_path / "checkpoints"
    original = RunCheckpointRecord("run", "a" * 64, "b" * 64)
    old_path = checkpoints / "datasets" / source.manifests[0].dataset_id
    create_run_checkpoint(old_path, record=original)
    assert _initialize_stage2_layout(
        root,
        checkpoints,
        source=source,
        plan=cast(Any, SimpleNamespace(fingerprint="2" * 64)),
        recipe=cast(Any, SimpleNamespace(to_dict=lambda: {"recipe": 1})),
        run_id="run",
    ) == (None, None)
    assert not (checkpoints / "stage2").exists()
    assert load_run_checkpoint(old_path, run_id="run") == original


def test_completed_shared_layout_preserves_finalized_fastpath_identity(tmp_path: Path) -> None:
    source = _source(tmp_path)
    root, checkpoints = tmp_path / "run", tmp_path / "checkpoints"
    plan = cast(Any, SimpleNamespace(fingerprint="2" * 64))
    recipe = cast(Any, SimpleNamespace(to_dict=lambda: {"recipe": 1}))
    shared, running = _initialize_stage2_layout(
        root,
        checkpoints,
        source=source,
        plan=plan,
        recipe=recipe,
        run_id="run",
    )
    assert shared is not None and running is not None
    finalize_run_checkpoint(shared, record=running, output_summary={"verified": True})
    # The completion-first caller needs persisted lifecycle, not a fresh running header.
    _, restored = _initialize_stage2_layout(
        root,
        checkpoints,
        source=source,
        plan=plan,
        recipe=recipe,
        run_id="run",
    )
    assert restored is not None and restored.status == "finalized"
    assert restored.output_summary == {"verified": True}
    assert not (shared / "run" / "checkpoint.mdb").exists()
