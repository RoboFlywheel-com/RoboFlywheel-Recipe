"""Compile the two actual execution wrappers before acquiring compute residency."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from recipe.common.core.registry import ComponentKind
from recipe.common.core.stage import Stage
from recipe.govern.pipeline import Pipeline
from recipe.govern.pipeline.multipass.inline_provider import InlineEvidenceStore
from recipe.govern.pipeline.multipass.inline_sink import (
    InlineEvidenceProjection,
    InlineEvidenceSink,
)
from recipe.govern.pipeline.multipass.pass1 import _PASS1_COMPLETION_FILENAME, _build_pass1_pipeline
from recipe.govern.pipeline.multipass.pass2 import _Pass2TaskSource
from recipe.govern.pipeline.planning import ConvergeSegment, ExecutionPlan, PipelineSegment
from recipe.govern.pipeline.task_plan_store import TaskPlanSource
from recipe.govern.spec import BoundGovernComponents
from recipe.govern.stages.readers import LeRobotReader, Pass2ReadAndSeedStage


def build_resource_pipelines(
    components: BoundGovernComponents,
    plan: ExecutionPlan,
    source: TaskPlanSource,
    *,
    run_id: str,
    scratch_root: Path,
) -> tuple[Pipeline, Pipeline]:
    reader = cast(LeRobotReader, components.reader)
    first = cast(PipelineSegment, plan.segments[0])
    converge = cast(ConvergeSegment, plan.segments[1])
    sink = InlineEvidenceSink(
        store=InlineEvidenceStore(scratch_root),
        run_id=run_id,
        segment=first.name,
        projection=cast(InlineEvidenceProjection, converge.provider),
        dataset_manifests=source.manifests,
        dataset_ordinals=source.dataset_ordinals,
        capture_state=True,
    )
    pass1 = _build_pass1_pipeline(
        plan=plan, segment=first, reader=reader, components=components, sink=sink
    )
    boundary = next(
        index
        for index, entry in enumerate(components.pipeline_components)
        if entry.kind is ComponentKind.CONVERGE_OP
    )
    operators = tuple(
        cast(Stage[Any, Any], entry.component)
        for entry in components.pipeline_components[boundary + 1 :]
    )
    pass2 = Pipeline.from_stages(
        (
            _Pass2TaskSource(),
            Pass2ReadAndSeedStage(reader, decision_stage_name=converge.name),
            *operators,
            cast(Stage[Any, Any], components.writer),
        ),
        name="pass2",
    )
    return pass1, pass2


def needs_stage1_compute(source: TaskPlanSource, provider_root: Path) -> bool:
    """Select compute frontiers; the Pass1 runner still validates every completion."""
    return any(
        seal.task_count > 0
        and not (provider_root / seal.manifest.dataset_id / _PASS1_COMPLETION_FILENAME).is_file()
        for seal in source.collection.datasets
    )


def summarize_resources(raw: dict[str, Any]) -> dict[str, Any]:
    """Expose bounded counts and reasons without persisting Task grants or tokens."""
    return {
        **{key: value for key, value in raw.items() if key not in {"grants", "pending"}},
        "grant_count": raw.get("grant_count", len(raw.get("grants", ()))),
        "pending_count": raw.get("pending_count", len(raw.get("pending", ()))),
    }
