"""Freeze business retry permissions before rebuilding a multi-pass graph."""

from recipe.common.core.operator import Operator
from recipe.common.core.pipeline import Pipeline


def allows_pipeline_rebuild(pipeline: Pipeline) -> bool:
    return all(
        stage.properties.idempotent and stage.properties.allows_retry
        for stage in pipeline.stages
        if isinstance(stage, Operator)
    )
