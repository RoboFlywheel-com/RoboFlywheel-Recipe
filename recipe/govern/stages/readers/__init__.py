"""Reader Stage implementations."""

from collections.abc import Callable
from functools import cache

from recipe.common.core.registry import ComponentKind, discover_components
from recipe.govern.stages.readers.lerobot_v21 import EpisodeValidator, LeRobotReader
from recipe.govern.stages.readers.ref_source import (
    Pass2EpisodeRefTask,
    Pass2PlanShardTask,
    Pass2ReadAndSeedStage,
    Pass2RefSource,
)


@cache
def _source_normalizers() -> dict[str, Callable[[list[str], bool], list[str]]]:
    normalizers = {}
    for reader in discover_components((__name__,)):
        declaration = vars(reader)["__component_declaration__"]
        normalize = getattr(reader, "normalize_source_paths", None)
        if declaration.kind is ComponentKind.READER and normalize is not None:
            normalizers[declaration.name] = normalize
    return normalizers


def normalize_reader_source_paths(name: str, paths: list[str], *, has_revisions: bool) -> list[str]:
    """Apply builtin source semantics before a Recipe is bound to a run Registry."""
    normalize = _source_normalizers().get(name)
    if normalize is None:
        return sorted(set(paths))
    return normalize(paths, has_revisions)


__all__ = [
    "EpisodeValidator",
    "LeRobotReader",
    "Pass2EpisodeRefTask",
    "Pass2PlanShardTask",
    "Pass2ReadAndSeedStage",
    "Pass2RefSource",
]
