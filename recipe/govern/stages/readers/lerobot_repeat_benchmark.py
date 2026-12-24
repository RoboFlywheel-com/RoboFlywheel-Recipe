"""Isolated Reader for repeating physical LeRobot inputs in throughput benchmarks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.models import DatasetManifest, EpisodeRef
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import Stage
from recipe.common.core.tasks import DEFAULT_MAX_EPISODES_PER_TASK, DatasetTask
from recipe.common.storage import StorageBackend, canonicalize_uri, uri_contains
from recipe.govern.stages.lerobot_format import LeRobotV21Format, LeRobotV21Info
from recipe.govern.stages.readers.lerobot_v21 import (
    EpisodeValidator,
    LeRobotReader,
    _resolve_input_path,
)


@component(
    name="lerobot_repeat_benchmark",
    kind=ComponentKind.READER,
    configuration_validator=LeRobotReader.validate_common_configuration,
)
class LeRobotRepeatBenchmarkReader(LeRobotReader):
    """Repeat source rows with distinct benchmark identities without copying OSS data.

    A repeated path still discovers and caches its physical Dataset only once. The
    synthetic Episode key/order identifies the repetition in the Run's governance
    output; ``data_path`` and media ArtifactRefs continue to point at the physical
    source. These rows are benchmark fixtures, not a publishable source inventory.
    """

    @staticmethod
    def normalize_source_paths(paths: list[str], has_revisions: bool) -> list[str]:
        if has_revisions:
            raise ConfigurationError("benchmark Reader does not support revisions")
        return sorted(paths)

    def __init__(
        self,
        paths: Iterable[str | Path],
        *,
        semantic_map: Mapping[str, str] | None = None,
        validators: Iterable[EpisodeValidator] = (),
        dataset_stages: Iterable[Stage[DatasetTask, DatasetTask]] = (),
        max_episodes_per_task: int = DEFAULT_MAX_EPISODES_PER_TASK,
        max_frames_per_task: int | None = None,
    ) -> None:
        super().__init__(
            paths,
            semantic_map=semantic_map,
            validators=validators,
            dataset_stages=dataset_stages,
            max_episodes_per_task=max_episodes_per_task,
            max_frames_per_task=max_frames_per_task,
        )
        self._repeat_roots = Counter(
            canonicalize_uri(path, backend=StorageBackend.OBJECT)
            if isinstance(path, str) and urlsplit(path).scheme not in {"", "file"}
            else _resolve_input_path(path).as_uri()
            for path in self.paths
        )
        self._source_episode_counts: dict[str, int] = {}

    def _repetitions(self, dataset_uri: str) -> int:
        matches = [
            count
            for root_uri, count in self._repeat_roots.items()
            if uri_contains(root_uri, dataset_uri)
        ]
        if len(matches) != 1:
            raise DataInvariantError(
                f"benchmark Dataset must match exactly one input root: {dataset_uri!r}"
            )
        return matches[0]

    def _expected_episode_count(self, manifest: DatasetManifest, *, info: LeRobotV21Info) -> int:
        self._source_episode_counts[manifest.dataset_uri] = info.total_episodes
        return info.total_episodes * self._repetitions(manifest.dataset_uri)

    def iter_episode_refs(
        self, manifest: DatasetManifest, *, metadata: LeRobotV21Format | None = None
    ) -> Iterator[EpisodeRef]:
        fmt = metadata or self._format_for_manifest(manifest)
        source_count = fmt.load_effective_info().total_episodes
        self._source_episode_counts[manifest.dataset_uri] = source_count
        for repetition in range(self._repetitions(manifest.dataset_uri)):
            for ref in super().iter_episode_refs(manifest, metadata=metadata):
                if repetition == 0:
                    yield ref
                    continue
                order = repetition * source_count + ref.source_ref.source_order
                yield EpisodeRef.from_source(
                    replace(ref.source_ref, episode_key=str(order), source_order=order),
                    frame_count=ref.frame_count,
                    task_names=ref.task_names,
                    task_indices=ref.task_indices,
                )

    def _source_episode_index(self, ref: EpisodeRef, *, info: LeRobotV21Info) -> int:
        uri = ref.source_ref.dataset_uri
        if uri not in self._source_episode_counts:
            self._source_episode_counts[uri] = (
                self._format_for_source(ref).load_effective_info().total_episodes
            )
        source_count = self._source_episode_counts[uri]
        if source_count == 0:
            raise DataInvariantError("benchmark Episode cannot map to an empty source Dataset")
        return ref.source_ref.source_order % source_count
