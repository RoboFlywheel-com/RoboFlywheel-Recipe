"""Conservative Task-owned paths from a frozen standard LeRobot plan."""

from __future__ import annotations

import re
from pathlib import Path

from recipe.common.core.models import DatasetManifest
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import ResolvedOutputPlan, ResourceLifecycle, ResourceOwnership
from recipe.common.storage.cache.task_deletion import MAX_DESCRIPTOR_BYTES, CacheDeletionTask
from recipe.govern.stages.lerobot_format import LeRobotV21Format, LeRobotV21Info
from recipe.govern.stages.readers.lerobot_v21 import LeRobotReader


def _unique_index_template(template: str) -> bool:
    return bool(re.search(r"\{episode_index(?::[^{}]+)?\}", template))


class EpisodeCacheCandidates:
    """Return exact objects only when standard source indexes map one-to-one."""

    def __init__(
        self,
        reader: LeRobotReader,
        manifests: tuple[DatasetManifest, ...],
        outputs: ResolvedOutputPlan,
    ) -> None:
        self._datasets: dict[
            str, tuple[Path, LeRobotV21Format, LeRobotV21Info, tuple[str, ...]]
        ] = {}
        if type(reader) is not LeRobotReader:
            return
        for manifest in manifests:
            if not reader.is_remote_dataset(manifest.dataset_uri):
                continue
            target = outputs.for_dataset(manifest.dataset_uri).cache
            if target is None:
                continue
            if (
                target.binding.ownership is not ResourceOwnership.FRAMEWORK_MANAGED
                or target.binding.lifecycle is not ResourceLifecycle.RUN_SCOPED
            ):
                continue
            dataset_format = reader._format_for_manifest(manifest)
            info = dataset_format.load_info()
            if not _unique_index_template(info.data_path):
                continue
            video_keys = tuple(
                key
                for key, feature in info.features.items()
                if isinstance(feature, dict) and feature.get("dtype") == "video"
            )
            if video_keys and (
                info.video_path is None
                or not _unique_index_template(info.video_path)
                or (len(video_keys) > 1 and "{video_key}" not in info.video_path)
            ):
                video_keys = ()
            if video_keys and info.video_path is not None:
                data_prefix = info.data_path.partition("{")[0]
                video_prefix = info.video_path.partition("{")[0]
                if data_prefix.startswith(video_prefix) or video_prefix.startswith(data_prefix):
                    continue
            self._datasets[manifest.dataset_uri] = (target.root, dataset_format, info, video_keys)

    @property
    def roots(self) -> tuple[Path, ...]:
        return tuple(sorted({item[0] for item in self._datasets.values()}))

    def for_task(self, task: EpisodeRefTask, manifest: DatasetManifest) -> CacheDeletionTask | None:
        dataset = self._datasets.get(manifest.dataset_uri)
        if dataset is None:
            return None
        root, dataset_format, info, video_keys = dataset
        ranges: list[tuple[int, int]] = []
        seen_indexes: set[int] = set()
        for ref in task.episode_refs:
            source = ref.source_ref
            if (
                source.dataset_uri != manifest.dataset_uri
                or source.format_name != manifest.format_name
            ):
                return None
            try:
                index = int(source.episode_key)
            except ValueError:
                return None
            if index != source.source_order or index in seen_indexes:
                return None
            seen_indexes.add(index)
            data_path = dataset_format.episode_data_path(index, info=info)
            relative_data = data_path.relative_to(dataset_format.root).as_posix()
            if source.data_path != relative_data:
                return None
            if ranges and ranges[-1][1] == index:
                ranges[-1] = (ranges[-1][0], index + 1)
            else:
                ranges.append((index, index + 1))
            if len(ranges) * 144 > MAX_DESCRIPTOR_BYTES:
                raise ValueError("cache deletion Task index description exceeds memory budget")
        result = CacheDeletionTask(
            str(root),
            manifest.dataset_uri,
            task.task_id,
            tuple(ranges),
            info.data_path,
            info.video_path,
            video_keys,
            info.chunks_size,
        )
        if result.memory_bytes > MAX_DESCRIPTOR_BYTES:
            raise ValueError("cache deletion Task description exceeds memory budget")
        return result

    def root_for_dataset(self, dataset_uri: str) -> Path | None:
        dataset = self._datasets.get(dataset_uri)
        return None if dataset is None else dataset[0]
