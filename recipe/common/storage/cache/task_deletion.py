"""Compact, bounded deletion work for one durably committed natural Task."""

from __future__ import annotations

import stat
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_DESCRIPTOR_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class CacheDeletionTask:
    root: str
    dataset_uri: str
    task_id: str
    index_ranges: tuple[tuple[int, int], ...]
    data_template: str
    video_template: str | None
    video_keys: tuple[str, ...]
    chunks_size: int

    @property
    def candidate_count(self) -> int:
        return sum(end - start for start, end in self.index_ranges) * (1 + len(self.video_keys))

    @property
    def memory_bytes(self) -> int:
        """Conservative state/string/index budget; this is not process RSS."""
        return (
            4096
            + 144 * len(self.index_ranges)
            + sum(
                64 + 4 * len(value.encode("utf-8"))
                for value in (
                    self.root,
                    self.dataset_uri,
                    self.task_id,
                    self.data_template,
                    self.video_template or "",
                    *self.video_keys,
                )
            )
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def iter_paths(self, *, include_data: bool = True, include_video: bool = True) -> Iterator[str]:
        if not include_data and not include_video:
            return
        for start, end in self.index_ranges:
            for index in range(start, end):
                values: dict[str, int | str | None] = {
                    "episode_index": index,
                    "episode_chunk": index // self.chunks_size,
                    "video_key": None,
                    "camera_key": None,
                }
                if include_data:
                    yield self.data_template.format_map(values)
                if include_video and self.video_template is not None:
                    for key in self.video_keys:
                        values.update(video_key=key, camera_key=key)
                        yield self.video_template.format_map(values)


@dataclass(frozen=True, slots=True)
class ClosedWorkDeletionTask:
    """A sealed private directory, never an arbitrary recursive deletion request."""

    root: str
    run_id: str
    task_id: str
    owner_token: str

    def __post_init__(self) -> None:
        for name in ("run_id", "task_id", "owner_token"):
            value = getattr(self, name)
            if not value or value in {".", ".."} or any(c in value for c in "/\\\x00"):
                raise ValueError(f"invalid Work deletion {name}")

    @property
    def dataset_uri(self) -> str:
        return "work:" + self.run_id

    @property
    def candidate_count(self) -> None:
        return None

    @property
    def memory_bytes(self) -> int:
        return 4096 + sum(64 + 4 * len(v.encode()) for v in asdict(self).values())

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "source": "closed_work"}


DeletionTask = CacheDeletionTask | ClosedWorkDeletionTask


def prepare_paths(work: DeletionTask) -> tuple[Iterator[str], int]:
    """Adapt authorized sources to the same bounded file-deletion iterator."""
    from recipe.common.storage.cache.deletion import (
        iter_closed_work_files,
        mirror_child_path,
        validate_closed_work,
        validate_mirror_root,
    )

    root = Path(work.root)
    validate_mirror_root(root)
    if isinstance(work, ClosedWorkDeletionTask):
        validate_closed_work(root, work.task_id, work.run_id, work.owner_token)
        return iter_closed_work_files(root, work.task_id), 0

    def present(template: str) -> bool:
        prefix, separator, _ = template.partition("/")
        if not separator or "{" in prefix:
            return True
        path = mirror_child_path(root, prefix)
        try:
            details = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(details.st_mode):
            raise ValueError(f"cache template prefix is not a directory: {path}")
        return True

    data = present(work.data_template)
    video = work.video_template is not None and present(work.video_template)
    count = sum(end - start for start, end in work.index_ranges)
    pruned = count * (int(not data) + len(work.video_keys) * int(not video))
    return work.iter_paths(include_data=data, include_video=video), pruned
