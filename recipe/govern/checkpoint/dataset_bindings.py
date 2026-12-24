"""Immutable Dataset identities and bounded frozen-plan verification for shared checkpoints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.tasks import EpisodeRefTask
from recipe.govern.pipeline.task_plan_store import TaskPlanSource, TaskPlanStore


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def _digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class DatasetCheckpointBinding:
    dataset_id: str
    plan_fingerprint: str
    source_fingerprint: str
    frozen_plan_root: str
    frozen_plan_fingerprint: str
    task_count: int
    episode_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise DataInvariantError("shared checkpoint Dataset identity is invalid")
        if not all(
            _digest(value)
            for value in (
                self.plan_fingerprint,
                self.source_fingerprint,
                self.frozen_plan_fingerprint,
            )
        ):
            raise DataInvariantError("shared checkpoint Dataset fingerprint is invalid")
        if (
            not isinstance(self.frozen_plan_root, str)
            or not Path(self.frozen_plan_root).is_absolute()
            or "://" in self.frozen_plan_root
        ):
            raise DataInvariantError("shared checkpoint frozen plan root must be absolute/local")
        if any(
            type(value) is not int or value < 0 for value in (self.task_count, self.episode_count)
        ):
            raise DataInvariantError("shared checkpoint Dataset counts are invalid")

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict())).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "dataset-checkpoint-binding/v1",
            "dataset_id": self.dataset_id,
            "plan_fingerprint": self.plan_fingerprint,
            "source_fingerprint": self.source_fingerprint,
            "frozen_plan_root": self.frozen_plan_root,
            "frozen_plan_fingerprint": self.frozen_plan_fingerprint,
            "task_count": self.task_count,
            "episode_count": self.episode_count,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DatasetCheckpointBinding:
        if (
            set(raw)
            != {
                "schema_version",
                "dataset_id",
                "plan_fingerprint",
                "source_fingerprint",
                "frozen_plan_root",
                "frozen_plan_fingerprint",
                "task_count",
                "episode_count",
            }
            or raw.get("schema_version") != "dataset-checkpoint-binding/v1"
        ):
            raise DataInvariantError("shared checkpoint Dataset binding fields differ")
        return cls(
            dataset_id=raw["dataset_id"],
            plan_fingerprint=raw["plan_fingerprint"],
            source_fingerprint=raw["source_fingerprint"],
            frozen_plan_root=raw["frozen_plan_root"],
            frozen_plan_fingerprint=raw["frozen_plan_fingerprint"],
            task_count=raw["task_count"],
            episode_count=raw["episode_count"],
        )


class FrozenTaskVerifier:
    """Retain one plan header and bounded segment validation caches, never all Tasks/UIDs."""

    def __init__(self) -> None:
        self._key: tuple[str, str] | None = None
        self._source: TaskPlanSource | None = None

    def load_source(self, binding: DatasetCheckpointBinding) -> TaskPlanSource:
        key = (binding.frozen_plan_root, binding.frozen_plan_fingerprint)
        if self._key != key:
            source = TaskPlanStore(binding.frozen_plan_root).open_source(validate_records=False)
            if source.collection.plan_fingerprint != binding.frozen_plan_fingerprint:
                raise DataInvariantError("shared checkpoint frozen plan fingerprint differs")
            source._validated_segments.clear()
            self._key, self._source = key, source
        assert self._source is not None
        source = self._source
        selected = source.select_dataset(binding.dataset_id)
        if (selected.collection.task_count, selected.collection.episode_count) != (
            binding.task_count,
            binding.episode_count,
        ):
            raise DataInvariantError("shared checkpoint frozen Dataset counts differ")
        return selected

    def load_task(
        self,
        binding: DatasetCheckpointBinding,
        task_id: str,
        proof: Mapping[str, Any],
        episode_count: int,
    ) -> EpisodeRefTask:
        if (
            set(proof) != {"dataset_id", "binding_digest", "path", "offset", "length"}
            or proof.get("dataset_id") != binding.dataset_id
            or proof.get("binding_digest") != binding.digest
            or not isinstance(proof.get("path"), str)
            or type(proof.get("offset")) is not int
            or type(proof.get("length")) is not int
        ):
            raise DataInvariantError("shared checkpoint Task binding is invalid")
        source = self.load_source(binding)
        task = source.load_task_at(
            source.manifests[0], path=proof["path"], offset=proof["offset"], length=proof["length"]
        )
        while len(source._validated_segments) > 16:
            source._validated_segments.pop(next(iter(source._validated_segments)))
        if task.task_id != task_id or len(task.episode_refs) != episode_count:
            raise DataInvariantError("shared checkpoint Task differs from its frozen plan")
        return task
