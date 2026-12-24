"""Dataset task-diversity report derived from episode tagging results."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from statistics import fmean, pstdev
from typing import Any, TypedDict

from recipe.common.core.aggregation import AggregateEpisodeRecord, DatasetAggregateTask
from recipe.common.core.models import EpisodeActivity, GovernanceOutcome
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.stages.aggregates.base import DatasetAggregateStage

_TAG_PATHS = (
    ("action_tag",),
    ("env_tag",),
    ("object_tag", "physical"),
    ("object_tag", "functional"),
    ("object_tag", "difficulty"),
)


class _TaskStats(TypedDict):
    duration_max: float
    duration_mean: float
    duration_min: float
    duration_std: float
    episode_count: int
    episode_indices: list[int]
    episode_uids: list[str]
    task_description: str


@component(name="task_diversity", kind=ComponentKind.AGGREGATE)
class TaskDiversityStage(DatasetAggregateStage):
    """Summarize valid active episode tags without rerunning tagging."""

    @staticmethod
    def validate_configuration(
        *,
        tagging_operator: str = "episode_tagging",
        min_episodes_per_task: int = 30,
        duration_cv_threshold: float = 0.5,
    ) -> None:
        if not isinstance(tagging_operator, str) or not tagging_operator.strip():
            raise ValueError("tagging_operator must be a non-empty string")
        if (
            not isinstance(min_episodes_per_task, int)
            or isinstance(min_episodes_per_task, bool)
            or min_episodes_per_task < 1
        ):
            raise ValueError("min_episodes_per_task must be a positive integer")
        if (
            isinstance(duration_cv_threshold, bool)
            or not isinstance(duration_cv_threshold, (int, float))
            or not math.isfinite(duration_cv_threshold)
            or duration_cv_threshold < 0
        ):
            raise ValueError("duration_cv_threshold must be a non-negative finite number")

    def __init__(
        self,
        *,
        tagging_operator: str = "episode_tagging",
        min_episodes_per_task: int = 30,
        duration_cv_threshold: float = 0.5,
    ) -> None:
        TaskDiversityStage.validate_configuration(
            tagging_operator=tagging_operator,
            min_episodes_per_task=min_episodes_per_task,
            duration_cv_threshold=duration_cv_threshold,
        )
        super().__init__(name="task_diversity")
        self.tagging_operator = tagging_operator.strip()
        self.min_episodes_per_task = min_episodes_per_task
        self.duration_cv_threshold = float(duration_cv_threshold)

    def aggregate(self, task: DatasetAggregateTask) -> Mapping[str, Any]:
        counts: dict[str, defaultdict[str, int]] = {
            ".".join(path): defaultdict(int) for path in _TAG_PATHS
        }
        action_members: dict[str, list[AggregateEpisodeRecord]] = defaultdict(list)
        diagnostics: list[dict[str, object]] = []
        untagged_episodes: list[dict[str, object]] = []

        for record in task.episodes:
            tagging = record.operator_results.get(self.tagging_operator)
            extracted = _extract_tags(tagging)
            tagging_reason = None
            if extracted is None:
                tagging_reason = (
                    f"{'missing' if tagging is None else 'malformed'} "
                    f"{self.tagging_operator} result"
                )
                untagged_episodes.append(
                    {
                        "episode_uid": record.episode_uid,
                        "reason": tagging_reason,
                        "source_order": record.source_ref.source_order,
                    }
                )
            elif not extracted[("action_tag",)]:
                tagging_reason = f"empty action_tag in {self.tagging_operator} result"
                untagged_episodes.append(
                    {
                        "episode_uid": record.episode_uid,
                        "reason": tagging_reason,
                        "source_order": record.source_ref.source_order,
                    }
                )
            reason = _excluded_reason(record) or tagging_reason
            if extracted is None or reason is not None:
                diagnostics.append(
                    {
                        "episode_uid": record.episode_uid,
                        "reason": reason,
                        "source_order": record.source_ref.source_order,
                    }
                )
                continue
            for path, labels in extracted.items():
                key = ".".join(path)
                for label in labels:
                    counts[key][label] += 1
            for label in extracted[("action_tag",)]:
                action_members[label].append(record)

        issues: list[dict[str, object]] = []
        if not action_members:
            # A report stage must not destroy an otherwise successful run: publish
            # a degraded report and let the error issue mark passed=False.
            issues.append(
                {
                    "episode_count": 0,
                    "level": "error",
                    "message": "no valid active episode_tagging results",
                    "task_description": "",
                }
            )

        task_stats = [_task_stats(tag, action_members[tag]) for tag in sorted(action_members)]
        issues.extend(
            {
                "episode_count": stats["episode_count"],
                "level": "error",
                "message": (
                    f"task {stats['task_description']!r} has {stats['episode_count']} episodes; "
                    f"minimum is {self.min_episodes_per_task}"
                ),
                "task_description": stats["task_description"],
            }
            for stats in task_stats
            if stats["episode_count"] < self.min_episodes_per_task
        )
        means = [stats["duration_mean"] for stats in task_stats]
        mean_duration = fmean(means) if means else 0.0
        duration_cv = 0.0
        if mean_duration > 0:
            duration_cv = pstdev(means) / mean_duration
            if duration_cv > self.duration_cv_threshold:
                issues.append(
                    {
                        "duration_cv": duration_cv,
                        "level": "warning",
                        "message": (
                            f"action-tag duration mean CV {duration_cv:g} exceeds "
                            f"{self.duration_cv_threshold:g}"
                        ),
                    }
                )

        below_minimum = {
            str(issue["task_description"])
            for issue in issues
            if issue["level"] == "error" and issue["task_description"]
        }
        episode_governance: dict[str, dict[str, object]] = {}
        for record in task.episodes:
            tagging = _extract_tags(record.operator_results.get(self.tagging_operator))
            tags = ["task_diversity_evaluated"]
            if tagging is None or not tagging[("action_tag",)]:
                tags.append("task_diversity_untagged")
            elif any(label in below_minimum for label in tagging[("action_tag",)]):
                tags.append("task_diversity_underrepresented")
            elif record.activity is EpisodeActivity.ACTIVE:
                tags.append("task_diversity_passed")
            episode_governance[record.episode_uid] = {
                "attributes": {
                    "task_diversity_task_count": len(action_members),
                },
                "scores": {
                    "task_diversity_duration_cv": duration_cv,
                },
                "tags": tags,
            }

        return {
            "active_episodes": sum(
                record.activity is EpisodeActivity.ACTIVE for record in task.episodes
            ),
            "diagnostics": diagnostics,
            "duration_coefficient_of_variation": duration_cv,
            "episode_governance": episode_governance,
            "failed_episodes": sum(
                record.terminal_outcome is GovernanceOutcome.FAILED for record in task.episodes
            ),
            "filtered_episodes": sum(
                record.terminal_outcome is GovernanceOutcome.FILTERED for record in task.episodes
            ),
            "issues": issues,
            "passed": not any(issue["level"] == "error" for issue in issues),
            "success": True,
            "tag_counts": {name: dict(sorted(labels.items())) for name, labels in counts.items()},
            "task_stats": task_stats,
            "tasks_below_minimum": [
                issue["task_description"]
                for issue in issues
                if issue["level"] == "error" and issue["task_description"]
            ],
            "total_episodes": len(task.episodes),
            "total_tasks": len(action_members),
            "untagged_episodes": untagged_episodes,
        }


def _excluded_reason(record: AggregateEpisodeRecord) -> str | None:
    if record.activity is EpisodeActivity.ACTIVE:
        return None
    return record.terminal_outcome.value


def _extract_tags(value: object) -> dict[tuple[str, ...], list[str]] | None:
    if not isinstance(value, Mapping) or set(value) != {"action_tag", "env_tag", "object_tag"}:
        return None
    object_tags = value["object_tag"]
    if not isinstance(object_tags, Mapping) or set(object_tags) != {
        "physical",
        "functional",
        "difficulty",
    }:
        return None
    values: dict[tuple[str, ...], object] = {
        ("action_tag",): value["action_tag"],
        ("env_tag",): value["env_tag"],
        ("object_tag", "physical"): object_tags["physical"],
        ("object_tag", "functional"): object_tags["functional"],
        ("object_tag", "difficulty"): object_tags["difficulty"],
    }
    result: dict[tuple[str, ...], list[str]] = {}
    for path, labels in values.items():
        if not isinstance(labels, (list, tuple)) or any(
            not isinstance(label, str) or not label.strip() for label in labels
        ):
            return None
        result[path] = sorted({label.strip() for label in labels})
    return result


def _task_stats(tag: str, members: list[AggregateEpisodeRecord]) -> _TaskStats:
    durations = [record.frame_count / record.fps for record in members]
    return {
        "duration_max": max(durations),
        "duration_mean": fmean(durations),
        "duration_min": min(durations),
        "duration_std": pstdev(durations),
        "episode_count": len(members),
        "episode_indices": [record.source_ref.source_order for record in members],
        "episode_uids": [record.episode_uid for record in members],
        "task_description": tag,
    }
