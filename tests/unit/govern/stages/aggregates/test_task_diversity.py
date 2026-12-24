from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pytest

from recipe.common.core import AggregateEpisodeRecord, DatasetAggregateTask, DatasetManifest
from recipe.govern.stages.aggregates import TaskDiversityStage

_DEFAULT_TAGGING = object()


def _tagging(
    *,
    action_tag: list[str] | None = None,
    env_tag: list[str] | None = None,
    physical: list[str] | None = None,
    functional: list[str] | None = None,
    difficulty: list[str] | None = None,
) -> dict[str, object]:
    return {
        "action_tag": action_tag if action_tag is not None else ["抓取（Pick）"],
        "env_tag": env_tag if env_tag is not None else ["家居服务-厨房-整理-整理杯子"],
        "object_tag": {
            "physical": physical if physical is not None else ["杯子"],
            "functional": functional if functional is not None else ["容器"],
            "difficulty": difficulty if difficulty is not None else ["简单"],
        },
    }


def _episode(
    *,
    uid: str = "ep-1",
    order: int = 1,
    activity: str = "active",
    outcome: str = "passed",
    frames: int = 60,
    fps: float = 30.0,
    action_tag: list[str] | None = None,
    env_tag: list[str] | None = None,
    physical: list[str] | None = None,
    functional: list[str] | None = None,
    difficulty: list[str] | None = None,
    tagging: object = _DEFAULT_TAGGING,
) -> AggregateEpisodeRecord:
    if tagging is _DEFAULT_TAGGING:
        tagging = _tagging(
            action_tag=action_tag,
            env_tag=env_tag,
            physical=physical,
            functional=functional,
            difficulty=difficulty,
        )
    results: dict[str, object] = {}
    if tagging is not None:
        results["episode_tagging"] = tagging
    return AggregateEpisodeRecord.from_dict(
        {
            "activity": activity,
            "episode_uid": uid,
            "fps": fps,
            "frame_count": frames,
            "operator_results": results,
            "source_ref": {
                "data_path": None,
                "dataset_uri": "file:///dataset",
                "episode_key": uid,
                "format_name": "lerobot_v21",
                "source_order": order,
            },
            "source_to_episode_fields": {},
            "task_description": "tagged task",
            "terminal_outcome": outcome,
        }
    )


def _aggregate_task(*episodes: AggregateEpisodeRecord) -> DatasetAggregateTask:
    return DatasetAggregateTask(
        manifest=DatasetManifest("lerobot_v21", "file:///dataset", "file:///dataset/meta"),
        episodes=episodes,
    )


def _report(task: DatasetAggregateTask) -> dict[str, Any]:
    def thaw(value: object) -> Any:
        if isinstance(value, Mapping):
            return {key: thaw(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [thaw(item) for item in value]
        return value

    return thaw(task.operator_results["task_diversity"])


def test_task_diversity_counts_each_episode_once_per_label() -> None:
    task = _aggregate_task(
        _episode(
            action_tag=["抓取（Pick）", "抓取（Pick）", "放置（Place）"],
            env_tag=["家居服务-厨房-整理-整理杯子"],
            frames=60,
            fps=30.0,
        )
    )

    result = TaskDiversityStage(min_episodes_per_task=1).process(task)

    report = _report(result)
    assert report["success"] is True
    assert report["tag_counts"]["action_tag"] == {"抓取（Pick）": 1, "放置（Place）": 1}
    assert report["task_stats"][0]["duration_mean"] == 2.0


def test_task_diversity_counts_all_tag_dimensions() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(
                _episode(
                    env_tag=["环境"],
                    physical=["物体"],
                    functional=["用途"],
                    difficulty=["难度"],
                )
            )
        )
    )

    assert report["tag_counts"] == {
        "action_tag": {"抓取（Pick）": 1},
        "env_tag": {"环境": 1},
        "object_tag.difficulty": {"难度": 1},
        "object_tag.functional": {"用途": 1},
        "object_tag.physical": {"物体": 1},
    }


def test_task_diversity_excludes_inactive_and_failed_records_from_statistics() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(
                _episode(uid="active", order=2),
                _episode(uid="filtered", order=1, activity="inactive", outcome="filtered"),
                _episode(uid="failed", order=3, activity="inactive", outcome="failed"),
            )
        )
    )

    assert report["tag_counts"]["action_tag"] == {"抓取（Pick）": 1}
    assert report["diagnostics"] == [
        {"episode_uid": "filtered", "reason": "filtered", "source_order": 1},
        {"episode_uid": "failed", "reason": "failed", "source_order": 3},
    ]


def test_task_diversity_keeps_active_records_regardless_of_latest_nonterminal_outcome() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(_episode(outcome="skipped"))
        )
    )

    assert report["tag_counts"]["action_tag"] == {"抓取（Pick）": 1}


@pytest.mark.parametrize(
    ("tagging", "reason"),
    [
        (None, "missing episode_tagging result"),
        ({"action_tag": []}, "malformed episode_tagging result"),
    ],
)
def test_task_diversity_reports_untagged_active_records(tagging: object, reason: str) -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(_episode(tagging=tagging), _episode(uid="valid", order=2))
        )
    )

    assert report["diagnostics"] == [{"episode_uid": "ep-1", "reason": reason, "source_order": 1}]
    assert report["tag_counts"]["action_tag"] == {"抓取（Pick）": 1}


def test_task_diversity_uses_population_duration_statistics_in_source_order() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(
                _episode(uid="later", order=2, frames=90),
                _episode(uid="first", order=1, frames=30),
            )
        )
    )

    stats = report["task_stats"]
    assert stats == [
        {
            "duration_max": 3.0,
            "duration_mean": 2.0,
            "duration_min": 1.0,
            "duration_std": 1.0,
            "episode_count": 2,
            "episode_indices": [1, 2],
            "episode_uids": ["first", "later"],
            "task_description": "抓取（Pick）",
        }
    ]


def test_task_diversity_reports_count_errors_and_duration_cv_warnings() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=2, duration_cv_threshold=0.1).process(
            _aggregate_task(
                _episode(uid="pick-1", order=1, action_tag=["pick"], frames=30),
                _episode(uid="pick-2", order=2, action_tag=["pick"], frames=30),
                _episode(uid="place", order=3, action_tag=["place"], frames=120),
            )
        )
    )

    assert report["passed"] is False
    assert report["issues"] == [
        {
            "episode_count": 1,
            "level": "error",
            "message": "task 'place' has 1 episodes; minimum is 2",
            "task_description": "place",
        },
        {
            "duration_cv": 0.6,
            "level": "warning",
            "message": "action-tag duration mean CV 0.6 exceeds 0.1",
        },
    ]


def test_task_diversity_public_report_contract_for_mixed_terminal_records() -> None:
    task = _aggregate_task(
        _episode(uid="multi", order=1, action_tag=["place", "pick", "pick"], frames=30),
        _episode(uid="pick", order=2, action_tag=["pick"], frames=210, outcome="skipped"),
        _episode(uid="missing", order=3, tagging=None),
        _episode(uid="malformed", order=4, tagging={"action_tag": []}),
        _episode(uid="filtered", order=5, activity="inactive", outcome="filtered", tagging=None),
        _episode(
            uid="failed",
            order=6,
            activity="inactive",
            outcome="failed",
            tagging={"action_tag": []},
        ),
    )

    report = _report(TaskDiversityStage(min_episodes_per_task=3).process(task))
    episode_governance = report.pop("episode_governance")

    assert episode_governance == {
        episode_uid: {
            "attributes": {"task_diversity_task_count": 2},
            "scores": {"task_diversity_duration_cv": 0.6},
            "tags": [
                "task_diversity_evaluated",
                (
                    "task_diversity_underrepresented"
                    if episode_uid in {"multi", "pick"}
                    else "task_diversity_untagged"
                ),
            ],
        }
        for episode_uid in ("multi", "pick", "missing", "malformed", "filtered", "failed")
    }

    assert report == {
        "success": True,
        "passed": False,
        "total_tasks": 2,
        "total_episodes": 6,
        "active_episodes": 4,
        "filtered_episodes": 1,
        "failed_episodes": 1,
        "untagged_episodes": [
            {
                "episode_uid": "missing",
                "source_order": 3,
                "reason": "missing episode_tagging result",
            },
            {
                "episode_uid": "malformed",
                "source_order": 4,
                "reason": "malformed episode_tagging result",
            },
            {
                "episode_uid": "filtered",
                "source_order": 5,
                "reason": "missing episode_tagging result",
            },
            {
                "episode_uid": "failed",
                "source_order": 6,
                "reason": "malformed episode_tagging result",
            },
        ],
        "tasks_below_minimum": ["pick", "place"],
        "duration_coefficient_of_variation": 0.6,
        "tag_counts": {
            "action_tag": {"pick": 2, "place": 1},
            "env_tag": {"家居服务-厨房-整理-整理杯子": 2},
            "object_tag.physical": {"杯子": 2},
            "object_tag.functional": {"容器": 2},
            "object_tag.difficulty": {"简单": 2},
        },
        "task_stats": [
            {
                "task_description": "pick",
                "episode_count": 2,
                "episode_uids": ["multi", "pick"],
                "episode_indices": [1, 2],
                "duration_mean": 4.0,
                "duration_std": 3.0,
                "duration_min": 1.0,
                "duration_max": 7.0,
            },
            {
                "task_description": "place",
                "episode_count": 1,
                "episode_uids": ["multi"],
                "episode_indices": [1],
                "duration_mean": 1.0,
                "duration_std": 0.0,
                "duration_min": 1.0,
                "duration_max": 1.0,
            },
        ],
        "issues": [
            {
                "episode_count": 2,
                "level": "error",
                "task_description": "pick",
                "message": "task 'pick' has 2 episodes; minimum is 3",
            },
            {
                "episode_count": 1,
                "level": "error",
                "task_description": "place",
                "message": "task 'place' has 1 episodes; minimum is 3",
            },
            {
                "duration_cv": 0.6,
                "level": "warning",
                "message": "action-tag duration mean CV 0.6 exceeds 0.5",
            },
        ],
        "diagnostics": [
            {
                "episode_uid": "missing",
                "source_order": 3,
                "reason": "missing episode_tagging result",
            },
            {
                "episode_uid": "malformed",
                "source_order": 4,
                "reason": "malformed episode_tagging result",
            },
            {"episode_uid": "filtered", "source_order": 5, "reason": "filtered"},
            {"episode_uid": "failed", "source_order": 6, "reason": "failed"},
        ],
    }


@pytest.mark.parametrize(
    ("tags", "frames"), [(["pick"], 30), (["pick"], 0), (["pick", "place"], 0)]
)
def test_task_diversity_always_reports_finite_zero_cv(tags: list[str], frames: int) -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(_episode(action_tag=tags, frames=frames))
        )
    )

    assert report["duration_coefficient_of_variation"] == 0.0
    assert report["tasks_below_minimum"] == []
    assert report["untagged_episodes"] == []
    assert report["passed"] is True
    assert report["issues"] == []


def test_task_diversity_orders_tags_and_statistics_deterministically() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(
                _episode(uid="z", order=2, action_tag=["z", "a"]),
                _episode(uid="a", order=1, action_tag=["a"]),
            )
        )
    )

    assert list(report["tag_counts"]["action_tag"]) == ["a", "z"]
    assert [item["task_description"] for item in report["task_stats"]] == ["a", "z"]
    assert report["task_stats"][0]["episode_uids"] == ["a", "z"]


def test_task_diversity_degrades_when_no_valid_tagged_episodes() -> None:
    report = _report(TaskDiversityStage().process(_aggregate_task(_episode(tagging=None))))

    assert report["success"] is True
    assert report["passed"] is False
    assert report["issues"] == [
        {
            "episode_count": 0,
            "level": "error",
            "message": "no valid active episode_tagging results",
            "task_description": "",
        }
    ]
    assert report["task_stats"] == []
    assert report["total_tasks"] == 0
    assert report["tasks_below_minimum"] == []
    assert report["duration_coefficient_of_variation"] == 0.0
    assert report["tag_counts"] == {
        "action_tag": {},
        "env_tag": {},
        "object_tag.physical": {},
        "object_tag.functional": {},
        "object_tag.difficulty": {},
    }
    assert [item["episode_uid"] for item in report["untagged_episodes"]] == ["ep-1"]
    governance = report["episode_governance"]["ep-1"]
    assert governance["tags"] == ["task_diversity_evaluated", "task_diversity_untagged"]
    assert governance["attributes"] == {"task_diversity_task_count": 0}
    assert governance["scores"] == {"task_diversity_duration_cv": 0.0}


def test_task_diversity_degrades_when_every_action_tag_is_empty() -> None:
    report = _report(
        TaskDiversityStage().process(
            _aggregate_task(
                _episode(
                    action_tag=[],
                    env_tag=[],
                    physical=[],
                    functional=[],
                    difficulty=[],
                )
            )
        )
    )

    assert report["success"] is True
    assert report["passed"] is False
    assert report["issues"][0]["message"] == "no valid active episode_tagging results"
    assert report["task_stats"] == []
    assert report["total_tasks"] == 0
    untagged = report["untagged_episodes"]
    assert [item["episode_uid"] for item in untagged] == ["ep-1"]
    assert untagged[0]["reason"] == "empty action_tag in episode_tagging result"
    governance = report["episode_governance"]["ep-1"]
    assert governance["tags"] == ["task_diversity_evaluated", "task_diversity_untagged"]


def test_task_diversity_marks_empty_action_tag_episode_untagged() -> None:
    report = _report(
        TaskDiversityStage(min_episodes_per_task=1).process(
            _aggregate_task(
                _episode(uid="tagged", order=1),
                _episode(
                    uid="empty",
                    order=2,
                    action_tag=[],
                    env_tag=[],
                    physical=[],
                    functional=[],
                    difficulty=[],
                ),
            )
        )
    )

    assert report["passed"] is True
    assert report["total_tasks"] == 1
    assert report["tag_counts"]["action_tag"] == {"抓取（Pick）": 1}
    assert report["episode_governance"]["tagged"]["tags"] == [
        "task_diversity_evaluated",
        "task_diversity_passed",
    ]
    assert report["episode_governance"]["empty"]["tags"] == [
        "task_diversity_evaluated",
        "task_diversity_untagged",
    ]
    assert [item["episode_uid"] for item in report["untagged_episodes"]] == ["empty"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"tagging_operator": " "}, "tagging_operator"),
        ({"min_episodes_per_task": 0}, "min_episodes_per_task"),
        ({"min_episodes_per_task": True}, "min_episodes_per_task"),
        ({"duration_cv_threshold": -0.1}, "duration_cv_threshold"),
        ({"duration_cv_threshold": math.nan}, "duration_cv_threshold"),
    ],
)
def test_task_diversity_validates_constructor_options(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TaskDiversityStage(**kwargs)
