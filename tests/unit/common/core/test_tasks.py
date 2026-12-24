import pytest

from recipe.common.core import (
    DEFAULT_MAX_EPISODES_PER_TASK,
    DataInvariantError,
    DatasetManifest,
    DatasetTask,
    DatasetTaskPlan,
    Episode,
    EpisodeRef,
    EpisodeRefTask,
    EpisodeTask,
    EpisodeTaskPackingConfig,
    SourceRef,
    iter_packed_episode_refs,
    pack_episode_refs,
)


def make_ref(
    index: int,
    *,
    dataset_uri: str = "file:///dataset",
    frame_count: int | None = None,
) -> EpisodeRef:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=dataset_uri,
        episode_key=str(index),
        source_order=index,
    )
    return EpisodeRef.from_source(source_ref, frame_count=frame_count)


def make_episode(index: int, *, dataset_uri: str = "file:///dataset") -> Episode:
    return Episode(make_ref(index, dataset_uri=dataset_uri))


def make_manifest(*, expected_episode_count: int | None = None) -> DatasetManifest:
    return DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_index_uri="file:///dataset/meta/episodes.jsonl",
        expected_episode_count=expected_episode_count,
    )


def test_dataset_task_stores_results_by_replacement() -> None:
    original = DatasetTask(make_manifest())

    updated = original.with_operator_result("check", {"success": True})

    assert original.operator_results == {}
    assert updated.dataset_id == original.manifest.dataset_id
    assert updated.operator_results == {"check": {"success": True}}


def test_dataset_task_plan_keeps_dataset_results() -> None:
    plan = DatasetTaskPlan(
        manifest=make_manifest(expected_episode_count=0),
        tasks=(),
        dataset_operator_results={"check": {"success": True}},
    )

    assert plan.dataset_operator_results == {"check": {"success": True}}


def test_dataset_results_must_be_json_compatible() -> None:
    with pytest.raises(ValueError, match="JSON-compatible"):
        DatasetTask(make_manifest(), {"check": {"bad": object()}})


def test_pre_read_and_post_read_tasks_share_deterministic_identity() -> None:
    first_ref = make_ref(1)
    second_ref = make_ref(2)
    ref_task = EpisodeRefTask((first_ref, second_ref))
    episode_task = EpisodeTask((Episode(first_ref), Episode(second_ref)))

    assert ref_task.task_id == episode_task.task_id
    assert ref_task.task_id == EpisodeRefTask((first_ref, second_ref)).task_id
    assert ref_task.task_id != EpisodeRefTask((second_ref, first_ref)).task_id


def test_episode_ref_task_copies_dataset_results_without_changing_identity() -> None:
    ref = make_ref(1)
    arm_joints: list[dict[str, str]] = []
    mapping: dict[str, object] = {
        "ee_pose": [],
        "gripper": [],
        "hands": [],
        "arm_joint": arm_joints,
        "head": {},
        "waist": {},
        "mobile_base": {},
        "mano": [],
        "others": [],
        "main_camera_extrinsics": {},
        "main_video_view": [],
        "wrist_video_view": [],
        "other_video_view": [],
    }
    results = {"dataset_semantic_parsing": mapping}

    task = EpisodeRefTask.from_refs((ref,), dataset_operator_results=results)
    arm_joints.append({"side": "right"})

    assert task.dataset_operator_results == {
        "dataset_semantic_parsing": {**mapping, "arm_joint": []}
    }
    assert task.dataset_operator_results["dataset_semantic_parsing"]["arm_joint"] == []
    assert task.task_id == EpisodeRefTask.from_refs((ref,)).task_id


def test_tasks_reject_empty_duplicate_or_cross_dataset_batches() -> None:
    episode = make_episode(1)

    with pytest.raises(DataInvariantError, match="at least one"):
        EpisodeTask(())
    with pytest.raises(DataInvariantError, match="duplicate"):
        EpisodeTask((episode, episode))

    first_ref = make_ref(1, dataset_uri="file:///dataset-a")
    second_ref = make_ref(2, dataset_uri="file:///dataset-b")
    with pytest.raises(DataInvariantError, match="exactly one source dataset"):
        EpisodeRefTask((first_ref, second_ref))
    with pytest.raises(DataInvariantError, match="exactly one source dataset"):
        EpisodeTask((Episode(first_ref), Episode(second_ref)))


def test_default_packing_is_stable_and_uses_one_hundred_episode_limit() -> None:
    assert DEFAULT_MAX_EPISODES_PER_TASK == 100
    refs = [make_ref(index) for index in reversed(range(101))]

    first = pack_episode_refs(refs)
    second = pack_episode_refs(reversed(refs))

    assert [len(task.episode_refs) for task in first] == [100, 1]
    assert [task.task_id for task in first] == [task.task_id for task in second]
    assert [ref.source_ref.source_order for ref in first[0].episode_refs] == list(range(100))


def test_missing_frame_count_is_allowed_when_frame_limit_is_unset() -> None:
    tasks = pack_episode_refs([make_ref(0), make_ref(1)])

    assert len(tasks) == 1
    assert [ref.frame_count for ref in tasks[0].episode_refs] == [None, None]


def test_frame_limit_requires_frame_count_for_every_episode() -> None:
    config = EpisodeTaskPackingConfig(max_frames_per_task=10)

    with pytest.raises(DataInvariantError, match="requires frame_count for every episode"):
        pack_episode_refs([make_ref(0, frame_count=5), make_ref(1)], config=config)


def test_episode_and_frame_limits_apply_together() -> None:
    refs = [make_ref(index, frame_count=frames) for index, frames in enumerate([4, 6, 7, 3])]
    config = EpisodeTaskPackingConfig(max_episodes_per_task=2, max_frames_per_task=10)

    tasks = pack_episode_refs(refs, config=config)

    assert [[ref.source_ref.source_order for ref in task.episode_refs] for task in tasks] == [
        [0, 1],
        [2, 3],
    ]


def test_episode_count_limit_applies_without_frame_metadata() -> None:
    refs = [make_ref(index) for index in range(5)]
    config = EpisodeTaskPackingConfig(max_episodes_per_task=2)

    tasks = pack_episode_refs(refs, config=config)

    assert [len(task.episode_refs) for task in tasks] == [2, 2, 1]


def test_streaming_packing_matches_ordered_materialized_packing() -> None:
    refs = [make_ref(index, frame_count=index + 1) for index in range(7)]
    config = EpisodeTaskPackingConfig(max_episodes_per_task=3, max_frames_per_task=9)

    streamed = tuple(iter_packed_episode_refs(iter(refs), config=config))

    assert streamed == pack_episode_refs(refs, config=config)


def test_streaming_packing_rejects_non_increasing_source_order() -> None:
    with pytest.raises(DataInvariantError, match="strictly ascending"):
        tuple(iter_packed_episode_refs([make_ref(1), make_ref(0)]))


def test_episode_larger_than_frame_limit_gets_a_standalone_task() -> None:
    refs = [make_ref(index, frame_count=frames) for index, frames in enumerate([4, 15, 3])]
    config = EpisodeTaskPackingConfig(max_frames_per_task=10)

    tasks = pack_episode_refs(refs, config=config)

    assert [[ref.source_ref.source_order for ref in task.episode_refs] for task in tasks] == [
        [0],
        [1],
        [2],
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_episodes_per_task", 0),
        ("max_episodes_per_task", True),
        ("max_frames_per_task", 0),
        ("max_frames_per_task", True),
    ],
)
def test_packing_limits_must_be_positive_integers(field: str, value: int) -> None:
    kwargs = {field: value}

    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        EpisodeTaskPackingConfig(**kwargs)
