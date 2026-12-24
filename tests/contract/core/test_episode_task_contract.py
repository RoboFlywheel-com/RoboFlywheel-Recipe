import pytest

from recipe.common.core import (
    DataInvariantError,
    Episode,
    EpisodeRef,
    EpisodeRefTask,
    EpisodeTask,
    EpisodeTaskPackingConfig,
    SourceRef,
    pack_episode_refs,
)


def make_ref(index: int, *, dataset_uri: str = "file:///dataset") -> EpisodeRef:
    return EpisodeRef.from_source(
        SourceRef(
            format_name="lerobot_v21",
            dataset_uri=dataset_uri,
            episode_key=str(index),
            source_order=index,
        )
    )


def test_task_type_boundary_preserves_identity_across_payload_loading() -> None:
    refs = (make_ref(0), make_ref(1))
    pre_read = EpisodeRefTask(refs)
    post_read = EpisodeTask(tuple(Episode(ref) for ref in refs))

    assert pre_read.episode_refs == refs
    assert post_read.episodes[0].ref is refs[0]
    assert pre_read.task_id == post_read.task_id


def test_reference_packing_is_deterministic_and_never_crosses_datasets() -> None:
    refs = [make_ref(index) for index in reversed(range(5))]
    config = EpisodeTaskPackingConfig(max_episodes_per_task=2)

    first = pack_episode_refs(refs, config=config)
    second = pack_episode_refs(reversed(refs), config=config)

    assert [task.task_id for task in first] == [task.task_id for task in second]
    assert [[ref.source_ref.source_order for ref in task.episode_refs] for task in first] == [
        [0, 1],
        [2, 3],
        [4],
    ]

    with pytest.raises(DataInvariantError, match="exactly one source dataset"):
        pack_episode_refs([make_ref(0), make_ref(1, dataset_uri="file:///other")])
