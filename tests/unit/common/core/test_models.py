import pytest

from recipe.common.core import (
    DATASET_MANIFEST_SCHEMA_VERSION,
    DatasetManifest,
    Episode,
    EpisodeActivity,
    EpisodeMedia,
    EpisodeRef,
    EpisodeStateError,
    GovernanceAttribute,
    GovernanceOutcome,
    MaterializationRef,
    MediaMaterializationTier,
    SourceRef,
)
from recipe.common.storage import (
    ArtifactIdentity,
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)


def test_dataset_manifest_identity_is_stable_while_enumeration_count_is_enriched() -> None:
    discovered = DatasetManifest(
        format_name="lerobot_v21",
        dataset_uri="file:///datasets/pick-place",
        episode_index_uri="file:///datasets/pick-place/meta/episodes.jsonl",
    )
    enumerated = DatasetManifest(
        format_name=discovered.format_name,
        dataset_uri=discovered.dataset_uri,
        episode_index_uri=discovered.episode_index_uri,
        expected_episode_count=12,
    )

    assert discovered.expected_episode_count is None
    assert discovered.schema_version == DATASET_MANIFEST_SCHEMA_VERSION
    assert enumerated.expected_episode_count == 12
    assert discovered.dataset_id == enumerated.dataset_id
    assert enumerated.to_json() == enumerated.to_json()
    assert enumerated.to_dict()["expected_episode_count"] == 12


@pytest.mark.parametrize("value", [-1, True])
def test_dataset_manifest_rejects_invalid_episode_counts(value: int) -> None:
    with pytest.raises(ValueError, match="expected_episode_count"):
        DatasetManifest(
            format_name="lerobot_v21",
            dataset_uri="file:///datasets/pick-place",
            episode_index_uri="file:///datasets/pick-place/meta/episodes.jsonl",
            expected_episode_count=value,
        )


def make_source_ref() -> SourceRef:
    return SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///datasets/pick-place",
        episode_key="7",
        source_order=7,
        data_path="data/chunk-000/episode_000007.parquet",
    )


def test_source_ref_serialization_and_fingerprint_are_stable() -> None:
    first = make_source_ref()
    second = make_source_ref()

    assert first.to_json() == second.to_json()
    assert first.fingerprint == second.fingerprint


def test_frozen_source_versions_do_not_change_public_episode_lineage() -> None:
    original = make_source_ref()
    frozen = SourceRef(
        format_name=original.format_name,
        dataset_uri=original.dataset_uri,
        episode_key=original.episode_key,
        source_order=original.source_order,
        data_path=original.data_path,
        data_version="v1",
        data_size_bytes=10,
        media_refs=(("videos/episode_000007.mp4", "media-v1", 20, None),),
    )

    assert frozen.to_dict() == original.to_dict()
    assert (
        EpisodeRef.from_source(frozen).episode_uid == EpisodeRef.from_source(original).episode_uid
    )
    assert frozen.to_plan_dict()["data_version"] == "v1"
    assert frozen.to_plan_dict()["media_refs"]


@pytest.mark.parametrize(
    ("frozen", "message"),
    [
        ({"data_sha256": "bad"}, "data_sha256"),
        ({"data_size_bytes": True}, "data_size_bytes"),
        ({"media_refs": (("../outside.mp4", "v1", 1, None),)}, "media path"),
        ({"media_refs": (("videos/episode.mp4", "v1", 1, "bad"),)}, "media sha256"),
    ],
)
def test_frozen_source_identity_rejects_invalid_plan_metadata(
    frozen: dict[str, object], message: str
) -> None:
    original = make_source_ref()
    with pytest.raises(ValueError, match=message):
        SourceRef(
            format_name=original.format_name,
            dataset_uri=original.dataset_uri,
            episode_key=original.episode_key,
            source_order=original.source_order,
            data_path=original.data_path,
            **frozen,
        )


def test_episode_uid_is_derived_from_source_ref() -> None:
    first = EpisodeRef.from_source(make_source_ref(), frame_count=12)
    second = EpisodeRef.from_source(make_source_ref(), frame_count=12)

    assert first.episode_uid == second.episode_uid
    assert first.episode_uid.startswith("ep_")


def test_filtering_is_distinct_from_failure_and_is_irreversible() -> None:
    filtered = Episode(EpisodeRef.from_source(make_source_ref()))
    filtered.mark_filtered("quality_gate", "too short")
    filtered.record_skipped("downstream", "episode is inactive")

    failed = Episode(EpisodeRef.from_source(make_source_ref()))
    failed.mark_failed("decoder", "invalid media")

    assert filtered.activity is EpisodeActivity.INACTIVE
    assert [record.outcome for record in filtered.governance] == [
        GovernanceOutcome.FILTERED,
        GovernanceOutcome.SKIPPED,
    ]
    assert filtered.terminal_outcome is GovernanceOutcome.FILTERED
    assert failed.governance[-1].outcome is GovernanceOutcome.FAILED
    assert failed.terminal_outcome is GovernanceOutcome.FAILED

    with pytest.raises(EpisodeStateError, match="is inactive"):
        filtered.record_passed("downstream")


def test_episode_structured_tags_and_scores_reject_ambiguous_values() -> None:
    episode = Episode(EpisodeRef.from_source(make_source_ref()))

    episode.add_tag("reviewed")
    episode.add_tag("reviewed")
    episode.record_score("quality", 0.5, stage_name="quality_gate")

    assert episode.tags == {"reviewed"}
    assert episode.scores[0].value == 0.5
    with pytest.raises(ValueError, match="duplicate Episode score identity"):
        episode.record_score("quality", 0.75, stage_name="quality_gate")
    with pytest.raises(ValueError, match="finite number"):
        episode.record_score("bad", float("nan"), stage_name="quality_gate")


def test_episode_typed_governance_attributes_reject_duplicate_identities() -> None:
    episode = Episode(EpisodeRef.from_source(make_source_ref()))

    episode.record_attribute("quality_scope", "dataset", stage_name="quality_gate")
    episode.record_attribute("frame_count", 12, stage_name="quality_gate")

    assert episode.attributes == [
        GovernanceAttribute("quality_scope", "dataset", "quality_gate"),
        GovernanceAttribute("frame_count", 12, "quality_gate"),
    ]
    with pytest.raises(ValueError, match="duplicate Episode attribute identity"):
        episode.record_attribute("frame_count", 13, stage_name="quality_gate")
    with pytest.raises(ValueError, match="finite float"):
        episode.record_attribute("bad", float("nan"), stage_name="quality_gate")
    with pytest.raises(ValueError, match="fit int64"):
        episode.record_attribute("bad", 1 << 63, stage_name="quality_gate")


def make_media_source_ref() -> ArtifactRef:
    return ArtifactRef(
        location=StorageLocation(
            uri="oss://dataset-bucket/videos/episode_000007.mp4",
            backend=StorageBackend.OBJECT,
            scope=StorageScope.SERVICE_SHARED,
            role=StorageRole.ARTIFACT,
        ),
        kind="media",
        size_bytes=4,
        state=ArtifactState.PRESENT_UNVERIFIED,
        version="etag-1",
    )


def test_episode_media_tracks_source_and_replaces_one_residency_association() -> None:
    source_ref = make_media_source_ref()
    first = MaterializationRef(
        tier=MediaMaterializationTier.LOCAL_FILE,
        store_id="worker-cache",
        locator="ab/cd/first.mp4",
        identity=ArtifactIdentity(size_bytes=4, sha256="a" * 64),
        node_id="node-a",
    )
    replacement = MaterializationRef(
        tier=MediaMaterializationTier.LOCAL_FILE,
        store_id="worker-cache",
        locator="ab/cd/replacement.mp4",
        identity=ArtifactIdentity(size_bytes=4, sha256="b" * 64),
        node_id="node-a",
    )

    media = EpisodeMedia(source_ref=source_ref).with_materialization(first)
    media = media.with_materialization(replacement)
    episode = Episode(
        EpisodeRef.from_source(make_source_ref()),
        media={"observation.images.left_wrist": media},
    )

    assert episode.media["observation.images.left_wrist"].source_ref is source_ref
    assert episode.media["observation.images.left_wrist"].materializations == (replacement,)


def test_local_materialization_requires_node_identity() -> None:
    with pytest.raises(ValueError, match="require node_id"):
        MaterializationRef(
            tier=MediaMaterializationTier.LOCAL_FILE,
            store_id="worker-cache",
            locator="ab/cd/video.mp4",
            identity=ArtifactIdentity(size_bytes=4, sha256="a" * 64),
        )


@pytest.mark.parametrize("indices", [(-1,), (True,), (1, 1), [1]])
def test_episode_ref_rejects_invalid_task_indices(indices: object) -> None:
    with pytest.raises(ValueError, match="task_indices"):
        EpisodeRef.from_source(make_source_ref(), task_indices=indices)  # type: ignore[arg-type]


def test_task_indices_do_not_change_episode_or_task_identity() -> None:
    from recipe.common.core.tasks import EpisodeRefTask

    original = EpisodeRef.from_source(make_source_ref(), task_names=("test",))
    indexed = EpisodeRef.from_source(make_source_ref(), task_names=("test",), task_indices=(14,))
    assert original.episode_uid == indexed.episode_uid
    assert (
        EpisodeRefTask.from_refs((original,)).task_id
        == EpisodeRefTask.from_refs((indexed,)).task_id
    )
