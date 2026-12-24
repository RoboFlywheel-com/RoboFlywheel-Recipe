from dataclasses import dataclass, replace

from recipe.govern.pipeline.result_processing import ResultMemoryEstimator, estimate_result_memory


@dataclass(frozen=True)
class Result:
    task_id: str
    episode_uids: tuple[str, ...]
    payload: bytes = b""


def test_shared_payload_counts_raw_once_but_conversion_hint_per_occurrence() -> None:
    payload = b"x" * 10000
    estimator = ResultMemoryEstimator()
    measurement = estimator.measure((payload,) * 100)
    assert measurement.raw_bytes < len(payload) * 2
    assert measurement.encoded_hint_bytes > len(payload) * 100
    assert estimate_result_memory((payload,) * 100) == measurement.raw_bytes


def test_governance_scalar_fast_path_counts_every_shared_large_output() -> None:
    from recipe.common.core import DatasetManifest, EpisodeRef, SourceRef
    from recipe.common.core.aggregation import AggregateEpisodeRecord
    from recipe.common.core.models import EpisodeActivity, GovernanceOutcome
    from recipe.govern.governance import (
        GovernanceEpisodeState,
        GovernanceFileIdentity,
        GovernanceRow,
    )
    from recipe.govern.governance.descriptor import (
        GovernanceOutputDescriptor,
        GovernanceOutputSource,
        GovernanceOutputType,
        GovernanceSchemaDescriptor,
    )
    from recipe.govern.stages.writers.governance import GovernanceTaskResult

    manifest = DatasetManifest("lerobot_v21", "file:///large", "file:///large/episodes.jsonl")
    schema = GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0,
                "tag",
                GovernanceOutputSource.ATTRIBUTE,
                "tag",
                "large",
                GovernanceOutputType.STRING,
            ),
        )
    )
    identity = GovernanceFileIdentity(
        "large",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
        schema.digest,
    )
    payload = "x" * 131072
    rows = []
    for index in range(4):
        source = SourceRef("lerobot_v21", manifest.dataset_uri, str(index), index)
        rows.append(
            GovernanceRow.create(
                identity,
                episode_uid=EpisodeRef.from_source(source).episode_uid,
                source_ref=source,
                episode_state=GovernanceEpisodeState.ACTIVE,
                schema_descriptor=schema,
                output_values={"large": payload},
            )
        )
    result = GovernanceTaskResult(manifest.dataset_uri, "large-task", tuple(rows))
    measurement = ResultMemoryEstimator().measure(result)
    detections = "AQ==" * 65536
    with_detections = replace(
        result,
        frame_detections=tuple(
            (row.episode_uid, {"video_quality": {"black_frames": detections}}) for row in rows
        ),
    )
    detection_measurement = ResultMemoryEstimator().measure(with_detections)
    assert detection_measurement.raw_bytes > measurement.raw_bytes + len(detections)
    assert detection_measurement.encoded_hint_bytes > (
        measurement.encoded_hint_bytes + len(detections) * len(rows)
    )
    assert len(payload) < measurement.raw_bytes < len(payload) * 3
    assert measurement.encoded_hint_bytes > len(payload) * 4
    media_path = "nested/" + "x" * 1024**2 + "/video.mp4"
    source = replace(rows[-1].source_ref, media_refs=((media_path, "version", 1, None),))
    row = replace(rows[-1], source_ref=source)
    with_media = replace(result, rows=(*rows[:-1], row))
    media_measurement = ResultMemoryEstimator().measure(with_media)
    assert media_measurement.raw_bytes > measurement.raw_bytes + 1024**2
    # Frozen media metadata is retained but not copied into canonical lineage.
    assert media_measurement.encoded_hint_bytes == measurement.encoded_hint_bytes
    aggregates = tuple(
        AggregateEpisodeRecord(
            row.episode_uid,
            row.source_ref,
            EpisodeActivity.ACTIVE,
            GovernanceOutcome.PASSED,
            1,
            30.0,
            "whole episode",
            {"image": "camera", "state": "robot_state"},
            {},
        )
        for row in rows
    )
    aggregate_result = replace(result, aggregate_episodes=aggregates)
    estimator = ResultMemoryEstimator()
    regular = estimator.measure(aggregate_result)
    assert estimator._source_field_maps
    large_map = replace(aggregates[-1], source_to_episode_fields={"image": media_path})
    large_result = replace(aggregate_result, aggregate_episodes=(*aggregates[:-1], large_map))
    changed = estimator.measure(large_result)
    assert changed.raw_bytes > regular.raw_bytes + 1024**2 - 4096
    assert changed.encoded_hint_bytes > regular.encoded_hint_bytes + 5 * 1024**2
    assert all(
        len(value) < 64 * 1024
        for signature in estimator._source_field_maps
        for _, value in signature
    )
    assert estimator.measure(aggregate_result) == regular
