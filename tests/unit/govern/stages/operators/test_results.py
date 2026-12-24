import base64
import hashlib

import pytest

from recipe.common.core import Episode, EpisodeRef, SourceRef
from recipe.common.core import operator as operator_base


def _episode() -> Episode:
    source_ref = SourceRef(
        format_name="lerobot_v21",
        dataset_uri="file:///dataset",
        episode_key="0",
        source_order=0,
    )
    return Episode(EpisodeRef.from_source(source_ref))


def test_store_operator_result_overwrites_the_same_operator_without_accumulating() -> None:
    episode = _episode()

    operator_base.store_operator_result(episode, "video_quality", {"score": 0.25})
    operator_base.store_operator_result(episode, "video_quality", {"score": 0.75})

    assert episode.metadata["operator_results"] == {"video_quality": {"score": 0.75}}


def test_store_operator_result_rejects_non_json_values() -> None:
    with pytest.raises(ValueError, match="JSON-serializable"):
        operator_base.store_operator_result(_episode(), "video_quality", {"bad": object()})


def test_store_operator_artifact_overwrites_the_same_operator_without_accumulating() -> None:
    episode = _episode()

    operator_base.store_operator_artifact(episode, "test_operator", {"frames": ["a"]})
    operator_base.store_operator_artifact(episode, "test_operator", {"frames": ["b"]})

    assert episode.metadata["operator_artifacts"] == {"test_operator": {"frames": ["b"]}}


def test_store_operator_artifact_rejects_non_json_values() -> None:
    with pytest.raises(ValueError, match="JSON-serializable"):
        operator_base.store_operator_artifact(_episode(), "test_operator", {"bad": object()})


def test_operator_file_record_round_trips_and_rejects_tampering() -> None:
    record = operator_base.encode_operator_file("camera_poses.npz", b"pose-bytes")

    assert operator_base.decode_operator_file(record) == b"pose-bytes"
    assert record["size_bytes"] == 10
    assert record["sha256"] == hashlib.sha256(b"pose-bytes").hexdigest()

    nested = operator_base.encode_operator_file("native/pose/sequence.npz", b"native-pose")
    assert operator_base.decode_operator_file(nested) == b"native-pose"
    for name in ("../pose.npz", "nested/../pose.npz", "nested//pose.npz", "/pose.npz", ""):
        with pytest.raises(ValueError, match="file name"):
            operator_base.encode_operator_file(name, b"x")

    invalid_base64 = dict(record, content_base64="not base64")
    with pytest.raises(ValueError, match="base64"):
        operator_base.decode_operator_file(invalid_base64)

    wrong_size = dict(record, size_bytes=11)
    with pytest.raises(ValueError, match="identity"):
        operator_base.decode_operator_file(wrong_size)

    altered = dict(record, content_base64=base64.b64encode(b"other").decode("ascii"))
    with pytest.raises(ValueError, match="identity"):
        operator_base.decode_operator_file(altered)
