from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.operator import store_operator_artifact, store_operator_result
from recipe.common.storage import ArtifactRef, OssArtifactStore, PosixArtifactStore, StorageScope
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceSidecarWriter


@pytest.mark.parametrize("remote", [False, True])
def test_operator_files_survive_worker_cleanup_and_export_with_native_paths(
    tmp_path: Path, remote: bool
) -> None:
    from recipe.common.media._artifacts import (
        export_operator_files,
        materialize_operator_file,
        publish_operator_files,
        read_operator_file,
    )

    store = (
        OssArtifactStore("oss://pose-tests/artifacts", transport=FakeOssTransport())
        if remote
        else PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    )
    source = tmp_path / "temporary.npz"
    source.write_bytes(b"public-native-result")
    records = publish_operator_files({"pose/sequence.npz": source}, store)
    replay = publish_operator_files({"pose/sequence.npz": source}, store)
    assert records == replay
    source.unlink()
    assert "content_base64" not in records[0]
    assert read_operator_file(records[0], store) == b"public-native-result"
    with materialize_operator_file(records[0], store) as path:
        assert path.read_bytes() == b"public-native-result"
    export_operator_files(records, tmp_path / "export", store)
    assert (tmp_path / "export/pose/sequence.npz").read_bytes() == b"public-native-result"


@pytest.mark.parametrize("name", ["../escape", "/abs", "a/../../escape", "a//b", "a/./b", "a\\b"])
def test_operator_artifact_paths_reject_traversal(tmp_path: Path, name: str) -> None:
    from recipe.common.media._artifacts import publish_operator_files

    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    with pytest.raises(ValueError):
        publish_operator_files({name: b"x"}, store)


def test_operator_artifact_inline_compatibility_has_bounded_total_size(tmp_path: Path) -> None:
    from recipe.common.media._artifacts import publish_operator_files

    large = tmp_path / "large.mp4"
    with large.open("wb") as stream:
        stream.truncate(9 * 1024 * 1024)
    with pytest.raises(ValueError, match="artifact_store"):
        publish_operator_files({"video.mp4": large}, None)


def test_artifact_materialization_checks_bytes_not_only_provider_metadata(tmp_path: Path) -> None:
    from recipe.common.media._artifacts import publish_operator_files, read_operator_file

    transport = FakeOssTransport()
    store = OssArtifactStore("oss://pose-tests/artifacts", transport=transport)
    record = publish_operator_files({"pose.npz": b"valid"}, store)[0]
    raw_ref = record["artifact_ref"]
    assert isinstance(raw_ref, dict)
    ref = ArtifactRef.from_dict(raw_ref)
    parsed = urlsplit(ref.location.uri)
    transport.corrupt(
        parsed.netloc, unquote(parsed.path.lstrip("/")), b"wrong", preserve_metadata=True
    )
    with pytest.raises(ValueError, match="identity"):
        read_operator_file(record, store)


def test_governance_writer_preserves_pose_manifest_references(tmp_path: Path) -> None:
    from recipe.common.media._artifacts import publish_operator_files, read_operator_file

    source = tmp_path / "source"
    write_lerobot_dataset(source)
    reader = LeRobotReader([source], max_episodes_per_task=1)
    plans = reader.build_task_plans()
    task = reader.read_episode_task(plans[0].tasks[0])
    episode = task.episodes[0]
    store = PosixArtifactStore(
        tmp_path / "artifacts", scope=StorageScope.CLUSTER_SHARED, create=True
    )
    files = publish_operator_files({"lerobot/meta/info.json": b"{}"}, store)
    store_operator_result(episode, "dynhamer_hand_pose", {"success": True, "num_frames": 2})
    store_operator_artifact(episode, "dynhamer_hand_pose", {"files": files}, artifact_store=store)
    episode.record_passed("dynhamer_hand_pose")
    writer = GovernanceSidecarWriter()
    writer.prepare(plans, run_id="poses", governance_plan_fingerprint="a" * 64)
    row = writer.process(task).rows[0]
    assert len(row.artifact_refs) == 1
    manifest = json.loads(
        read_operator_file(
            {"name": "manifest.json", "artifact_ref": row.artifact_refs[0].to_dict()}, store
        )
    )
    assert manifest["operator_name"] == "dynhamer_hand_pose"
    assert manifest["episode_uid"] == episode.episode_uid
    assert manifest["source_ref"] == episode.source_ref.to_dict()
    assert manifest["result"] == {"success": True, "num_frames": 2}
    assert manifest["files"] == files


def test_export_refuses_to_follow_output_symlinks(tmp_path: Path) -> None:
    from recipe.common.media._artifacts import (
        export_operator_files,
        publish_operator_files,
    )

    output = tmp_path / "output"
    output.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (output / "pose").symlink_to(elsewhere, target_is_directory=True)
    records = publish_operator_files({"pose/result.npz": b"data"}, None)
    with pytest.raises(ValueError, match="symlink"):
        export_operator_files(records, output, None)
    assert not (elsewhere / "result.npz").exists()


def test_input_file_materialization_routes_oss_and_local_without_cloud_special_cases(
    tmp_path: Path,
) -> None:
    from recipe.common.media._artifacts import (
        materialize_input_file,
        publish_operator_files,
    )
    from recipe.common.storage import StoreSet

    store = OssArtifactStore("oss://pose-tests/inputs", transport=FakeOssTransport())
    record = publish_operator_files({"intrinsics.txt": b"100 100 32 32"}, store)[0]
    raw_ref = record["artifact_ref"]
    assert isinstance(raw_ref, dict)
    uri = ArtifactRef.from_dict(raw_ref).location.uri
    with materialize_input_file(uri, StoreSet({"inputs": store})) as local:
        assert local.read_bytes() == b"100 100 32 32"
    assert not local.exists()
    local_source = tmp_path / "camera.txt"
    local_source.write_bytes(b"camera")
    with materialize_input_file(str(local_source), None) as local:
        assert local == local_source
    assert local_source.exists()
    with (
        pytest.raises(ValueError, match="source_stores_factory"),
        materialize_input_file(uri, None),
    ):
        pass
