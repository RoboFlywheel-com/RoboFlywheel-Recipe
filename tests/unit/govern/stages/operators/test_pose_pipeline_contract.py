from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
from tests.lerobot_test_data import write_lerobot_dataset

from recipe.common.media._artifacts import export_operator_files, read_operator_file
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.governance import (
    CatalogQueryProfile,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernancePublisher,
    GovernanceSchemaDescriptor,
    read_governance_parquet,
)
from recipe.govern.stages.operators import DynHamerHandPoseOperator, VipeCameraPoseOperator
from recipe.govern.stages.operators import dynhamer_hand_pose as worker
from recipe.govern.stages.operators import vipe_camera_pose as vipe
from recipe.govern.stages.readers import LeRobotReader
from recipe.govern.stages.writers import GovernanceSidecarWriter


@pytest.mark.usefixtures("stub_mano_model")
def test_pose_pipeline_keeps_source_and_exports_durable_native_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only external GPU outputs are synthetic; media, parsing and storage run for real."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required")
    source = tmp_path / "source"
    stream_key = "observation.images.ego"
    write_lerobot_dataset(source, episode_count=1, frames_per_episode=6, video_key=stream_key)
    reader = LeRobotReader(
        [source],
        semantic_map={"action": "action", "observation.state": "state", stream_key: "ego"},
    )
    plans = reader.build_task_plans()
    task = reader.read_episode_task(plans[0].tasks[0])
    episode = task.episodes[0]
    episode.metadata["task_description"] = "pick up the cup"
    original_fields = deepcopy(episode.fields)
    original_ref = episode.ref
    original_media_ref = episode.media[stream_key].source_ref
    source_parquet = source / "data/chunk-000/episode_000000.parquet"
    parquet_bytes = source_parquet.read_bytes()
    source_video = source / f"videos/chunk-000/{stream_key}/episode_000000.mp4"
    video_bytes = source_video.read_bytes()
    store = PosixArtifactStore(
        tmp_path / "artifacts",
        scope=StorageScope.CLUSTER_SHARED,
        create=True,
    )
    temporary_paths: list[Path] = []

    def camera_gpu(
        video: Path,
        fps: float,
        max_seconds: float | None,
        max_edge: int | None,
        work: Path,
    ) -> dict[str, Any]:
        temporary_paths.append(work)
        prepared = work / "prepared.mp4"
        vipe._prepare_video(video, prepared, fps, max_seconds, max_edge)
        images = work / "images"
        images.mkdir()
        vipe._extract_frames(prepared, images)
        native = work / "native"
        (native / "pose").mkdir(parents=True)
        (native / "intrinsics").mkdir()
        count = vipe._video_metadata(prepared)["expected_frame_count"]
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, 0, 3] = np.arange(count)
        np.savez(native / "pose/input.npz", data=poses, inds=np.arange(count))
        np.savez(
            native / "intrinsics/input.npz",
            data=np.tile([20, 20, 8, 8], (count, 1)),
            inds=np.arange(count),
        )
        (native / "intrinsics/input_camera.txt").write_text(
            "".join(f"{index}: PINHOLE\n" for index in range(count))
        )
        return vipe._finish_result(
            work,
            native,
            prepared,
            None,
            fps,
            False,
            False,
            {"upstream": "nv-tlabs/vipe", "version": "gpu-fixture"},
        )

    camera_operator = VipeCameraPoseOperator(
        streams=[stream_key],
        artifact_store_factory=lambda: store,
        _backend_factory=lambda *args: camera_gpu,
    )
    camera_operator.setup_on_node()
    camera_operator.setup()
    camera_operator.process(task)
    camera_result = episode.metadata["operator_results"]["vipe_camera_pose"]
    assert camera_result["success"] is True, camera_result
    camera_artifact = episode.metadata["operator_artifacts"]["vipe_camera_pose"]
    camera_stream = camera_artifact["streams"][0]
    assert episode.metadata["fps"] == 30
    assert camera_stream["fps"] == 24
    camera_records = {record["name"]: record for record in camera_artifact["files"]}
    prepared_bytes = read_operator_file(camera_records[camera_stream["prepared_video"]], store)
    with np.load(
        io.BytesIO(read_operator_file(camera_records[camera_stream["pose_file"]], store))
    ) as camera:
        expected_c2w = camera["c2w"].copy()

    repository = tmp_path / "repository"
    (repository / "dyn-hamr").mkdir(parents=True)
    (repository / "dyn-hamr/run_opt.py").write_text("# external GPU entrypoint\n")
    hamer_entry = repository / "third-party/hamer/run.py"
    hamer_entry.parent.mkdir(parents=True)
    hamer_entry.write_text("# original HaMeR entrypoint\n")
    monkeypatch.setattr(worker, "_adapt_hamer_entry", lambda _path: "# test SAM3 entry\n")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    sam3_checkpoint = tmp_path.resolve() / "sam3.pt"
    original_run = subprocess.run

    def hand_gpu(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "--public-script" not in command:
            return original_run(command, **kwargs)
        config = dict(item.lstrip("+").split("=", 1) for item in command if "=" in item)
        assert config["fps"] == "24"
        assert kwargs["env"]["RECIPE_HAMER_SAM3_CHECKPOINT"] == str(sam3_checkpoint)
        assert kwargs["env"]["RECIPE_HAMER_SAM3_THRESHOLD"] == "0.7"
        assert Path(config["data.src_path"]).read_bytes() == prepared_bytes
        camera_path = (
            Path(config["data.root"])
            / "dynhamr/cameras"
            / episode.episode_uid
            / "shot-0/cameras.npz"
        )
        with np.load(camera_path) as camera:
            np.testing.assert_allclose(camera["w2c"], np.linalg.inv(expected_c2w))
            w2c = camera["w2c"][1:3]
        output = Path(config["hydra.run.dir"])
        (output / "smooth_fit").mkdir(parents=True)
        np.savez(
            output / "smooth_fit/seq_000100_world_results.npz",
            trans=np.array([[[1, 2, 3], [2, 3, 4]]], dtype=np.float32),
            root_orient=np.zeros((1, 2, 3)),
            pose_body=np.zeros((1, 2, 45)),
            betas=np.zeros((1, 10)),
            is_right=np.ones((1, 2)),
            cam_R=w2c[:, :3, :3],
            cam_t=w2c[:, :3, 3],
            intrins=np.tile([20, 20, 8, 8], (2, 1)),
        )
        (output / "track_info.json").write_text(
            json.dumps(
                {
                    "meta": {"seq_interval": [1, 3], "data_interval": [0, len(expected_c2w)]},
                    "tracks": {
                        "0": {
                            "index": 0,
                            "vis_mask": [1 <= index < 3 for index in range(len(expected_c2w))],
                        }
                    },
                }
            )
        )
        kwargs["stdout"].write("GPU fixture complete\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", hand_gpu)

    def hand_worker(
        video: Path,
        camera_path: Path | None,
        sequence_id: str,
        fps: float,
        camera_backend: str,
        track_ids: object,
        static_camera: bool,
        run_prior: bool,
        result_phase: str,
        hydra_overrides: object,
        intrinsics_path: Path | None,
        prior_config_path: Path | None,
        description: str,
        output_dir: Path,
    ) -> dict[str, Any]:
        temporary_paths.append(output_dir.parent)
        result = worker.run_worker(
            argparse.Namespace(
                video=video,
                camera_path=camera_path,
                sequence_id=sequence_id,
                fps=fps,
                repository_root=repository,
                checkpoint_root=checkpoints,
                sam3_checkpoint=sam3_checkpoint,
                detection_confidence_threshold=hands_operator.detection_confidence_threshold,
                camera_backend=camera_backend,
                track_ids=track_ids,
                static_camera=static_camera,
                run_prior=run_prior,
                result_phase=result_phase,
                hydra_override=hydra_overrides,
                intrinsics_path=intrinsics_path,
                prior_config_path=prior_config_path,
                description=description,
                work_dir=output_dir,
            )
        )
        result["output_files"] = {
            name: Path(path) for name, path in result.pop("output_file_paths").items()
        }
        return result

    hands_operator = DynHamerHandPoseOperator(
        repository_root=str(repository),
        checkpoint_root=str(checkpoints),
        python_executable=sys.executable,
        stream=stream_key,
        fps=None,
        run_prior=False,
        artifact_store_factory=lambda: store,
        _backend_factory=lambda *args: hand_worker,
    )
    hands_operator.setup_on_node()
    hands_operator.setup()
    hands_operator.process(task)
    hands_result = episode.metadata["operator_results"]["dynhamer_hand_pose"]
    assert hands_result["success"] is True, hands_result
    assert hands_result["num_frames"] == 2
    assert hands_result["hands_present"] == ["right"]
    assert all(not path.exists() for path in temporary_paths)
    assert episode.ref == original_ref
    assert episode.media[stream_key].source_ref == original_media_ref
    for name, values in original_fields.items():
        np.testing.assert_array_equal(episode.fields[name], values)
    assert source_parquet.read_bytes() == parquet_bytes
    assert source_video.read_bytes() == video_bytes

    outputs = (
        (
            0,
            "vipe_camera_pose",
            GovernanceOutputSource.SCORE,
            "vipe_pose_coverage_score",
            GovernanceOutputType.FLOAT64,
        ),
        (
            0,
            "vipe_camera_pose",
            GovernanceOutputSource.TAG,
            "vipe_pose_evaluated",
            GovernanceOutputType.BOOL,
        ),
        (
            0,
            "vipe_camera_pose",
            GovernanceOutputSource.TAG,
            "vipe_pose_available",
            GovernanceOutputType.BOOL,
        ),
        (
            0,
            "vipe_camera_pose",
            GovernanceOutputSource.ATTRIBUTE,
            "vipe_pose_stream_count",
            GovernanceOutputType.INT64,
        ),
        (
            1,
            "dynhamer_hand_pose",
            GovernanceOutputSource.TAG,
            "hand_pose_evaluated",
            GovernanceOutputType.BOOL,
        ),
        (
            1,
            "dynhamer_hand_pose",
            GovernanceOutputSource.TAG,
            "hand_pose_available",
            GovernanceOutputType.BOOL,
        ),
        (
            1,
            "dynhamer_hand_pose",
            GovernanceOutputSource.TAG,
            "right_hand_present",
            GovernanceOutputType.BOOL,
        ),
        (
            1,
            "dynhamer_hand_pose",
            GovernanceOutputSource.ATTRIBUTE,
            "hand_pose_frame_count",
            GovernanceOutputType.INT64,
        ),
        (
            1,
            "dynhamer_hand_pose",
            GovernanceOutputSource.ATTRIBUTE,
            "hand_pose_hand_count",
            GovernanceOutputType.INT64,
        ),
    )
    schema = GovernanceSchemaDescriptor(
        tuple(
            GovernanceOutputDescriptor(index, stage, source, key, key, value_type)
            for index, stage, source, key, value_type in outputs
        )
    )
    governance = GovernanceSidecarWriter()
    governance.prepare(
        plans,
        run_id="pose-chain",
        governance_plan_fingerprint="c" * 64,
        governance_schema=schema,
        catalog_query_profile=CatalogQueryProfile(schema),
    )
    result = governance.process(task)
    assert len(result.rows[0].artifact_refs) == 2
    publisher = GovernancePublisher(
        StoreSet({"source": PosixArtifactStore(source, scope=StorageScope.CLUSTER_SHARED)}),
        scratch_root=tmp_path / "scratch",
    )
    publication = governance.finalize((result,), publisher=publisher).datasets[0]
    assert publication.published
    assert publication.artifact_ref is not None
    governance_path = Path(unquote(urlsplit(publication.artifact_ref.location.uri).path))
    _, persisted_rows = read_governance_parquet(governance_path)
    assert persisted_rows[0].artifact_refs == result.rows[0].artifact_refs
    for ref in persisted_rows[0].artifact_refs:
        manifest = json.loads(
            read_operator_file(
                {"name": "manifest.json", "artifact_ref": ref.to_dict()},
                store,
            )
        )
        assert manifest["episode_uid"] == original_ref.episode_uid
        assert manifest["source_ref"] == episode.source_ref.to_dict()
        assert manifest["result"]["success"] is True
        assert all("artifact_ref" in record for record in manifest["files"])
        export_operator_files(
            manifest["files"], tmp_path / "export" / manifest["operator_name"], store
        )

    assert not (tmp_path / "export/dynhamer_hand_pose/lerobot").exists()
