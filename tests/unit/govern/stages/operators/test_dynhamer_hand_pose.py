from __future__ import annotations

import io
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from recipe.common.core import (
    Episode,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    GovernanceOutcome,
    SourceRef,
)
from recipe.common.core.errors import ContractError
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages.operators import (
    DynHamerHandPoseOperator,
    decode_operator_file,
    encode_operator_file,
)


@pytest.mark.parametrize(
    "optional",
    [
        (),
        ("keypoints_video_file",),
        ("mano_raw_200d_file",),
        ("mano_smoothed_200d_file",),
        ("mano_visualization_video_file",),
        ("mano_visualization_report_file",),
        (
            "keypoints_video_file",
            "mano_raw_200d_file",
            "mano_smoothed_200d_file",
            "mano_visualization_video_file",
            "mano_visualization_report_file",
        ),
    ],
)
def test_dynhamer_accepts_known_optional_outputs_with_published_files(
    optional: tuple[str, ...],
) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _validate_dynhamer_result

    outputs = {
        "result_file": "world.npz",
        "track_info_file": "tracks.json",
        "model_data_prefix": "data",
    }
    files = {"world.npz": b"world", "tracks.json": b"tracks"}
    for name in optional:
        outputs[name] = f"optional/{name}"
        files[outputs[name]] = b"optional artifact"
    _validate_dynhamer_result(
        {"num_frames": 2, "hands": {}, "outputs": outputs, "output_files": files}
    )


@pytest.mark.parametrize(
    "fault", ["unknown", "missing_required", "missing_optional", "empty", "type"]
)
def test_dynhamer_rejects_invalid_optional_output_descriptors(fault: str) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _validate_dynhamer_result

    outputs: dict[str, Any] = {
        "result_file": "world.npz",
        "track_info_file": "tracks.json",
        "model_data_prefix": "data",
        "keypoints_video_file": "overlay.mp4",
    }
    files = {"world.npz": b"world", "tracks.json": b"tracks", "overlay.mp4": b"overlay"}
    if fault == "unknown":
        outputs["unexpected"] = "world.npz"
    elif fault == "missing_required":
        del outputs["track_info_file"]
    elif fault == "missing_optional":
        del files["overlay.mp4"]
    else:
        outputs["keypoints_video_file"] = "" if fault == "empty" else 42
    with pytest.raises(ValueError, match="descriptor|missing file"):
        _validate_dynhamer_result(
            {"num_frames": 2, "hands": {}, "outputs": outputs, "output_files": files}
        )


def _pose_record() -> dict[str, object]:
    payload = io.BytesIO()
    c2w = np.array([np.eye(4), np.eye(4)], dtype=np.float32)
    c2w[1, 0, 3] = 1
    np.savez_compressed(
        payload,
        frame_indices=np.array([0, 1]),
        intrins=np.array([[100, 101, 50, 40], [100, 101, 50, 40]]),
        c2w=c2w,
        height=np.int64(480),
        width=np.int64(640),
    )
    return encode_operator_file("camera_poses_observation_images_ego.npz", payload.getvalue())


def _episode(video_path: Path, *, with_vipe: bool = True) -> Episode:
    stat = video_path.stat()
    episode = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=video_path.parent.as_uri(),
                episode_key="0",
                source_order=0,
            )
        ),
        metadata={
            "fps": 30,
            "task_description": "pick up the cup",
            "dataset_operator_results": {
                "dataset_semantic_parsing": {
                    "main_video_view": [
                        {"key_name": "observation.images.ego", "type": "image", "distort": "common"}
                    ]
                }
            },
        },
    )
    episode.media["observation.images.ego"] = EpisodeMedia(
        source_ref=ArtifactRef(
            location=StorageLocation(
                uri=video_path.as_uri(),
                backend=StorageBackend.POSIX,
                scope=StorageScope.NODE_LOCAL,
                role=StorageRole.ARTIFACT,
            ),
            kind="media",
            size_bytes=stat.st_size,
            state=ArtifactState.PRESENT_UNVERIFIED,
            version="test",
        )
    )
    if with_vipe:
        episode.metadata["operator_artifacts"] = {
            "vipe_camera_pose": {
                "streams": [
                    {
                        "stream": "observation.images.ego",
                        "pose_file": "camera_poses_observation_images_ego.npz",
                        "prepared_video": "prepared.mp4",
                        "camera_type": "pinhole",
                        "fps": 30.0,
                        "expected_frame_count": 2,
                        "source_ref": episode.media["observation.images.ego"].source_ref.to_dict(),
                    }
                ],
                "files": [_pose_record(), encode_operator_file("prepared.mp4", b"prepared video")],
            }
        }
    return episode


@pytest.mark.parametrize(
    "producer",
    [
        "vipe_camera_pose",
        "pipeline.1.vipe_camera_pose",
        "govern.gpu_pose/pipeline.1.vipe_camera_pose",
    ],
)
def test_vipe_artifact_resolves_bound_recipe_stage_names(tmp_path: Path, producer: str) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _vipe_stream

    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    episode = _episode(video)
    artifacts = episode.metadata["operator_artifacts"]
    artifact = artifacts.pop("vipe_camera_pose")
    artifacts[producer] = artifact

    stream, files = _vipe_stream(episode, "observation.images.ego")

    assert stream["source_ref"] == episode.media["observation.images.ego"].source_ref.to_dict()
    assert files == artifact["files"]


def test_vipe_artifact_rejects_ambiguous_producers(tmp_path: Path) -> None:
    from recipe.common.core.errors import DataInvariantError
    from recipe.govern.stages.operators.dynhamer_hand_pose import _vipe_stream

    video = tmp_path / "source.mp4"
    video.write_bytes(b"source")
    episode = _episode(video)
    artifacts = episode.metadata["operator_artifacts"]
    artifacts["govern.gpu_pose/pipeline.1.vipe_camera_pose"] = artifacts["vipe_camera_pose"]
    with pytest.raises(DataInvariantError, match="unambiguous"):
        _vipe_stream(episode, "observation.images.ego")


def test_dynhamer_public_constructor_and_preflight_contract(tmp_path: Path) -> None:
    def factory(*args: object) -> Any:
        return None

    operator = DynHamerHandPoseOperator(
        stream=None,
        python_executable=sys.executable,
        repository_root=str(tmp_path / "Dyn-HaMR"),
        checkpoint_root=str(tmp_path / "checkpoints"),
        camera_backend="vipe_artifact",
        camera_path=None,
        fps=None,
        track_ids=[0, 1],
        static_camera=False,
        run_prior=True,
        result_phase="smooth",
        hydra_overrides=["optim.root.num_iters=1"],
        gpu_memory_gb=16,
        _backend_factory=factory,
    )

    assert not hasattr(operator, "bundle_root")
    assert operator.track_ids == (0, 1)
    assert operator.properties.has_side_effects is True
    with pytest.raises(TypeError):
        DynHamerHandPoseOperator(**{"track" + "b_python": "python"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="camera_path"):
        DynHamerHandPoseOperator(
            python_executable=sys.executable,
            repository_root=str(tmp_path),
            checkpoint_root=str(tmp_path),
            camera_backend="provided",
            camera_path=None,
            _backend_factory=factory,
        )
    with pytest.raises(ValueError, match="managed by Curator"):
        DynHamerHandPoseOperator(
            python_executable=sys.executable,
            repository_root=str(tmp_path),
            checkpoint_root=str(tmp_path),
            hydra_overrides=["gpu=0"],
            _backend_factory=factory,
        )


def test_dynhamer_worker_cli_starts_with_only_the_standard_library() -> None:
    from recipe.govern.stages.operators import dynhamer_hand_pose

    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(dynhamer_hand_pose.__file__).resolve()), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--checkpoint-root" in result.stdout


def test_dynhamer_plan_tracks_only_weights_used_by_the_selected_modes(tmp_path: Path) -> None:
    from tests.deployment_fixtures import create_sealed_model_python

    from recipe.common.core.stage_runtime import ModelAssetsPolicy
    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.spec import GovernSpec

    repository = tmp_path / "repo"
    checkpoints = tmp_path / "_DATA"
    prior = tmp_path / "prior.yaml"
    prior.write_text("data: {gender: neutral, clip_length: 32, fps: 30, root_transform: true}")
    model = "hmp_model/results/model/"
    for root, paths in (
        (
            repository,
            (
                "dyn-hamr/run_opt.py",
                "dyn-hamr/confs/config.yaml",
                "dyn-hamr/confs/data/video_driod.yaml",
                "dyn-hamr/confs/optim.yaml",
                "dyn-hamr/HMP/fitting.py",
                "dyn-hamr/HMP/mano.yaml",
                "dyn-hamr/optim/solver.py",
                "third-party/hamer/run.py",
                "third-party/DROID-SLAM/droid_slam/droid.py",
            ),
        ),
        (
            checkpoints,
            (
                "data/mano/MANO_RIGHT.pkl",
                "data/mano_mean_params.npz",
                "hamer_ckpts/checkpoints/hamer.ckpt",
                "hamer_ckpts/model_config.yaml",
                "droid.pth",
                model + "local_encoder.pth",
                model + "nemf.pth",
                model + "global_encoder.pth",
                "hmp_model/mean-neutral-32-30fps.pt",
                "hmp_model/std-neutral-32-30fps.pt",
                "unselected.pth",
            ),
        ),
    ):
        for name in paths:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"original")

    python = create_sealed_model_python(tmp_path / "python-environment")
    registry = create_builtin_registry(
        dynhamer_runtime_paths=(str(python), str(repository), str(tmp_path)),
        model_assets=ModelAssetsPolicy(tmp_path / "models"),
    )
    (repository / "dyn-hamr/confs/config.yaml").write_text("defaults: [optim, _self_]")
    optim_config = repository / "dyn-hamr/confs/optim.yaml"
    optim_config.write_text("optim: {loss_weights: {bio: [0, 0, 0]}}")
    bmc = checkpoints / "BMC/PHI_max.npy"
    bmc.parent.mkdir()
    bmc.write_bytes(b"statistics")

    def leaf(prior_and_droid: bool, overrides: tuple[str, ...] = ()) -> GovernSpec:
        parameters: dict[str, Any] = {"run_prior": prior_and_droid}
        if overrides:
            parameters["hydra_overrides"] = list(overrides)
        if prior_and_droid:
            parameters.update(camera_backend="droid", prior_config_path=str(prior))
        return GovernSpec.from_dict(
            {
                "name": "hand",
                "reader": {"type": "lerobot", "paths": [tmp_path.as_uri()]},
                "pipeline": [{"dynhamer_hand_pose": parameters}],
                "writer": {"type": "governance_sidecar"},
            }
        )

    basic, full = leaf(False), leaf(True)
    basic_plan, full_plan = (spec.compile_plan(registry).fingerprint for spec in (basic, full))
    stage = full.bind(registry).operators[0]
    assert isinstance(stage, DynHamerHandPoseOperator)
    assert {
        "curator/_dataset_semantics.py",
        "curator/_video.py",
        "curator/mano_sgslerp.py",
        "curator/mano_visualization.py",
        "curator/sam3_hand.py",
    } <= stage.runtime_file_digests().keys()
    for path, affects_basic, affects_full in (
        (checkpoints / "hamer_ckpts/checkpoints/hamer.ckpt", True, True),
        (repository / "third-party/hamer/run.py", True, True),
        (repository / "dyn-hamr/optim/solver.py", True, True),
        (checkpoints / "hamer_ckpts/model_config.yaml", True, True),
        (checkpoints / "droid.pth", False, True),
        (checkpoints / "hmp_model/mean-neutral-32-30fps.pt", False, True),
        (checkpoints / (model + "global_encoder.pth"), False, True),
        (prior, False, True),
        (checkpoints / "unselected.pth", False, False),
    ):
        old = path.read_bytes()
        path.write_bytes(old + b"\n# changed")
        assert (basic.compile_plan(registry).fingerprint != basic_plan) is affects_basic, path
        assert (full.compile_plan(registry).fingerprint != full_plan) is affects_full, path
        path.write_bytes(old)

    assert stage.implementation_revision
    (checkpoints / "droid.pth").write_bytes(b"worker has different weights")
    with pytest.raises(ContractError, match="identity"):
        stage.setup_on_node()

    enabled = leaf(False, ("optim.loss_weights.bio=[1,0,0]",))
    using_bmc = enabled.compile_plan(registry).fingerprint
    bmc.write_bytes(b"changed")
    assert basic.compile_plan(registry).fingerprint == basic_plan
    assert enabled.compile_plan(registry).fingerprint != using_bmc
    optim_config.write_text("optim: {loss_weights: {bio: [1, 0, 0]}}")
    using_bmc = basic.compile_plan(registry).fingerprint
    bmc.write_bytes(b"changed again")
    assert basic.compile_plan(registry).fingerprint != using_bmc


def test_vipe_artifact_is_converted_to_public_dynhamer_camera_file(tmp_path: Path) -> None:
    from recipe.govern.stages.operators.dynhamer_hand_pose import _write_vipe_camera_input

    camera_file = _write_vipe_camera_input(_pose_record(), tmp_path)

    with np.load(camera_file) as camera:
        assert camera["w2c"].shape == (2, 4, 4)
        c2w = np.array([np.eye(4), np.eye(4)], dtype=np.float32)
        c2w[1, 0, 3] = 1
        np.testing.assert_allclose(camera["w2c"], np.linalg.inv(c2w))
        np.testing.assert_allclose(camera["intrins"], [[100, 101, 50, 40]] * 2)
        assert int(camera["width"]) == 640
        assert int(camera["height"]) == 480


@pytest.mark.parametrize(
    ("configured_fps", "source_mismatch", "success"),
    [(None, False, True), (30.0, False, False), (None, True, False)],
)
def test_dynhamer_parameter_chain_and_verified_outputs(
    tmp_path: Path, configured_fps: float | None, source_mismatch: bool, success: bool
) -> None:
    video_path = tmp_path / "episode.mp4"
    video_path.write_bytes(b"video")
    repository = tmp_path / "Dyn-HaMR"
    checkpoints = tmp_path / "checkpoints"
    seen: dict[str, Any] = {}

    def backend_factory(
        python_executable: str,
        repository_root: str,
        checkpoint_root: str,
    ) -> Any:
        seen["runtime"] = (python_executable, repository_root, checkpoint_root)

        def infer(
            video: Path,
            camera_path: Path | None,
            sequence_id: str,
            fps: float,
            camera_backend: str,
            track_ids: str | tuple[int, ...],
            static_camera: bool,
            run_prior: bool,
            result_phase: str,
            hydra_overrides: Sequence[str],
            intrinsics_path: Path | None,
            prior_config_path: Path | None,
            description: str,
            output_dir: Path,
        ) -> dict[str, object]:
            assert camera_path is not None
            assert description == "pick up the cup"
            with np.load(camera_path) as camera:
                seen["camera_shape"] = camera["w2c"].shape
            seen["video"] = video.read_bytes()
            seen["sequence_id"] = sequence_id
            seen["config"] = {
                "camera_backend": camera_backend,
                "fps": fps,
                "track_ids": track_ids,
                "static_camera": static_camera,
                "run_prior": run_prior,
                "result_phase": result_phase,
                "hydra_overrides": tuple(hydra_overrides),
            }
            return {
                "num_frames": 2,
                "hands": {
                    "right": {"present": True, "valid_frame_count": 2, "track_ids": [0]},
                    "left": {"present": False, "valid_frame_count": 0, "track_ids": []},
                },
                "runtime_identity": {"upstream": "ZhengdiYu/Dyn-HaMR", "version": "test"},
                "command_args": ["data=video"],
                "outputs": {
                    "result_file": "optimization/smooth_world_results.npz",
                    "track_info_file": "optimization/track_info.json",
                    "model_data_prefix": "model_data",
                },
                "output_files": {
                    "optimization/smooth_world_results.npz": b"raw-npz",
                    "optimization/track_info.json": b'{"tracks": {}}',
                },
            }

        return infer

    operator = DynHamerHandPoseOperator(
        stream=None,
        python_executable=sys.executable,
        repository_root=str(repository),
        checkpoint_root=str(checkpoints),
        camera_backend="vipe_artifact",
        fps=configured_fps,
        track_ids=[0, 1],
        static_camera=False,
        run_prior=True,
        result_phase="smooth",
        hydra_overrides=["optim.root.num_iters=1"],
        gpu_memory_gb=16,
        _backend_factory=backend_factory,
    )
    operator.setup_on_node()
    operator.setup()
    episode = _episode(video_path)
    vipe_stream = episode.metadata["operator_artifacts"]["vipe_camera_pose"]["streams"][0]
    vipe_stream["fps"] = 24.0
    if source_mismatch:
        vipe_stream["source_ref"]["version"] = "stale-video-version"

    operator.process(EpisodeTask.from_episodes([episode]))

    assert seen["runtime"] == (sys.executable, str(repository), str(checkpoints))
    result = episode.metadata["operator_results"]["dynhamer_hand_pose"]
    assert result["success"] is success
    if not success:
        assert ("source_ref" if source_mismatch else "fps") in result["error_message"]
        assert "video" not in seen
        return
    assert seen["video"] == b"prepared video"
    assert seen["camera_shape"] == (2, 4, 4)
    assert seen["config"] == {
        "camera_backend": "vipe_artifact",
        "fps": 24.0,
        "track_ids": (0, 1),
        "static_camera": False,
        "run_prior": True,
        "result_phase": "smooth",
        "hydra_overrides": ("optim.root.num_iters=1",),
    }
    result = episode.metadata["operator_results"]["dynhamer_hand_pose"]
    assert result["success"] is True
    assert result["hands_present"] == ["right"]
    assert "conversion" not in result
    artifact = episode.metadata["operator_artifacts"]["dynhamer_hand_pose"]
    assert artifact["outputs"]["result_file"] == "optimization/smooth_world_results.npz"
    assert decode_operator_file(artifact["files"][0]) == b"raw-npz"
    assert result["effective_config_sha256"] == artifact["manifest"]["effective_config_sha256"]


def test_dynhamer_skips_when_public_runtime_finds_no_valid_tracks(tmp_path: Path) -> None:
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"video")

    def no_tracks(*_args: object) -> None:
        raise RuntimeError("TRACK IDS []\nValueError: batch_size=0")

    operator = DynHamerHandPoseOperator(
        repository_root=str(tmp_path),
        checkpoint_root=str(tmp_path),
        _backend_factory=lambda *_args: no_tracks,
    )
    operator.setup_on_node()
    operator.setup()
    episode = _episode(video)

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"]["dynhamer_hand_pose"]
    assert result["skipped"] is True
    assert result["reason"] == "no_valid_hand_tracks"
    assert episode.is_active
    assert episode.governance[-1].outcome is GovernanceOutcome.PASSED
