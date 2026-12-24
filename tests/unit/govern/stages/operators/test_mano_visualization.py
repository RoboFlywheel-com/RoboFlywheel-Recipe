from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from recipe.common.core import (
    DataInvariantError,
    Episode,
    EpisodeMedia,
    EpisodeRef,
    EpisodeTask,
    SourceRef,
)
from recipe.common.core.operator import encode_operator_file
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages.operators.mano_visualization import (
    ManoVisualizationOperator,
    _matching_undistortion_artifact,
    _validate_output_video,
    decode_mano_states,
    project_points,
    world_joints_to_camera,
)

cv2 = pytest.importorskip("cv2")


def test_worker_uses_the_sealed_interpreters_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.deployment_fixtures import create_sealed_model_python

    import recipe
    from recipe.govern.stages.operators import mano_visualization as stage

    python = create_sealed_model_python(
        tmp_path / "model-env", modules={"model_dependency": "VALUE = 'sealed'\n"}
    )
    driver = tmp_path / "driver-site"
    package = driver / "recipe" / "__init__.py"
    package.parent.mkdir(parents=True)
    package.write_text("SOURCE = 'curator wheel'\n")
    (driver / "model_dependency.py").write_text("VALUE = 'driver'\n")
    (driver / "driver_only.py").write_text("")
    inherited = tmp_path / "pythonpath"
    inherited.mkdir()
    (inherited / "ambient_only.py").write_text("")
    monkeypatch.setattr(recipe, "__file__", str(package))
    monkeypatch.setenv("PYTHONPATH", str(inherited))
    monkeypatch.setattr(stage, "__file__", str(tmp_path / "mano_visualization.py"))
    monkeypatch.setattr(stage, "_validate_output_video", lambda *args, **kwargs: None)
    (tmp_path / "mano_visualization.py").write_text(
        "import importlib.util, json, sys\n"
        "from pathlib import Path\n"
        "import model_dependency, recipe\n"
        "report = Path(sys.argv[sys.argv.index('--report') + 1])\n"
        "report.write_text(json.dumps(dict(num_frames=1, fps=20, "
        "dependency=model_dependency.VALUE, curator=recipe.SOURCE, "
        "visible=[name for name in ('driver_only', 'ambient_only') "
        "if importlib.util.find_spec(name)])))\n"
    )
    infer = stage._create_backend(str(python), "source", "weights")
    report = infer(tmp_path / "video", [], [], (1, 1, 0, 0), 20, tmp_path)
    assert (report["curator"], report["dependency"], report["visible"]) == (
        "curator wheel",
        "sealed",
        [],
    )


def test_plan_freezes_renderer_and_weights_independently_of_mount(tmp_path: Path) -> None:
    import py_compile

    from tests.deployment_fixtures import create_sealed_model_python

    from recipe.common.core.errors import ContractError
    from recipe.common.core.stage import initialize_stage
    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.spec import GovernSpec

    leaf = GovernSpec.from_dict(
        {
            "name": "render",
            "reader": {"type": "lerobot", "paths": [tmp_path.as_uri()]},
            "pipeline": [{"mano_visualization": {}}],
            "writer": {"type": "governance_sidecar"},
        }
    )
    root = tmp_path / "original"
    (root / "dyn-hamr/body_model").mkdir(parents=True)
    (root / "dyn-hamr/body_model/__init__.py").write_text("class MANO: pass\n")
    (root / "_DATA/data/mano").mkdir(parents=True)
    (root / "_DATA/data/mano/MANO_RIGHT.pkl").write_bytes(b"model one")
    (root / "_DATA/data/mano_mean_params.npz").write_bytes(b"mean one")

    python = create_sealed_model_python(
        tmp_path / "venv", modules={"model_support": "OFFSET = 1\n"}
    )

    def registry(path: Path, interpreter: Path = python):
        return create_builtin_registry(
            dynhamer_runtime_paths=(str(interpreter), str(path), str(path))
        )

    fingerprint = leaf.compile_plan(registry(root)).fingerprint
    changed_env = create_sealed_model_python(
        tmp_path / "other-venv", modules={"model_support": "OFFSET = 2\n"}
    )
    assert leaf.compile_plan(registry(root, changed_env)).fingerprint != fingerprint
    copy = tmp_path / "relocated"
    shutil.copytree(root, copy)
    assert leaf.compile_plan(registry(copy)).fingerprint == fingerprint
    helper_source = tmp_path / "renderer_helper.py"
    helper_source.write_text("OFFSET = 2\n")
    py_compile.compile(
        str(helper_source), cfile=str(root / "dyn-hamr/body_model/helper.pyc"), doraise=True
    )
    assert leaf.compile_plan(registry(root)).fingerprint != fingerprint
    stage = leaf.bind(registry(copy)).operators[0]
    revision = stage.implementation_revision
    for name in (
        "_DATA/data/mano_mean_params.npz",
        "_DATA/data/mano/MANO_RIGHT.pkl",
        "dyn-hamr/body_model/__init__.py",
    ):
        asset = copy / name
        previous = asset.read_bytes()
        asset.write_bytes(previous + b"changed")
        assert leaf.compile_plan(registry(copy)).fingerprint != fingerprint, name
        with pytest.raises(ContractError, match="identity"):
            initialize_stage(stage)
        asset.write_bytes(previous)
    assert stage.implementation_revision == revision

    from recipe.executor.cluster.client import ClusterClient
    from recipe.executor.ray_data.executor import RayDataExecutor
    from recipe.executor.ray_data.model_revisions import freeze_worker_model_revisions

    (copy / "_DATA/data/mano/MANO_RIGHT.pkl").write_bytes(b"replacement")
    freeze_worker_model_revisions([stage], RayDataExecutor(), ClusterClient(environment={}))
    assert stage.implementation_revision != revision


def test_worker_rejects_code_changes_outside_the_sealed_model_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.deployment_fixtures import create_sealed_model_python

    from recipe.common.core.errors import ContractError
    from recipe.govern.stages.operators import mano_visualization

    adapter = tmp_path / "driver-site/recipe/govern/stages/operators"
    adapter.mkdir(parents=True)
    for name in ("mano_visualization.py", "mano_sgslerp.py", "_dataset_semantics.py"):
        (adapter / name).touch()
    helper = adapter / "_video.py"
    helper.write_text("VALUE = 1\n")
    monkeypatch.setattr(mano_visualization, "__file__", str(adapter / "mano_visualization.py"))

    runtime = tmp_path / "runtime"
    (runtime / "data/mano").mkdir(parents=True)
    (runtime / "body_model.py").write_text("class MANO: pass\n")
    (runtime / "data/mano/MANO_RIGHT.pkl").write_bytes(b"weights")
    (runtime / "data/mano_mean_params.npz").write_bytes(b"means")
    python = create_sealed_model_python(tmp_path / "model-env")
    stage = ManoVisualizationOperator(
        python_executable=str(python), repository_root=str(runtime), checkpoint_root=str(runtime)
    )
    revision = stage.implementation_revision
    helper.write_text("VALUE = 2\n")

    assert stage.compute_runtime_revision() != revision
    with pytest.raises(ContractError, match="identity differs"):
        stage.setup_on_node()


def _episode(video: Path) -> Episode:
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=video.parent.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    states = np.zeros((3, 200), dtype=np.float32)
    states[:, 0:3] = [0.0, 0.0, 2.0]
    camera_pose = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (3, 1))
    return Episode(
        EpisodeRef.from_source(source, frame_count=3),
        fields={
            "observation.state": states.tolist(),
            "observation.cam_pose": camera_pose.tolist(),
        },
        media={
            "observation.images.ego": EpisodeMedia(
                source_ref=ArtifactRef(
                    location=StorageLocation(
                        uri=video.resolve().as_uri(),
                        backend=StorageBackend.POSIX,
                        scope=StorageScope.NODE_LOCAL,
                        role=StorageRole.ARTIFACT,
                    ),
                    kind="media",
                    size_bytes=video.stat().st_size,
                    state=ArtifactState.PRESENT_UNVERIFIED,
                )
            )
        },
        metadata={"fps": 30.0},
    )


def test_mano_visualization_geometry_matches_aidata_conventions() -> None:
    states = np.zeros((2, 200), dtype=np.float32)
    states[0, 0:3] = [0.0, 0.0, 2.0]
    translation, _, _, _, present = decode_mano_states(states)
    assert translation.shape == (2, 2, 3)
    assert present.tolist() == [[True, False], [False, False]]

    joints = np.zeros((2, 2, 21, 3), dtype=np.float32)
    joints[..., 2] = 2.0
    camera_pose = np.tile([0, 0, 0, 0, 0, 0, 1], (2, 1))
    camera_joints = world_joints_to_camera(joints, camera_pose)
    pixels, valid = project_points(camera_joints, (10.0, 10.0, 8.0, 8.0))
    assert camera_joints == pytest.approx(joints)
    assert pixels[..., 0] == pytest.approx(8.0)
    assert pixels[..., 1] == pytest.approx(8.0)
    assert valid.all()


def test_mano_visualization_reconstructs_long_episodes_in_bounded_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")

    from recipe.govern.stages.operators.mano_visualization import (
        _reconstruct_world_joints,
    )

    batch_sizes: list[int] = []
    call_frames: list[int] = []

    class Mano:
        def __init__(self, **kwargs: Any) -> None:
            batch_sizes.append(kwargs["batch_size"])

        def to(self, _device: object) -> Mano:
            return self

    def run_mano(_model: object, translation: Any, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        call_frames.append(translation.shape[1])
        return {"joints": torch.zeros((2, translation.shape[1], 21, 3))}

    monkeypatch.setitem(sys.modules, "body_model", SimpleNamespace(MANO=Mano, run_mano=run_mano))
    states = np.zeros((65, 200), dtype=np.float32)
    states[:, 2] = 2
    joints, present = _reconstruct_world_joints(states, tmp_path, tmp_path)

    assert batch_sizes == [64]
    assert call_frames == [32, 32, 2]
    assert joints.shape == (2, 65, 21, 3)
    assert present.shape == (2, 65)


def test_hand_overlay_matches_dynhamer_finger_colors_and_joint_halos() -> None:
    from recipe.common.model_assets.hand_runtime import draw_hand_keypoints

    points = np.zeros((21, 2), dtype=np.float32)
    points[0] = (20, 20)
    for finger in range(5):
        for joint in range(4):
            points[1 + 4 * finger + joint] = (40 + 20 * joint, 20 + 20 * finger)
    expected = (
        (205, 80, 230),
        (220, 220, 60),
        (70, 90, 230),
        (90, 210, 90),
        (220, 90, 70),
    )
    for right, hand_color in ((True, (0, 140, 255)), (False, (255, 100, 0))):
        frame = np.zeros((130, 130, 3), dtype=np.uint8)
        draw_hand_keypoints(frame, points, np.ones(21, dtype=bool), is_right=right)
        for finger, color in enumerate(expected):
            assert tuple(frame[20 + 20 * finger, 50]) == color
        assert tuple(frame[20, 40]) == hand_color
        assert tuple(frame[20, 44]) == (255, 255, 255)


def test_mano_visualization_reads_200d_artifact_and_preserves_video_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.stages.operators import mano_visualization as worker

    input_path = tmp_path / "states.npz"
    np.savez(
        input_path,
        **{
            "observation.state": np.zeros((3, 200), dtype=np.float32),
            "observation.cam_pose": np.tile([0, 0, 0, 0, 0, 0, 1], (3, 1)),
            "observation.hand_valid": [[1, 0], [0, 1], [1, 1]],
            "intrinsics": [10, 10, 8, 8],
            "fps": 10.0,
        },
    )
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(5):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(
        worker,
        "_reconstruct_world_joints",
        lambda states, *_args: (
            np.zeros((2, len(states), 21, 3)),
            np.ones((2, len(states)), dtype=bool),
        ),
    )
    monkeypatch.setattr(worker.shutil, "which", lambda _name: "ffmpeg")

    def transcode(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        Path(command[-1]).write_bytes(Path(command[command.index("-i") + 1]).read_bytes())
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(worker.subprocess, "run", transcode)
    report = worker.run_worker(
        SimpleNamespace(
            input=input_path,
            video=video,
            output=tmp_path / "overlay.mp4",
            report=tmp_path / "report.json",
            repository_root=tmp_path,
            checkpoint_root=tmp_path,
            start_frame=1,
        )
    )
    assert report["num_frames"] == 5
    assert report["right_valid_frames"] == 2
    assert report["left_valid_frames"] == 2
    capture = cv2.VideoCapture(str(tmp_path / "overlay.mp4"))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 5
    decoded, frame = capture.read()
    assert decoded
    assert np.max(frame[:45, :150]) == 0
    capture.release()


def test_mano_visualization_validates_rendered_video(tmp_path: Path) -> None:
    video = tmp_path / "overlay.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (16, 12))
    for value in range(3):
        writer.write(np.full((12, 16, 3), value * 20, dtype=np.uint8))
    writer.release()

    _validate_output_video(video, expected_frames=3, expected_fps=10.0)
    with pytest.raises(ValueError, match="Frame mismatch"):
        _validate_output_video(video, expected_frames=2, expected_fps=10.0)


def test_mano_visualization_publishes_backend_outputs(tmp_path: Path) -> None:
    video = tmp_path / "ego.mp4"
    video.write_bytes(b"video")
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(json.dumps([10.0, 10.0, 8.0, 8.0]), encoding="utf-8")
    episode = _episode(video)

    def backend(
        source_video: Path,
        states: Any,
        camera_pose: Any,
        camera_intrinsics: tuple[float, float, float, float],
        fps: float,
        output_dir: Path,
    ) -> dict[str, Any]:
        assert source_video == video
        assert states.shape == (3, 200)
        assert camera_pose.shape == (3, 7)
        assert camera_intrinsics == (10.0, 10.0, 8.0, 8.0)
        assert fps == 30.0
        overlay = output_dir / "overlay.mp4"
        report = output_dir / "visualization_report.json"
        overlay.write_bytes(b"overlay")
        report.write_text("{}", encoding="utf-8")
        return {
            "num_frames": 3,
            "fps": 30.0,
            "right_valid_frames": 3,
            "left_valid_frames": 0,
            "projected_in_frame_ratio": 0.75,
            "worker_seconds": 0.1,
            "output_files": {
                "overlay.mp4": overlay,
                "visualization_report.json": report,
            },
        }

    operator = ManoVisualizationOperator(
        stream="observation.images.ego",
        intrinsics_path=str(intrinsics),
        python_executable="python",
        repository_root="/public/Dyn-HaMR",
        checkpoint_root="/models/dynhamer",
        _backend=backend,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(EpisodeTask.from_episodes([episode]))

    result = episode.metadata["operator_results"]["mano_visualization"]
    assert result["success"] is True
    assert result["right_valid_frames"] == 3
    artifact = episode.metadata["operator_artifacts"]["mano_visualization"]
    assert [item["name"] for item in artifact["files"]] == [
        "overlay.mp4",
        "visualization_report.json",
    ]


def test_mano_visualization_prefers_first_semantic_main_view(tmp_path: Path) -> None:
    video = tmp_path / "main.mp4"
    video.write_bytes(b"main")
    intrinsics = tmp_path / "intrinsics.json"
    intrinsics.write_text(json.dumps([10.0, 10.0, 8.0, 8.0]), encoding="utf-8")
    episode = _episode(video)
    episode.media["a_fallback"] = episode.media["observation.images.ego"]
    episode.media["z_main"] = episode.media["observation.images.ego"]
    episode.metadata["dataset_operator_results"] = {
        "dataset_semantic_parsing": {
            "main_video_view": [
                {"key_name": "raw_main", "type": "image", "distort": "common"},
                {"key_name": "a_fallback", "type": "image", "distort": "common"},
            ],
            "wrist_video_view": [],
            "other_video_view": [],
        }
    }
    episode.metadata["source_to_episode_fields"] = {"raw_main": "z_main"}

    def backend(
        _video: Path,
        _states: Any,
        _pose: Any,
        _intrinsics: Any,
        fps: float,
        output: Path,
    ) -> dict[str, Any]:
        assert fps == 30.0
        overlay = output / "overlay.mp4"
        overlay.write_bytes(b"overlay")
        return {
            "num_frames": 3,
            "fps": 30,
            "right_valid_frames": 3,
            "left_valid_frames": 0,
            "projected_in_frame_ratio": 1.0,
            "output_files": {"overlay.mp4": overlay},
        }

    operator = ManoVisualizationOperator(
        intrinsics_path=str(intrinsics),
        python_executable="python",
        repository_root="/public/Dyn-HaMR",
        checkpoint_root="/models/dynhamer",
        _backend=backend,
    )
    operator.setup_on_node()
    operator.setup()
    operator.process(EpisodeTask.from_episodes([episode]))

    assert episode.metadata["operator_artifacts"]["mano_visualization"]["stream"] == "z_main"


@pytest.mark.parametrize(
    ("producer_name", "projection"),
    [
        ("video_undistortion", {}),
        ("govern.video/pipeline.0.video_undistortion", {"output_projection": "rectilinear"}),
    ],
)
def test_mano_visualization_consumes_matching_undistortion_artifact(
    tmp_path: Path, producer_name: str, projection: dict[str, str]
) -> None:
    video = tmp_path / "raw.mp4"
    video.write_bytes(b"raw")
    episode = _episode(video)
    source_ref = episode.media["observation.images.ego"].source_ref.to_dict()
    episode.metadata["operator_artifacts"] = {
        producer_name: {
            "stream": "observation.images.ego",
            "source_ref": source_ref,
            "video_file": "video.mp4",
            "intrinsics_file": "intrinsics.txt",
            **projection,
            "files": [
                encode_operator_file("video.mp4", b"undistorted"),
                encode_operator_file("intrinsics.txt", b"10 10 8 8\n"),
            ],
        }
    }

    def backend(
        source_video: Path,
        _states: Any,
        _camera_pose: Any,
        camera_intrinsics: tuple[float, float, float, float],
        fps: float,
        output_dir: Path,
    ) -> dict[str, Any]:
        assert source_video.read_bytes() == b"undistorted"
        assert camera_intrinsics == (10.0, 10.0, 8.0, 8.0)
        assert fps == 30.0
        overlay = output_dir / "overlay.mp4"
        overlay.write_bytes(b"overlay")
        return {
            "num_frames": 3,
            "fps": 30,
            "right_valid_frames": 3,
            "left_valid_frames": 0,
            "projected_in_frame_ratio": 1.0,
            "output_files": {"overlay.mp4": overlay},
        }

    operator = ManoVisualizationOperator(
        stream="observation.images.ego",
        intrinsics_path=None,
        python_executable="python",
        repository_root="/public/Dyn-HaMR",
        checkpoint_root="/models/dynhamer",
        _backend=backend,
    )
    operator.setup_on_node()
    operator.setup()

    operator.process(EpisodeTask.from_episodes([episode]))

    assert episode.metadata["operator_results"]["mano_visualization"]["success"] is True


def test_mano_visualization_rejects_duplicate_undistortion_artifacts(tmp_path: Path) -> None:
    video = tmp_path / "raw.mp4"
    video.write_bytes(b"raw")
    episode = _episode(video)
    artifact = {"stream": "observation.images.ego"}
    episode.metadata["operator_artifacts"] = {
        "govern.video/pipeline.0.video_undistortion": artifact,
        "govern.video/pipeline.1.video_undistortion": artifact,
    }

    with pytest.raises(Exception, match="multiple undistortion artifacts"):
        _matching_undistortion_artifact(episode, "observation.images.ego")


def test_mano_visualization_rejects_stereographic_undistortion(tmp_path: Path) -> None:
    video = tmp_path / "raw.mp4"
    video.write_bytes(b"raw")
    episode = _episode(video)
    stream = "observation.images.ego"
    episode.metadata["operator_artifacts"] = {
        "govern.video/pipeline.0.video_undistortion": {
            "stream": stream,
            "source_ref": episode.media[stream].source_ref.to_dict(),
            "video_file": "video.mp4",
            "intrinsics_file": "intrinsics.txt",
            "output_projection": "stereographic",
        }
    }

    with pytest.raises(DataInvariantError, match="rectilinear"):
        _matching_undistortion_artifact(episode, stream)
