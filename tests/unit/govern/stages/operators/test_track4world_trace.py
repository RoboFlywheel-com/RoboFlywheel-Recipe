from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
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
from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.common.media._artifacts import read_operator_file
from recipe.common.storage import (
    ArtifactRef,
    ArtifactState,
    PosixArtifactStore,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
)
from recipe.govern.stages.operators import Track4WorldTraceOperator


def _dense_flow() -> SimpleNamespace:
    height = width = 64
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    points = np.stack((x / width, y / height, np.ones_like(x)), axis=-1).astype(np.float32)
    camera_poses = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    camera_poses[1, 0, 3] = 0.1
    camera_poses[2, 0, 3] = 0.2
    return SimpleNamespace(
        flow_2d=np.repeat(np.stack((x, y), axis=0)[None], 2, axis=0).astype(np.float32),
        visconf=np.ones((2, 2, height, width), dtype=np.float32),
        points=np.repeat(points[None], 3, axis=0),
        camera_poses=camera_poses,
        intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], 3, axis=0),
    )


def test_grid_trace_compensates_camera_motion_and_retains_anchor() -> None:
    from recipe.govern.stages.operators.track4world_trace import compute_grid_traces

    dense = _dense_flow()
    uvz, valid, anchors, anchor_valid = compute_grid_traces(dense, compensate=True)
    static_uvz, static_valid, _, _ = compute_grid_traces(dense, compensate=False)

    assert uvz.shape == (3, 256, 50, 3)
    assert valid.shape == (3, 256, 50)
    assert anchors.shape == (3, 256, 3)
    assert anchor_valid.shape == (3, 256)
    assert np.all(valid[0, :, :2] == 1)
    assert np.all(static_valid[0, :, :2] == 1)
    assert np.all(valid[0, :, 2:] == 0)
    assert np.all(valid[2] == 0)
    assert anchors[0, 0].tolist() == pytest.approx([1 / 32, 1 / 32, 1.0])
    assert uvz[0, 0, 0].tolist() == pytest.approx([1 / 32 + 0.1, 1 / 32, 1.0])
    assert static_uvz[0, 0, 0].tolist() == pytest.approx([1 / 32, 1 / 32, 1.0])


def test_grid_trace_stops_when_tracking_confidence_is_low() -> None:
    from recipe.govern.stages.operators.track4world_trace import compute_grid_traces

    dense = _dense_flow()
    dense.visconf[0] = 0
    _, valid, anchors, anchor_valid = compute_grid_traces(dense, compensate=True)
    assert not valid[0].any()
    assert anchor_valid[0].all()
    assert anchors[0, 0, 2] == 1.0


def test_stitch_dense_chunks_aligns_camera_poses_and_owns_overlap() -> None:
    from recipe.govern.stages.operators.track4world_trace import stitch_dense_chunks

    def chunk(start: int, marker: int) -> tuple[int, SimpleNamespace]:
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], 4, axis=0)
        poses[:, 0, 3] = np.arange(4)
        return start, SimpleNamespace(
            flow_2d=np.full((3, 2, 2, 2), marker, dtype=np.float32),
            visconf=np.full((3, 2, 2, 2), marker, dtype=np.float32),
            points=np.full((4, 2, 2, 3), marker, dtype=np.float32),
            depth=np.full((4, 2, 2), marker, dtype=np.float32),
            camera_poses=poses,
            intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], 4, axis=0),
            hw=(2, 2),
            scale=(1.0, 1.0),
        )

    dense = stitch_dense_chunks([chunk(0, 1), chunk(2, 2)], frame_count=6, overlap=2)

    assert dense.camera_poses[:, 0, 3].tolist() == pytest.approx([0, 1, 2, 3, 4, 5])
    assert dense.points[:, 0, 0, 0].tolist() == [1, 1, 1, 2, 2, 2]
    assert dense.flow_2d.shape == (5, 2, 2, 2)


def test_trace_operator_publishes_video_data_and_source_linked_metadata(tmp_path: Path) -> None:
    video = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    assert writer.isOpened()
    try:
        for value in (20, 40, 60):
            writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
    finally:
        writer.release()
    source = SourceRef(
        format_name="lerobot_v21",
        dataset_uri=tmp_path.resolve().as_uri(),
        episode_key="0",
        source_order=0,
    )
    media_ref = ArtifactRef(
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
    episode = Episode(
        EpisodeRef.from_source(source, frame_count=3),
        media={"observation.images.ego": EpisodeMedia(source_ref=media_ref)},
    )
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    seen: list[tuple[str, str]] = []

    def backend_factory(repository: Path, checkpoint: Path):
        seen.append((str(repository), str(checkpoint)))

        def infer(frames: np.ndarray):
            assert frames.shape == (3, 64, 64, 3)
            return _dense_flow()

        infer.model_identity = {"weights_sha256": "preprovisioned"}  # type: ignore[attr-defined]
        return infer

    operator = Track4WorldTraceOperator(
        _model_paths=("/preinstalled/Track4World", "/preinstalled/track4world_da3.pth"),
        stream="observation.images.ego",
        artifact_store_factory=lambda: store,
        _backend_factory=backend_factory,
    )
    assert operator.resources.gpus == 1
    operator.setup_on_node()
    operator.setup()
    operator.process(EpisodeTask.from_episodes([episode]))

    assert seen == [("/preinstalled/Track4World", "/preinstalled/track4world_da3.pth")]
    result = episode.metadata["operator_results"]["track4world_trace"]
    assert result["success"] is True
    assert result["num_frames"] == 3
    assert result["stream"] == "observation.images.ego"
    artifact = episode.metadata["operator_artifacts"]["track4world_trace"]
    assert [record["name"] for record in artifact["files"]] == [
        "trace.mp4",
        "trace.npz",
        "trace_meta.json",
    ]
    assert all(
        "artifact_ref" in record and "content_base64" not in record for record in artifact["files"]
    )
    with np.load(io.BytesIO(read_operator_file(artifact["files"][1], store))) as data:
        assert data["uvz"].shape == (3, 256, 50, 3)
        assert data["valid"][0, 0, 0] == 1
        assert data["anchor_uvz"][0, 0, 2] == 1.0
    metadata = json.loads(read_operator_file(artifact["files"][2], store))
    assert metadata["models"]["track4world"] == {"weights_sha256": "preprovisioned"}
    assert read_operator_file(artifact["files"][0], store)
    assert artifact["manifest_ref"]
    assert artifact["stream"] == "observation.images.ego"
    assert artifact["source_ref"] == media_ref.to_dict()
    repeat = Episode(
        EpisodeRef.from_source(source, frame_count=3),
        media={"observation.images.ego": EpisodeMedia(source_ref=media_ref)},
    )
    missing = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=tmp_path.resolve().as_uri(),
                episode_key="missing-video",
                source_order=1,
            ),
            frame_count=3,
        )
    )
    broken_video = tmp_path / "broken.mp4"
    broken_video.write_bytes(b"not a video")
    broken_ref = replace(
        media_ref,
        location=replace(media_ref.location, uri=broken_video.resolve().as_uri()),
        size_bytes=broken_video.stat().st_size,
    )
    broken = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=tmp_path.resolve().as_uri(),
                episode_key="broken-video",
                source_order=2,
            ),
            frame_count=3,
        ),
        media={"observation.images.ego": EpisodeMedia(source_ref=broken_ref)},
    )
    truncated = Episode(
        EpisodeRef.from_source(
            SourceRef(
                format_name="lerobot_v21",
                dataset_uri=tmp_path.resolve().as_uri(),
                episode_key="truncated-video",
                source_order=3,
            ),
            frame_count=4,
        ),
        media={"observation.images.ego": EpisodeMedia(source_ref=media_ref)},
    )
    operator.process(EpisodeTask.from_episodes([missing, broken, truncated, repeat]))
    assert missing.governance[-1].outcome is GovernanceOutcome.FAILED
    assert broken.governance[-1].outcome is GovernanceOutcome.FAILED
    assert truncated.governance[-1].outcome is GovernanceOutcome.FAILED
    assert repeat.governance[-1].outcome is GovernanceOutcome.PASSED
    assert repeat.metadata["operator_artifacts"]["track4world_trace"]["files"] == artifact["files"]


def test_model_backend_requires_preprovisioned_code_and_weights(tmp_path: Path) -> None:
    from recipe.govern.stages.operators.track4world_trace import Track4WorldBackend

    with pytest.raises(ConfigurationError, match="Track4World repository"):
        Track4WorldBackend(tmp_path / "absent", tmp_path / "absent.pth")

    repository = tmp_path / "repo"
    (repository / "track4world/config/eval").mkdir(parents=True)
    (repository / "track4world/config/eval/v1.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Track4World checkpoint"):
        Track4WorldBackend(repository, tmp_path / "absent.pth")


def test_model_backend_rejects_implicit_runtime_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.stages.operators.track4world_trace import Track4WorldBackend

    repository = tmp_path / "repo"
    config = repository / "track4world/config/eval/v1.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"model": {}}', encoding="utf-8")
    checkpoint = tmp_path / "track4world_da3.pth"
    checkpoint.write_bytes(b"checkpoint")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    with pytest.raises(ConfigurationError, match="HF_HUB_OFFLINE"):
        Track4WorldBackend(repository, checkpoint)


def test_offline_snapshot_requires_external_hub_client(tmp_path, monkeypatch):
    from recipe.govern.stages.operators.track4world_trace import _offline_model_files

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    env = {"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path), "TORCH_HOME": str(tmp_path)}
    with pytest.raises(ConfigurationError, match="Install 'huggingface-hub"):
        _offline_model_files(env)


def test_offline_model_assets_require_all_preprovisioned_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe.govern.stages.operators.track4world_trace import _offline_model_files

    hf_home = tmp_path / "hf"
    torch_home = tmp_path / "torch"
    snapshot = hf_home / "hub/models--depth-anything--DA3NESTED-GIANT-LARGE-1.1/snapshots/commit"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "model.safetensors").write_bytes(b"da3")
    convnext = torch_home / "hub/checkpoints/convnext_tiny-983f1562.pth"
    convnext.parent.mkdir(parents=True)
    convnext.write_bytes(b"convnext")
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=lambda repo_id, local_files_only: (
                snapshot
                if repo_id == "depth-anything/DA3NESTED-GIANT-LARGE-1.1" and local_files_only
                else pytest.fail("model assets must resolve locally")
            )
        ),
    )
    environment = {
        "HF_HUB_OFFLINE": "1",
        "HF_HOME": str(hf_home),
        "TORCH_HOME": str(torch_home),
    }

    assert _offline_model_files(environment) == {
        "da3_config": snapshot / "config.json",
        "da3_weights": snapshot / "model.safetensors",
        "convnext_weights": convnext,
    }

    (snapshot / "model.safetensors").unlink()
    with pytest.raises(ConfigurationError, match="model.safetensors"):
        _offline_model_files(environment)
    (snapshot / "model.safetensors").write_bytes(b"da3")
    convnext.unlink()
    with pytest.raises(ConfigurationError, match="convnext_tiny-983f1562.pth"):
        _offline_model_files(environment)


def test_offline_model_assets_require_explicit_cache_roots(tmp_path: Path) -> None:
    from recipe.govern.stages.operators.track4world_trace import _offline_model_files

    with pytest.raises(ConfigurationError, match="HF_HOME"):
        _offline_model_files({"HF_HUB_OFFLINE": "1"})
    with pytest.raises(ConfigurationError, match="TORCH_HOME"):
        _offline_model_files({"HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path)})


def test_track4world_plan_freezes_sources_main_weights_and_offline_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.deployment_fixtures import create_sealed_model_python

    from recipe.govern.registry import create_builtin_registry
    from recipe.govern.spec import GovernSpec

    repository = tmp_path / "repo"
    python = create_sealed_model_python(tmp_path / "python-environment")
    monkeypatch.setattr(
        Track4WorldTraceOperator, "python_executable", property(lambda _: str(python))
    )
    snapshot = tmp_path / "hf/snapshot"
    checkpoint = tmp_path / "main.pth"
    files = (
        repository / "track4world/config/eval/v1.json",
        repository / "track4world/nets/blocks.py",
        repository / "track4world/nets/model.py",
        snapshot / "config.json",
        snapshot / "model.safetensors",
        tmp_path / "torch/hub/checkpoints/convnext_tiny-983f1562.pth",
        checkpoint,
    )
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"model": {}}' if path.suffix == ".json" else "original")
    unused = repository / "pi3.pth"
    unused.write_bytes(b"unused")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch"))
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=lambda *, repo_id, local_files_only: (
                snapshot if local_files_only else pytest.fail("online download")
            ),
        ),
    )
    registry = create_builtin_registry(track4world_model_paths=(str(repository), str(checkpoint)))
    spec = GovernSpec.from_dict(
        {
            "name": "trace",
            "reader": {"type": "lerobot", "paths": [tmp_path.as_uri()]},
            "pipeline": [{"track4world_trace": {}}],
            "writer": {"type": "governance_sidecar"},
        }
    )
    frozen = spec.compile_plan(registry).fingerprint
    for path in files:
        old = path.read_bytes()
        path.write_bytes(old + b"\n")
        assert spec.compile_plan(registry).fingerprint != frozen, path
        path.write_bytes(old)
    unused.write_bytes(b"unused change")
    assert spec.compile_plan(registry).fingerprint == frozen

    stage = spec.bind(registry).operators[0]
    assert isinstance(stage, Track4WorldTraceOperator) and stage.implementation_revision
    checkpoint.write_bytes(b"worker has other weights")
    with pytest.raises(ContractError, match="identity"):
        stage.setup_on_node()

    checkpoint.write_text("original")
    store = PosixArtifactStore(tmp_path / "artifacts", scope=StorageScope.NODE_LOCAL, create=True)
    worker = Track4WorldTraceOperator(
        _model_paths=(str(repository), str(checkpoint)),
        artifact_store_factory=lambda: store,
    )
    assert worker.implementation_revision
    reads = {checkpoint: 0, files[4]: 0, files[5]: 0}
    original_open = Path.open

    def count_reads(path: Path, mode: str = "r", *args, **kwargs):
        if path in reads and mode == "rb":
            reads[path] += 1
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count_reads)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    model = SimpleNamespace(load_pretrained_with_remap=lambda _: None)
    model.cuda = model.eval = lambda: model
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
            load=lambda *args, **kwargs: {},
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "track4world.nets.model",
        SimpleNamespace(
            Track4World=lambda **kwargs: model,
        ),
    )
    worker.setup_on_node()
    worker.setup()
    assert set(reads.values()) == {1}
    expected = hashlib.sha256(b"original").hexdigest()
    assert worker._infer.model_identity["weights_sha256"] == expected
    assert worker._infer.model_identity["da3_weights_sha256"] == expected
    assert worker._infer.model_identity["convnext_weights_sha256"] == expected


def test_trace_operator_rejects_invalid_boundary_configuration() -> None:
    with pytest.raises(ConfigurationError, match="EC_TRACK4WORLD_REPO"):
        Track4WorldTraceOperator()
    with pytest.raises(ValueError, match="model paths"):
        Track4WorldTraceOperator(_model_paths=("only-one",))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="artifact_store_factory"):
        Track4WorldTraceOperator(
            _model_paths=("/model", "/weight"),
            artifact_store_factory="not callable",  # type: ignore[arg-type]
        )
