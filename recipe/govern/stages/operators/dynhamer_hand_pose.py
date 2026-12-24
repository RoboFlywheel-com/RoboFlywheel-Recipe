"""Hand pose extraction through the public ZhengdiYu/Dyn-HaMR runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

# Direct script invocations use the dedicated model environment.
if __name__ != "__main__":
    from recipe.common.core import Episode
    from recipe.common.core.errors import DataInvariantError
    from recipe.common.core.operator import (
        Operator,
        OperatorProperties,
        store_operator_artifact,
        store_operator_result,
    )
    from recipe.common.core.registry import ComponentKind, component
    from recipe.common.core.stage import StageResources
    from recipe.common.core.stage_runtime import StageRuntimeSpec
    from recipe.common.media import MediaAccessor
    from recipe.common.media._artifacts import (
        materialize_input_file,
        materialize_operator_file,
        publish_operator_files,
        read_operator_file,
    )
    from recipe.common.model_assets import hand_runtime, sam3_hand
    from recipe.common.model_assets import worker as model_worker
    from recipe.common.model_assets.hand_runtime import (
        checkpoint_root_path,
        model_runtime_environment,
        validate_dynhamer_bindings,
    )
    from recipe.common.model_assets.preinstalled import PreinstalledRuntime, source_files
    from recipe.common.model_assets.preparation import check_dependencies
    from recipe.common.storage import ArtifactStore, StoreSet
    from recipe.govern.stages.operators._dataset_semantics import semantic_streams
    from recipe.govern.stages.operators._video import acquire_video_path


if TYPE_CHECKING:
    import numpy as np


_HAMER_ENTRY = "third-party/hamer/run.py"
# ZhengdiYu/hamer 2a5b8ee852d87fdb56d65df7fb0e473c0d4f7648, as used by the GPU image.
_HAMER_ENTRY_SHA256 = "29ac975f5976749d33f1d9f4e458774edab0bfa133e51daf4c7a26426e134389"
_DEFAULT_DETECTION_CONFIDENCE_THRESHOLD = 0.7


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.sequence_id):
        raise ValueError("sequence_id must contain only letters, digits, '_' or '-'")

    from recipe.common.model_assets.hand_runtime import (
        checkpoint_root_path,
        model_runtime_environment,
        prepared_video_info,
    )

    repository = Path(args.repository_root).resolve()
    checkpoint_root = checkpoint_root_path(Path(args.checkpoint_root))
    work_dir = Path(args.work_dir).resolve()
    intermediate = work_dir / "intermediate"
    data_root = intermediate / "data"
    video_target = data_root / "videos" / f"{args.sequence_id}.mp4"
    video_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.video, video_target)

    frame_count, width, height, video_fps = prepared_video_info(video_target)
    if abs(video_fps - args.fps) > 0.01:
        raise ValueError(f"Prepared video fps {video_fps} does not match requested fps {args.fps}")
    if args.camera_backend != "droid":
        if args.camera_path is None:
            raise ValueError(f"camera_path is required for {args.camera_backend}")
        camera_target = (
            data_root / "dynhamr" / "cameras" / args.sequence_id / "shot-0" / "cameras.npz"
        )
        if args.camera_backend == "vipe":
            _load_native_vipe(
                Path(args.camera_path), args.sequence_id, camera_target, width, height
            )
        else:
            _copy_public_camera(Path(args.camera_path), camera_target)
        _validate_camera_alignment(camera_target, frame_count, width, height)

    runtime = work_dir / "runtime"
    _stage_runtime(repository, runtime, checkpoint_root)
    runtime_root = runtime / "dyn-hamr"
    run_opt = runtime_root / "run_opt.py"
    output_root = intermediate / "optimization"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--public-script",
        str(run_opt),
        "data=video_driod",
        "run_opt=true",
        "run_vis=false",
        f"data.root={data_root}",
        f"data.src_path={video_target}",
        f"data.seq={args.sequence_id}",
        f"data.frame_opts.fps={args.fps:g}",
        "data.end_idx=-1",
        f"data.track_ids={args.track_ids}",
        f"is_static={str(args.static_camera).lower()}",
        f"run_prior={str(args.run_prior).lower()}",
        f"fps={args.fps:g}",
        f"paths.DATA_DIR={checkpoint_root / 'data'}",
        f"HMP.vid_path={video_target}",
        f"log_root={output_root}",
        f"hydra.run.dir={output_root}",
        "hydra.job.chdir=true",
    ]
    if args.intrinsics_path:
        intrinsic_target = data_root / "intrinsics.txt"
        _copy_intrinsics(Path(args.intrinsics_path), intrinsic_target, frame_count, width, height)
        command.append(f"+data.sources.intrins={intrinsic_target}")
    if args.camera_backend == "droid":
        # reference parity: DROID-SLAM estimates per-shot extrinsics from the supplied intrinsics.
        command.append("data.split_cameras=True")
    if args.prior_config_path:
        command.append(f"HMP.config={Path(args.prior_config_path).resolve()}")
    log_path = intermediate / "run_opt.log"
    with model_runtime_environment(sys.executable) as environment:
        visible_gpu = environment["CUDA_VISIBLE_DEVICES"]
        if not re.fullmatch(r"[A-Za-z0-9_.,/-]+", visible_gpu):
            raise ValueError("CUDA_VISIBLE_DEVICES must identify an assigned GPU")
        command.append(f"gpu='{visible_gpu}'")
        command.extend(args.hydra_override)
        environment["RECIPE_HAMER_SAM3_CHECKPOINT"] = str(Path(args.sam3_checkpoint).resolve())
        environment["RECIPE_HAMER_SAM3_THRESHOLD"] = str(args.detection_confidence_threshold)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=runtime_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
    if completed.returncode:
        detail = log_path.read_text(encoding="utf-8", errors="replace")[-12_000:]
        raise RuntimeError(f"Dyn-HaMR run_opt.py failed ({completed.returncode}): {detail}")

    selected = _select_result(output_root, args.result_phase)
    track_info_path = _track_info_path(selected)
    payload = _load_result(selected)
    keypoints_path = output_root / "visualization" / "optimized_hand_keypoints.mp4"
    if args.result_phase == "smooth":
        track_info = _load_track_info(selected)
        points, is_right = _write_world_joints_from_result(selected, runtime_root, checkpoint_root)
        visibility = [
            _track_visibility(track_info, index, payload["num_frames"])[1]
            for index in range(len(is_right))
        ]
        _write_keypoints_video(
            video_target,
            keypoints_path,
            points,
            visibility,
            track_info["meta"]["seq_interval"][0],
            is_right,
        )
    mano_files: dict[str, str] = {}
    mano_outputs: dict[str, str] = {}
    if getattr(args, "mano_postprocess", False):
        mano_files, mano_outputs, payload["mano_postprocess"] = _postprocess_mano(
            selected,
            track_info_path,
            video_target,
            runtime,
            checkpoint_root,
            intermediate,
            args.fps,
        )
    payload["runtime_identity"] = {
        "upstream": "ZhengdiYu/Dyn-HaMR",
        "commit": _git_commit(repository),
        "checkpoint_root": str(checkpoint_root),
        "cuda_visible_devices": visible_gpu,
    }
    payload["command_args"] = _redact_command(
        command,
        replacements={
            str(data_root): "<data_root>",
            str(video_target): "<video>",
            str(output_root): "<output_root>",
            str(runtime): "<runtime>",
        },
    )
    output_files = {
        **{
            f"optimization/{path.relative_to(output_root).as_posix()}": str(path)
            for path in sorted(output_root.rglob("*"))
            if path.is_file()
        },
        **{
            f"model_data/{path.relative_to(data_root / 'dynhamr').as_posix()}": str(path)
            for path in sorted((data_root / "dynhamr").rglob("*"))
            if path.is_file()
        },
        "diagnostics/run_opt.log": str(log_path),
        **mano_files,
    }
    result_name = f"optimization/{selected.relative_to(output_root).as_posix()}"
    track_info_name = f"optimization/{track_info_path.relative_to(output_root).as_posix()}"
    payload["outputs"] = {
        "result_file": result_name,
        "track_info_file": track_info_name,
        "model_data_prefix": "model_data",
    }
    if args.result_phase == "smooth":
        payload["outputs"]["keypoints_video_file"] = (
            f"optimization/{keypoints_path.relative_to(output_root).as_posix()}"
        )
    payload["outputs"].update(mano_outputs)
    payload["output_file_paths"] = output_files
    return payload


def convert_dynhamer_result_to_200d(
    result_path: Path, track_info_path: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """Return world MANO state, observed-hand mask, camera pose, and intrinsics."""

    import numpy as np
    from scipy.spatial.transform import Rotation

    from recipe.govern.stages.operators.mano_sgslerp import SLOTS, UNIFIED_DIM

    with np.load(result_path, allow_pickle=False) as archive:
        required = {
            "trans",
            "root_orient",
            "pose_body",
            "betas",
            "is_right",
            "cam_R",
            "cam_t",
            "intrins",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"Dyn-HaMR 200D conversion is missing {sorted(missing)}")
        data = {key: np.asarray(archive[key]) for key in required}
    trans = np.asarray(data["trans"], dtype=np.float32)
    if trans.ndim != 3 or trans.shape[-1] != 3 or not trans.shape[0] or not trans.shape[1]:
        raise ValueError("Dyn-HaMR trans must have nonempty shape (B, T, 3)")
    hands, frames = trans.shape[:2]
    orient = np.asarray(data["root_orient"], dtype=np.float32)
    pose = np.asarray(data["pose_body"], dtype=np.float32)
    if orient.shape != (hands, frames, 3) or pose.size != hands * frames * 45:
        raise ValueError("Dyn-HaMR root_orient/pose_body shape does not match trans")
    pose = pose.reshape(hands, frames, 45)
    betas = np.asarray(data["betas"], dtype=np.float32)
    if betas.shape == (hands, frames, 10):
        betas = betas[:, 0]
    if betas.shape != (hands, 10):
        raise ValueError("Dyn-HaMR betas must have shape (B, 10) or (B, T, 10)")
    handedness = np.asarray(data["is_right"])
    if handedness.shape == (hands, frames):
        if not (handedness == handedness[:, :1]).all():
            raise ValueError("Dyn-HaMR handedness changes within one track")
        handedness = handedness[:, 0]
    if handedness.shape != (hands,) or not np.isin(handedness, [0, 1]).all():
        raise ValueError("Dyn-HaMR is_right must identify each track as left or right")
    if not all(np.isfinite(value).all() for value in (trans, orient, pose, betas)):
        raise ValueError("Dyn-HaMR MANO parameters must be finite")

    track_info = json.loads(track_info_path.read_text(encoding="utf-8"))
    states = np.zeros((frames, UNIFIED_DIM), dtype=np.float32)
    hand_valid = np.zeros((frames, 2), dtype=np.float32)
    assigned: set[str] = set()
    for index, right in enumerate(handedness):
        side = "right" if right else "left"
        if side in assigned:
            raise ValueError(f"Dyn-HaMR has multiple {side}-hand tracks for one 200D state")
        assigned.add(side)
        states[:, slice(*SLOTS[f"{side}_wrist_pos"])] = trans[index]
        states[:, slice(*SLOTS[f"{side}_wrist_rot"])] = orient[index]
        states[:, slice(*SLOTS[f"{side}_theta"])] = pose[index]
        states[:, slice(*SLOTS[f"{side}_beta"])] = betas[index]
        _, visible = _track_visibility(track_info, index, frames)
        hand_valid[list(visible), 0 if right else 1] = 1

    rotation = np.asarray(data["cam_R"], dtype=np.float64)
    translation = np.asarray(data["cam_t"], dtype=np.float64)
    if rotation.shape == (hands, frames, 3, 3):
        rotation = rotation[0]
    if translation.shape == (hands, frames, 3):
        translation = translation[0]
    if rotation.shape != (frames, 3, 3) or translation.shape != (frames, 3):
        raise ValueError("Dyn-HaMR camera extrinsics must match the result frames")
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("Dyn-HaMR camera extrinsics must be finite")
    camera_to_world = np.swapaxes(rotation, 1, 2)
    position = -np.einsum("tij,tj->ti", camera_to_world, translation)
    quaternion = Rotation.from_matrix(camera_to_world).as_quat()
    camera_pose = np.concatenate((position, quaternion), axis=1).astype(np.float32)

    intrinsics = np.asarray(data["intrins"], dtype=np.float64)
    if intrinsics.shape == (hands, frames, 4):
        intrinsics = intrinsics[0, 0]
    elif intrinsics.shape == (frames, 4):
        intrinsics = intrinsics[0]
    if intrinsics.shape != (4,) or not np.isfinite(intrinsics).all():
        raise ValueError("Dyn-HaMR intrinsics must contain four finite values")
    fx, fy, cx, cy = map(float, intrinsics)
    if fx <= 0 or fy <= 0 or cx < 0 or cy < 0:
        raise ValueError("Dyn-HaMR intrinsics must have positive focal lengths")
    return states, hand_valid, camera_pose, (fx, fy, cx, cy)


def _postprocess_mano(
    result_path: Path,
    track_info_path: Path,
    video_path: Path,
    repository_root: Path,
    checkpoint_root: Path,
    output_root: Path,
    fps: float,
) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    import numpy as np

    from recipe.common.model_assets.hand_runtime import prepared_video_info
    from recipe.govern.stages.operators.mano_sgslerp import (
        DEFAULT_SAVGOL_POLYORDER,
        DEFAULT_SAVGOL_WINDOW,
        DEFAULT_SLERP_SIGMA,
        derive_next_absolute_action,
        smooth_mano_200_sgslerp,
    )
    from recipe.govern.stages.operators.mano_visualization import run_worker as render

    states, hand_valid, camera_pose, intrinsics = convert_dynhamer_result_to_200d(
        result_path, track_info_path
    )
    track_info = json.loads(track_info_path.read_text(encoding="utf-8"))
    start_frame = int(track_info["meta"]["seq_interval"][0])
    video_frames, _, _, _ = prepared_video_info(video_path)
    if start_frame < 0 or start_frame + len(states) > video_frames:
        raise ValueError("Dyn-HaMR MANO result interval does not fit the prepared video")
    mano_root = output_root / "mano"
    mano_root.mkdir(parents=True, exist_ok=True)
    raw_path = mano_root / "raw_200d.npz"
    smooth_path = mano_root / "smoothed_200d.npz"
    common = {
        "observation.cam_pose": camera_pose,
        "observation.hand_valid": hand_valid,
        "intrinsics": np.asarray(intrinsics, dtype=np.float32),
        "fps": np.float32(fps),
    }
    np.savez_compressed(
        raw_path,
        **{
            "observation.state": states,
            "action": derive_next_absolute_action(states),
            **common,
        },
    )
    smoothed = smooth_mano_200_sgslerp(states).astype(np.float32)
    np.savez_compressed(
        smooth_path,
        **{
            "observation.state": smoothed,
            "action": derive_next_absolute_action(smoothed),
            **common,
        },
    )
    visual_root = output_root / "mano_visualization"
    visual_root.mkdir(parents=True, exist_ok=True)
    overlay_path = visual_root / "overlay.mp4"
    report_path = visual_root / "report.json"
    metrics = render(
        argparse.Namespace(
            input=str(smooth_path),
            video=str(video_path),
            output=str(overlay_path),
            report=str(report_path),
            repository_root=str(repository_root),
            checkpoint_root=str(checkpoint_root),
            start_frame=start_frame,
        )
    )
    names = {
        "mano_raw_200d_file": "mano/raw_200d.npz",
        "mano_smoothed_200d_file": "mano/smoothed_200d.npz",
        "mano_visualization_video_file": "mano_visualization/overlay.mp4",
        "mano_visualization_report_file": "mano_visualization/report.json",
    }
    files = {
        names["mano_raw_200d_file"]: str(raw_path),
        names["mano_smoothed_200d_file"]: str(smooth_path),
        names["mano_visualization_video_file"]: str(overlay_path),
        names["mano_visualization_report_file"]: str(report_path),
    }
    return (
        files,
        names,
        {
            **metrics,
            "savgol_window": DEFAULT_SAVGOL_WINDOW,
            "savgol_polyorder": DEFAULT_SAVGOL_POLYORDER,
            "slerp_sigma": DEFAULT_SLERP_SIGMA,
            "result_start_frame": start_frame,
        },
    )


def _stage_runtime(repository: Path, target: Path, checkpoint_root: Path) -> None:
    from recipe.common.model_assets import sam3_hand

    source = _adapt_hamer_entry(repository / _HAMER_ENTRY)
    # Public launchers derive checkpoint paths from __file__; mirror directories only.
    shutil.copytree(
        repository,
        target,
        copy_function=os.symlink,
        ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", "_DATA", "outputs", "detector.pt"
        ),
    )
    (target / "_DATA").symlink_to(checkpoint_root, target_is_directory=True)
    entry = target / _HAMER_ENTRY
    entry.unlink()  # Never write through the symlink into the deployed checkout.
    entry.write_text(source, encoding="utf-8")
    helper = entry.with_name("_recipe_sam3_hand.py")
    helper.unlink(missing_ok=True)
    shutil.copyfile(sam3_hand.__file__, helper)


def _adapt_hamer_entry(path: Path) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _HAMER_ENTRY_SHA256:
        raise ValueError(f"unsupported HaMeR run.py at {path}; deploy the pinned HaMeR revision")
    source = raw.decode("utf-8")
    changes = (
        ("from ultralytics import YOLO", "from _recipe_sam3_hand import Sam3HandDetector"),
        (
            "detections = detector(img_cv2, conf=0.5, verbose=False)[0]",
            "detections = detector.detect(img_cv2)",
        ),
        (
            "bbox = det.boxes.xyxy[0].cpu().numpy() # x1, y1, x2, y2\n"
            "            conf = float(det.boxes.conf[0])\n"
            "            cls = int(det.boxes.cls[0])",
            "bbox = np.asarray(det['xyxy'], dtype=np.float32)\n"
            "            conf = det['confidence']\n"
            "            cls = int(det['side'] == 'right')",
        ),
        (
            "    parser.add_argument('--yolo_model', type=str, "
            "default='./pretrained_models/detector.pt', \n"
            "                        help='Path to YOLO hand detector model "
            "(like WiLoR detector.pt)')\n",
            "",
        ),
        (
            '    print(f"\\nLoading YOLO hand detector: {args.yolo_model}")\n'
            "    yolo_detector = YOLO(args.yolo_model)\n"
            "    yolo_detector.to(device)",
            '    print("\\nLoading SAM3 hand detector")\n'
            "    hand_detector = Sam3HandDetector(\n"
            '        Path(os.environ["RECIPE_HAMER_SAM3_CHECKPOINT"]),\n'
            '        float(os.environ["RECIPE_HAMER_SAM3_THRESHOLD"]),\n'
            "        include_masks=False,\n"
            "    )",
        ),
        (
            "raw_data = extract_raw_bboxes(img_paths, yolo_detector, vis_dir=vis_dir)",
            "raw_data = extract_raw_bboxes(img_paths, hand_detector, vis_dir=vis_dir)\n"
            "    del hand_detector\n"
            "    torch.cuda.empty_cache()",
        ),
        (
            "PASS 1: Extracting raw hand bboxes (YOLO hand detector)",
            "PASS 1: Extracting raw hand bboxes (SAM3)",
        ),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"cannot adapt HaMeR run.py at {path}: unexpected detector source")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    return source


def _public_entry(script: Path, overrides: list[str]) -> None:
    """Adapt public process boundaries without modifying the deployed checkout."""
    import importlib

    sys.path.insert(0, str(script.parent))
    sys.path.insert(0, str(script.parent / "src" / "human_body_prior"))
    sys.path.insert(0, str(script.parent / "HMP"))
    tensor: Any = importlib.import_module("util.tensor")
    get_device = tensor.get_device
    # cfg.gpu is physical visibility for HaMeR's nested shell, cuda:0 is local.
    tensor.get_device = lambda _device=0: get_device(0)
    vidproc: Any = importlib.import_module("data.vidproc")
    # Public vidproc passes five args to the four-arg, path-only helper.
    vidproc.check_intrins = lambda _type, _root, path, *_rest: path
    if (script.parent / "optim" / "losses.py").is_file():
        _defer_bmc_initialization(importlib.import_module("optim.losses"))
        _adapt_boxplot_labels(importlib.import_module("matplotlib.pyplot"))
    sys.argv = [str(script), *overrides]
    runpy.run_path(str(script), run_name="__main__")


def _adapt_boxplot_labels(pyplot: Any) -> None:
    original = pyplot.boxplot

    def boxplot(*args: Any, **kwargs: Any) -> Any:
        if "labels" in kwargs:
            kwargs["tick_labels"] = kwargs.pop("labels")
        return original(*args, **kwargs)

    pyplot.boxplot = boxplot


def _defer_bmc_initialization(losses: Any) -> None:
    """Load optional BMC statistics only if the configured loss uses them."""

    original = losses.BMCLoss

    class DeferredBMC:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs
            self.instance: Any = None

        def compute_loss(self, *args: Any, **kwargs: Any) -> Any:
            if self.instance is None:
                self.instance = original(*self.args, **self.kwargs)
            return self.instance.compute_loss(*args, **kwargs)

    losses.BMCLoss = DeferredBMC


def _validate_camera_alignment(path: Path, count: int, width: int, height: int) -> None:
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        if (
            len(data["w2c"]) != count
            or int(data["width"]) != width
            or int(data["height"]) != height
        ):
            raise ValueError("Camera frame count/dimensions must match the exact prepared video")


def _load_native_vipe(root: Path, sequence: str, target: Path, width: int, height: int) -> None:
    import io

    import numpy as np

    with (
        np.load(root / "pose" / f"{sequence}.npz", allow_pickle=False) as pose,
        np.load(root / "intrinsics" / f"{sequence}.npz", allow_pickle=False) as intrinsic,
    ):
        if not np.array_equal(pose["inds"], intrinsic["inds"]):
            raise ValueError("VIPE pose and intrinsics frame indices differ")
        camera_lines = (
            (root / "intrinsics" / f"{sequence}_camera.txt")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        camera_types = [line.split(":", 1) for line in camera_lines]
        if len(camera_types) != len(pose["inds"]) or any(
            len(item) != 2 or item[1].strip() != "PINHOLE" for item in camera_types
        ):
            raise ValueError("Dyn-HaMR only supports pinhole VIPE cameras")
        if not np.array_equal([int(item[0]) for item in camera_types], pose["inds"]):
            raise ValueError("VIPE camera type frame indices differ from poses")
        buffer = io.BytesIO()
        np.savez(
            buffer,
            c2w=pose["data"],
            intrins=intrinsic["data"],
            frame_indices=pose["inds"],
            width=width,
            height=height,
        )
    _write_vipe_camera_input(buffer.getvalue(), target.parent)


def _copy_intrinsics(source: Path, target: Path, count: int, width: int, height: int) -> None:
    import numpy as np

    values = np.loadtxt(source, ndmin=2)
    if values.shape[0] not in (1, count) or values.shape[1] not in (4, 6):
        raise ValueError("intrinsics_path must contain one or N rows of fx fy cx cy [width height]")
    if not np.isfinite(values).all() or (values[:, :2] <= 0).any():
        raise ValueError("Camera intrinsics must be finite with positive focal lengths")
    if (values[:, 2:4] < 0).any():
        raise ValueError("Camera intrinsics must have non-negative principal points")
    if values.shape[1] == 6 and not (values[:, 4:] == [width, height]).all():
        raise ValueError("Camera intrinsics dimensions do not match the prepared video")
    shutil.copyfile(source, target)


def _write_vipe_camera_input(record: Mapping[str, object] | bytes, output_dir: Path) -> Path:
    """Convert Curator's VIPE c2w artifact to public Dyn-HaMR cameras.npz."""

    import io

    import numpy as np

    if isinstance(record, bytes):
        content = record
    else:
        from recipe.common.core.operator import decode_operator_file

        content = decode_operator_file(record)
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        required = {"c2w", "intrins", "height", "width", "frame_indices"}
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"VIPE camera artifact is missing fields: {', '.join(missing)}")
        c2w = np.asarray(archive["c2w"], dtype=np.float32)
        intrins = np.asarray(archive["intrins"], dtype=np.float32)
        height = int(archive["height"])
        width = int(archive["width"])
        indices = np.asarray(archive["frame_indices"])
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) == 0:
        raise ValueError("VIPE c2w must have shape (N, 4, 4)")
    if intrins.shape != (len(c2w), 4):
        raise ValueError("VIPE intrins must have shape (N, 4)")
    if not np.array_equal(indices, np.arange(len(c2w))):
        raise ValueError("VIPE frame_indices must be contiguous from zero for the prepared video")
    if not np.isfinite(c2w).all() or not np.isfinite(intrins).all():
        raise ValueError("VIPE cameras must contain finite values")
    if (intrins[:, :2] < 0).all():
        # Rotate the camera frame by 180 degrees to preserve projection with positive focal lengths.
        c2w = c2w @ np.diag([-1, -1, 1, 1]).astype(np.float32)
        intrins = intrins.copy()
        intrins[:, :2] *= -1
    if height <= 0 or width <= 0 or (intrins[:, :2] <= 0).any():
        raise ValueError("VIPE camera dimensions and focal lengths must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "cameras.npz"
    np.savez_compressed(
        target,
        w2c=np.linalg.inv(c2w),
        intrins=intrins,
        height=np.int64(height),
        width=np.int64(width),
        focal=np.float32(np.mean(intrins[:, :2])),
    )
    return target


def _copy_public_camera(source: Path, target: Path) -> None:
    import numpy as np

    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source) as archive:
        required = {"w2c", "intrins", "height", "width", "focal"}
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Dyn-HaMR camera file is missing fields: {', '.join(missing)}")
        w2c = np.asarray(archive["w2c"])
        intrins = np.asarray(archive["intrins"])
        if w2c.ndim != 3 or w2c.shape[1:] != (4, 4) or len(w2c) == 0:
            raise ValueError("Dyn-HaMR camera w2c must have shape (N, 4, 4)")
        if intrins.shape != (len(w2c), 4):
            raise ValueError("Dyn-HaMR camera intrins must have shape (N, 4)")
        if (
            not np.isfinite(w2c).all()
            or not np.isfinite(intrins).all()
            or (intrins[:, :2] <= 0).any()
        ):
            raise ValueError("Dyn-HaMR cameras must be finite with positive focal lengths")
        if not np.allclose(w2c[:, 3], [0, 0, 0, 1]):
            raise ValueError("Dyn-HaMR camera w2c must contain homogeneous transforms")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _select_result(output_root: Path, phase: str) -> Path:
    pattern = (
        "**/prior/*_prior_results.npz" if phase == "prior" else "**/smooth_fit/*_world_results.npz"
    )
    candidates = sorted(output_root.glob(pattern))
    if not candidates:
        raise FileNotFoundError(f"Dyn-HaMR produced no {phase} result under {output_root}")
    return candidates[-1]


def _load_result(path: Path) -> dict[str, Any]:
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    missing = sorted({"trans", "root_orient", "pose_body", "betas", "is_right"} - data.keys())
    if missing:
        raise ValueError(f"Dyn-HaMR result is missing fields: {', '.join(missing)}")
    trans = np.asarray(data["trans"])
    is_right = np.asarray(data["is_right"])
    if trans.ndim != 3 or trans.shape[-1] != 3 or not np.isfinite(trans).all():
        raise ValueError("Dyn-HaMR trans has an invalid shape")
    track_count, frame_count = trans.shape[:2]
    if not track_count or not frame_count:
        raise ValueError("Dyn-HaMR result contains no tracks or frames")
    if is_right.shape == (track_count,):
        is_right = np.broadcast_to(is_right[:, None], (track_count, frame_count))
    if is_right.shape != (track_count, frame_count):
        raise ValueError("Dyn-HaMR is_right must have shape (B, T)")
    if not np.isin(is_right, [0, 1]).all() or not (is_right == is_right[:, :1]).all():
        raise ValueError("Dyn-HaMR is_right must be constant and binary within each track")
    track_info = _load_track_info(path)
    hands: dict[str, dict[str, Any]] = {
        "left": {"present": False, "valid_frame_count": 0, "track_ids": []},
        "right": {"present": False, "valid_frame_count": 0, "track_ids": []},
    }
    visible_frames: dict[str, set[int]] = {"left": set(), "right": set()}
    for index in range(track_count):
        side = "right" if is_right[index, 0] else "left"
        track_id, visible = _track_visibility(track_info, index, frame_count)
        hands[side]["present"] = True
        visible_frames[side].update(visible)
        hands[side]["valid_frame_count"] = len(visible_frames[side])
        hands[side]["track_ids"].append(track_id)
    return {
        "num_frames": int(frame_count),
        "hands": hands,
        "source_method": "dynhamer_public",
        "rotation_representation": "axis_angle",
    }


def _project_optimized_joints(
    joints: Any, camera_rotation: Any, camera_translation: Any, intrinsics: Any
) -> Any:
    import numpy as np

    joints = np.asarray(joints, dtype=np.float32)
    if joints.ndim != 4 or joints.shape[-1] != 3:
        raise ValueError("Optimized hand joints must have shape (hands, frames, joints, 3)")
    hands, frames = joints.shape[:2]
    rotation = np.asarray(camera_rotation, dtype=np.float32)
    translation = np.asarray(camera_translation, dtype=np.float32)
    camera = np.asarray(intrinsics, dtype=np.float32)
    if rotation.shape == (frames, 3, 3):
        rotation = np.broadcast_to(rotation, (hands, frames, 3, 3))
    if translation.shape == (frames, 3):
        translation = np.broadcast_to(translation, (hands, frames, 3))
    if camera.shape in {(4,), (frames, 4)}:
        camera = np.broadcast_to(camera, (hands, frames, 4))
    if (
        rotation.shape != (hands, frames, 3, 3)
        or translation.shape != (hands, frames, 3)
        or camera.shape != (hands, frames, 4)
    ):
        raise ValueError("Optimized hand camera arrays do not match the result frames")
    position = np.einsum("btij,btnj->btni", rotation, joints) + translation[:, :, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        points = position[..., :2] / position[..., 2:3]
    points = points * camera[:, :, None, :2] + camera[:, :, None, 2:]
    points[position[..., 2] <= 0] = np.nan
    return points


def _write_world_joints_from_result(
    result_path: Path, runtime_root: Path, checkpoint_root: Path
) -> tuple[Any, list[bool]]:
    """Persist the overlay's 21 world landmarks and return their image projections."""
    import numpy as np
    import torch

    sys.path.insert(0, str(runtime_root))
    body_model = import_module("body_model")

    with np.load(result_path, allow_pickle=False) as archive:
        required = {
            "trans",
            "root_orient",
            "pose_body",
            "betas",
            "is_right",
            "cam_R",
            "cam_t",
            "intrins",
        }
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError(f"Dyn-HaMR result cannot render optimized joints: {missing}")
        data = {name: np.asarray(archive[name]) for name in archive.files}
    trans = np.asarray(data["trans"], dtype=np.float32)
    orientation = np.asarray(data["root_orient"], dtype=np.float32)
    pose = np.asarray(data["pose_body"], dtype=np.float32)
    betas = np.asarray(data["betas"], dtype=np.float32)
    handedness = np.asarray(data["is_right"], dtype=np.float32)
    hands, frames = trans.shape[:2]
    if pose.shape == (hands, frames, 15, 3):
        pose = pose.reshape(hands, frames, 45)
    if orientation.shape != (hands, frames, 3) or pose.shape != (hands, frames, 45):
        raise ValueError("Dyn-HaMR pose arrays do not match optimized hand frames")
    if betas.ndim == 3 and betas.shape[:2] == (hands, frames):
        betas = betas[:, 0]
    if betas.ndim != 2 or betas.shape[0] != hands:
        raise ValueError("Dyn-HaMR betas must have one shape vector per hand")
    if handedness.shape == (hands,):
        handedness = np.broadcast_to(handedness[:, None], (hands, frames))
    if handedness.shape != (hands, frames):
        raise ValueError("Dyn-HaMR handedness must match optimized hand frames")

    chunk_frames = 32
    mano = body_model.MANO(
        batch_size=hands * chunk_frames,
        model_path=str(checkpoint_root / "data" / "mano"),
        gender="neutral",
        num_hand_joints=15,
        mean_params=str(checkpoint_root / "data" / "mano_mean_params.npz"),
        create_body_pose=False,
        pose2rot=True,
    ).eval()
    joints: list[Any] = []
    with torch.no_grad():
        for start in range(0, frames, chunk_frames):
            end = min(start + chunk_frames, frames)
            indices = list(range(start, end))
            if len(indices) == 1:
                indices.insert(0, max(0, start - 1))
            result = body_model.run_mano(
                mano,
                torch.from_numpy(trans[:, indices]),
                torch.from_numpy(orientation[:, indices]),
                torch.from_numpy(pose[:, indices]),
                torch.from_numpy(handedness[:, indices]),
                torch.from_numpy(betas),
            )["joints"].numpy()
            joints.append(result[:, -(end - start) :])
    world = np.concatenate(joints, axis=1).astype(np.float32)
    if world.shape != (hands, frames, 21, 3) or not np.isfinite(world).all():
        raise ValueError(
            "Optimized world hand joints must have finite shape (hands, frames, 21, 3)"
        )
    points = _project_optimized_joints(world, data["cam_R"], data["cam_t"], data["intrins"])
    np.savez_compressed(result_path, **{**data, "joints_world": world})
    return points, [bool(value) for value in handedness[:, 0]]


def _write_keypoints_video(
    source: Path,
    destination: Path,
    points: Any,
    visibility: list[set[int]],
    start_frame: int,
    is_right: list[bool],
) -> None:
    import cv2
    import numpy as np

    from recipe.common.model_assets.hand_runtime import draw_hand_keypoints, prepared_video_info

    frame_count, width, height, fps = prepared_video_info(source)
    hands, frames, joints, coordinates = points.shape
    if (
        coordinates != 2
        or joints != 21
        or len(visibility) != hands
        or len(is_right) != hands
        or start_frame < 0
        or start_frame + frames > frame_count
    ):
        raise ValueError("Optimized hand keypoints do not align with the prepared video")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp.mp4")
    capture = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Cannot open prepared video or hand keypoints video writer")
    written = 0
    try:
        for frame_index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Prepared video ended at frame {frame_index}/{frame_count}")
            offset = frame_index - start_frame
            if 0 <= offset < frames:
                for hand in range(hands):
                    if offset not in visibility[hand]:
                        continue
                    hand_points = points[hand, offset]
                    valid = (
                        np.isfinite(hand_points).all(axis=1)
                        & (hand_points[:, 0] >= 0)
                        & (hand_points[:, 0] < width)
                        & (hand_points[:, 1] >= 0)
                        & (hand_points[:, 1] < height)
                    )
                    draw_hand_keypoints(frame, hand_points, valid, is_right=is_right[hand])
            writer.write(frame)
            written += 1
    finally:
        capture.release()
        writer.release()
    if written != frame_count:
        temporary.unlink(missing_ok=True)
        raise ValueError("Hand keypoints video has an incomplete frame sequence")
    temporary.replace(destination)


def _load_track_info(result_path: Path) -> dict[str, Any]:
    candidate = _track_info_path(result_path)
    value = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("tracks"), dict):
        raise ValueError("Dyn-HaMR track_info must contain tracks")
    return value


def _track_info_path(result_path: Path) -> Path:
    candidate = result_path.parents[1] / "track_info.json"
    if not candidate.is_file():
        raise FileNotFoundError(f"Dyn-HaMR result is missing track_info.json: {candidate}")
    return candidate


def _track_visibility(
    track_info: Mapping[str, Any], index: int, frame_count: int
) -> tuple[int, set[int]]:
    tracks = track_info.get("tracks", {})
    if isinstance(tracks, Mapping):
        for raw_track_id, raw_info in tracks.items():
            if isinstance(raw_info, Mapping) and raw_info.get("index") == index:
                mask = raw_info.get("vis_mask", [])
                interval = track_info.get("meta", {}).get("seq_interval")
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError("Dyn-HaMR track_info is missing seq_interval")
                start, end = interval
                if (
                    start < 0
                    or end - start != frame_count
                    or not isinstance(mask, list)
                    or (len(mask) != frame_count and len(mask) < end)
                ):
                    raise ValueError("Dyn-HaMR track visibility does not match seq_interval")
                selected = mask if len(mask) == frame_count else mask[start:end]
                visible = {offset for offset, value in enumerate(selected) if value > 0}
                track_id = int(raw_track_id)
                return track_id, visible
    raise ValueError(f"Dyn-HaMR track_info is missing result track index {index}")


def _git_commit(repository: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def _redact_command(command: list[str], *, replacements: Mapping[str, str]) -> list[str]:
    return [_replace_all(value, replacements) for value in command[2:]]


def _replace_all(value: str, replacements: Mapping[str, str]) -> str:
    for source, replacement in replacements.items():
        value = value.replace(source, replacement)
    return value


def _parse_bool(value: str) -> bool:
    if value not in {"true", "false"}:
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--sam3-checkpoint", required=True)
    parser.add_argument(
        "--detection-confidence-threshold",
        type=float,
        default=_DEFAULT_DETECTION_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--camera-backend",
        choices=("vipe_artifact", "vipe", "droid", "provided"),
        required=True,
    )
    parser.add_argument("--camera-path")
    parser.add_argument("--intrinsics-path")
    parser.add_argument("--prior-config-path")
    parser.add_argument("--description", default="")
    parser.add_argument("--track-ids", required=True)
    parser.add_argument("--static-camera", type=_parse_bool, required=True)
    parser.add_argument("--run-prior", type=_parse_bool, required=True)
    parser.add_argument("--result-phase", choices=("prior", "smooth"), required=True)
    parser.add_argument("--mano-postprocess", action="store_true")
    parser.add_argument("--hydra-override", action="append", default=[])
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--result", required=True)
    return parser


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--public-script":
        _public_entry(Path(sys.argv[2]), sys.argv[3:])
    else:
        args = _parser().parse_args()
        payload = run_worker(args)
        Path(args.result).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    raise SystemExit(0)


TrackIds: TypeAlias = str | tuple[int, ...]
DynHamerInference: TypeAlias = Callable[
    [
        Path,
        Path | None,
        str,
        float,
        str,
        TrackIds,
        bool,
        bool,
        str,
        Sequence[str],
        Path | None,
        Path | None,
        str,
        Path,
    ],
    Mapping[str, Any],
]
DynHamerBackendFactory: TypeAlias = Callable[[str, str, str], DynHamerInference]
_CAMERA_BACKENDS = frozenset({"vipe_artifact", "vipe", "droid", "provided"})
_MANAGED_OVERRIDE_PREFIXES = (
    "data",
    "gpu",
    "is_static",
    "run_prior",
    "run_opt",
    "run_vis",
    "log_root",
    "hydra",
    "paths",
    "HMP.config",
    "HMP.vid_path",
    "MANO",
    "fps",
)


@component(
    name="dynhamer_hand_pose",
    kind=ComponentKind.OPERATOR,
    inject=(
        "media_accessor_factory",
        "artifact_store_factory",
        "source_stores_factory",
        "python_executable",
        "repository_root",
        "checkpoint_root",
    ),
    runtime=StageRuntimeSpec(
        contract_version=1,
        models=(sam3_hand.sam3_model_asset(),),
        # The asset is prepared by the worker, but the packages belong to the
        # selected Dyn-HaMR interpreter and are checked there.
        code_dependencies=(sam3_hand.Sam3HandDetector,),
    ),
)
class DynHamerHandPoseOperator(PreinstalledRuntime, Operator):
    """Run public Dyn-HaMR in an isolated subprocess owned by one Ray actor."""

    validate_runtime_bindings = staticmethod(validate_dynhamer_bindings)

    @classmethod
    def configuration_resources(cls, parameters: Mapping[str, Any]) -> StageResources:
        return StageResources(cpus=1, gpu_memory_gb=float(parameters.get("gpu_memory_gb", 16)))

    @staticmethod
    def validate_configuration(
        *,
        stream: str | None = None,
        camera_backend: str = "vipe_artifact",
        camera_path: str | None = None,
        intrinsics_path: str | None = None,
        prior_config_path: str | None = None,
        fps: float | None = None,
        track_ids: str | Sequence[int] = "all",
        static_camera: bool = False,
        run_prior: bool = True,
        result_phase: str = "smooth",
        hydra_overrides: Sequence[str] = (),
        detection_confidence_threshold: float = _DEFAULT_DETECTION_CONFIDENCE_THRESHOLD,
        gpu_memory_gb: float = 16,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
    ) -> tuple[TrackIds, tuple[str, ...]]:
        if stream is not None and (not isinstance(stream, str) or not stream.strip()):
            raise ValueError("stream must be a non-empty string or null")
        if camera_backend not in _CAMERA_BACKENDS:
            raise ValueError(f"camera_backend must be one of {sorted(_CAMERA_BACKENDS)}")
        requires_path = camera_backend in {"vipe", "provided"}
        if requires_path and (not isinstance(camera_path, str) or not camera_path.strip()):
            raise ValueError(f"camera_path is required for camera_backend={camera_backend!r}")
        if not requires_path and camera_path is not None:
            raise ValueError(f"camera_path must be null for camera_backend={camera_backend!r}")
        for path_value, label in (
            (intrinsics_path, "intrinsics_path"),
            (prior_config_path, "prior_config_path"),
        ):
            if path_value is not None and (
                not isinstance(path_value, str) or not path_value.strip()
            ):
                raise ValueError(f"{label} must be a non-empty path or null")
        if intrinsics_path is not None and camera_backend != "droid":
            raise ValueError("intrinsics_path is only supported with camera_backend='droid'")
        if fps is not None and (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError("fps must be a positive number or null")
        normalized_tracks = _validate_track_ids(track_ids)
        for flag, flag_name in ((static_camera, "static_camera"), (run_prior, "run_prior")):
            if not isinstance(flag, bool):
                raise TypeError(f"{flag_name} must be a boolean")
        if result_phase not in {"prior", "smooth"}:
            raise ValueError("result_phase must be 'prior' or 'smooth'")
        if result_phase == "prior" and not run_prior:
            raise ValueError("result_phase='prior' requires run_prior=true")
        overrides = _validate_hydra_overrides(hydra_overrides)
        if (
            isinstance(detection_confidence_threshold, bool)
            or not isinstance(detection_confidence_threshold, (int, float))
            or not 0 < detection_confidence_threshold <= 1
        ):
            raise ValueError("detection_confidence_threshold must be in (0, 1]")
        if (
            isinstance(gpu_memory_gb, bool)
            or not isinstance(gpu_memory_gb, (int, float))
            or gpu_memory_gb <= 0
        ):
            raise ValueError("gpu_memory_gb must be positive")
        if media_accessor_factory is not None and not callable(media_accessor_factory):
            raise TypeError("media_accessor_factory must be callable or null")
        if artifact_store_factory is not None and not callable(artifact_store_factory):
            raise TypeError("artifact_store_factory must be callable or null")
        if source_stores_factory is not None and not callable(source_stores_factory):
            raise TypeError("source_stores_factory must be callable or null")
        return (normalized_tracks, overrides)

    def __init__(
        self,
        *,
        repository_root: str,
        checkpoint_root: str,
        stream: str | None = None,
        python_executable: str = "python",
        camera_backend: str = "vipe_artifact",
        camera_path: str | None = None,
        intrinsics_path: str | None = None,
        prior_config_path: str | None = None,
        fps: float | None = None,
        track_ids: str | Sequence[int] = "all",
        static_camera: bool = False,
        run_prior: bool = True,
        result_phase: str = "smooth",
        hydra_overrides: Sequence[str] = (),
        detection_confidence_threshold: float = _DEFAULT_DETECTION_CONFIDENCE_THRESHOLD,
        gpu_memory_gb: float = 16,
        media_accessor_factory: Callable[[], MediaAccessor] | None = None,
        artifact_store_factory: Callable[[], ArtifactStore] | None = None,
        source_stores_factory: Callable[[], StoreSet] | None = None,
        _backend_factory: DynHamerBackendFactory | None = None,
    ) -> None:
        self.validate_runtime_bindings(
            repository_root=repository_root,
            checkpoint_root=checkpoint_root,
            python_executable=python_executable,
        )
        (normalized_tracks, overrides) = self.validate_configuration(
            stream=stream,
            camera_backend=camera_backend,
            camera_path=camera_path,
            intrinsics_path=intrinsics_path,
            prior_config_path=prior_config_path,
            fps=fps,
            track_ids=track_ids,
            static_camera=static_camera,
            run_prior=run_prior,
            result_phase=result_phase,
            hydra_overrides=hydra_overrides,
            detection_confidence_threshold=detection_confidence_threshold,
            gpu_memory_gb=gpu_memory_gb,
            media_accessor_factory=media_accessor_factory,
            artifact_store_factory=artifact_store_factory,
            source_stores_factory=source_stores_factory,
        )

        super().__init__(
            name="dynhamer_hand_pose",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=True,
                allows_retry=True,
            ),
            resources=StageResources(cpus=1, gpu_memory_gb=float(gpu_memory_gb)),
            fusion_barrier=True,
        )
        self.stream = stream.strip() if stream is not None else None
        self.python_executable = python_executable
        self.repository_root = repository_root
        self.checkpoint_root = checkpoint_root
        self.camera_backend = camera_backend
        self.camera_path = camera_path
        self.intrinsics_path = intrinsics_path
        self.prior_config_path = prior_config_path
        self.fps = float(fps) if fps is not None else None
        self.track_ids = normalized_tracks
        self.static_camera = static_camera
        self.run_prior = run_prior
        self.result_phase = result_phase
        self.hydra_overrides = overrides
        self.detection_confidence_threshold = float(detection_confidence_threshold)
        self._media_accessor_factory = media_accessor_factory
        self._artifact_store_factory = artifact_store_factory
        self._artifact_store: ArtifactStore | None = None
        self._source_stores_factory = source_stores_factory
        self._source_stores: StoreSet | None = None
        self._backend_factory = _backend_factory
        self._media_accessor: MediaAccessor | None = None
        self._infer: DynHamerInference | None = None

    def _required_files(self, repository: Path, checkpoints: Path) -> dict[str, Path]:
        code = [
            "dyn-hamr/run_opt.py",
            "dyn-hamr/confs/config.yaml",
            "dyn-hamr/confs/data/video_driod.yaml",
            "dyn-hamr/confs/optim.yaml",
            _HAMER_ENTRY,
            "dyn-hamr/HMP/fitting.py",
            "dyn-hamr/HMP/mano.yaml",
        ]
        assets = [
            "data/mano/MANO_RIGHT.pkl",
            "data/mano_mean_params.npz",
            "hamer_ckpts/checkpoints/hamer.ckpt",
            "hamer_ckpts/model_config.yaml",
        ]
        if self.camera_backend == "droid":
            assets.append("droid.pth")
            code.append("third-party/DROID-SLAM/droid_slam/droid.py")
        files = {f"checkout/{name}": repository / name for name in code}
        if self.run_prior:
            prior_config = (
                Path(self.prior_config_path).expanduser()
                if self.prior_config_path
                else repository / "dyn-hamr" / "HMP" / "hmp_config.yaml"
            )
            files["prior/config"] = prior_config
            if prior_config.is_file():
                assets.extend(
                    path.relative_to(checkpoints).as_posix()
                    for path in _prior_assets(checkpoints, prior_config)
                )
        files.update({f"weights/{name}": checkpoints / name for name in assets})
        return files

    def runtime_files(self) -> dict[str, Path]:
        from recipe.govern.stages.operators.mano_visualization import mano_worker_source_files

        repository = Path(self.repository_root)
        checkpoints = checkpoint_root_path(Path(self.checkpoint_root))
        files = self._required_files(repository, checkpoints)
        files["curator/model_worker.py"] = Path(model_worker.__file__)
        files["curator/dynhamer_hand_pose.py"] = Path(__file__)
        files["curator/hand_runtime.py"] = Path(hand_runtime.__file__)
        files["curator/sam3_hand.py"] = Path(sam3_hand.__file__)
        files.update(mano_worker_source_files())
        for path in source_files(repository):
            name = path.relative_to(repository).as_posix()
            if name == "dyn-hamr/HMP/hmp_config.yaml":
                continue  # Only the selected prior config is an input.
            if self.camera_backend != "droid" and name.startswith("third-party/DROID-SLAM/"):
                continue
            files[f"checkout/{name}"] = path
        bmc = list((checkpoints / "BMC").glob("*.npy"))
        if bmc and (self.hydra_overrides or not _default_disables_bmc(repository)):
            files.update({f"weights/BMC/{path.name}": path for path in bmc})
        return files

    def setup_on_node(self) -> None:
        self.verify_runtime_revision()
        if self._media_accessor_factory is not None:
            self._media_accessor = self._media_accessor_factory()
        if self._backend_factory is not None:
            return
        if self._artifact_store_factory is None:
            raise RuntimeError("Dyn-HaMR requires artifact_store_factory for durable full outputs")
        required = self._required_files(
            Path(self.repository_root), checkpoint_root_path(Path(self.checkpoint_root))
        )
        missing = [
            str(path)
            for path in required.values()
            if not path.is_file() or path.stat().st_size == 0
        ]
        with ExitStack() as stack:
            environment = None
            if shutil.which(self.python_executable) is None:
                missing.insert(0, self.python_executable)
            else:
                environment = stack.enter_context(model_runtime_environment(self.python_executable))
                if shutil.which("ffmpeg", path=environment["PATH"]) is None:
                    missing.append("ffmpeg in the Dyn-HaMR environment PATH")
            if missing:
                raise RuntimeError("Dyn-HaMR public runtime is incomplete: " + ", ".join(missing))
            _adapt_hamer_entry(required[f"checkout/{_HAMER_ENTRY}"])
            check_dependencies(sam3_hand.SAM3_DEPENDENCIES, python=self.python_executable)
            assert environment is not None
            completed = subprocess.run(
                [
                    self.python_executable,
                    "-c",
                    "import hydra, numpy, torch, cv2, scipy, yaml; "
                    "import smplx, pytorch_lightning, pyrender; "
                    "from sam3.model_builder import build_sam3_image_model; "
                    "from sam3.model.sam3_image_processor import Sam3Processor",
                ],
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout)[-4000:]
            raise RuntimeError(f"Dyn-HaMR Python dependency preflight failed: {detail}")

    def setup(self) -> None:
        if self._backend_factory is None and self._artifact_store_factory is None:
            raise RuntimeError("Dyn-HaMR requires artifact_store_factory for durable full outputs")
        if self._artifact_store_factory is not None:
            self._artifact_store = self._artifact_store_factory()
        if self._source_stores_factory is not None:
            self._source_stores = self._source_stores_factory()
        if self._backend_factory is not None:
            self._infer = self._backend_factory(
                self.python_executable, self.repository_root, self.checkpoint_root
            )
            return
        self._infer = _create_dynhamer_backend(
            self.python_executable,
            self.repository_root,
            self.checkpoint_root,
            self.runtime.model_path("sam3", "sam3.pt"),
            self.detection_confidence_threshold,
        )

    def process_episode(self, episode: Episode) -> None:
        if self._infer is None:
            raise RuntimeError("dynhamer_hand_pose setup() must run before processing")
        stream = self.stream
        if stream is None:
            candidates = semantic_streams(episode, "main")
            stream = candidates[0] if candidates else next(iter(sorted(episode.media)), None)
        if stream is None:
            raise DataInvariantError("dynhamer_hand_pose requires one video stream")
        try:
            with (
                tempfile.TemporaryDirectory(prefix="recipe-dynhamer-") as raw_work_dir,
                ExitStack() as stack,
            ):
                output_dir = Path(raw_work_dir)
                camera_path = self._camera_input(episode, stream, output_dir / "camera", stack)
                intrinsics_path = (
                    stack.enter_context(
                        materialize_input_file(self.intrinsics_path, self._source_stores)
                    )
                    if self.intrinsics_path
                    else None
                )
                if self.camera_backend == "vipe_artifact":
                    stream_record, vipe_files = _vipe_stream(episode, stream)
                    if stream_record.get("camera_type") != "pinhole":
                        raise ValueError("Dyn-HaMR requires pinhole VIPE cameras")
                    vipe_fps = _validated_fps(stream_record.get("fps"), "VIPE prepared video fps")
                    actual_fps = vipe_fps if self.fps is None else self.fps
                    if vipe_fps != actual_fps:
                        raise ValueError("VIPE prepared video fps must equal Dyn-HaMR fps")
                    video_record = _named_file(vipe_files, stream_record.get("prepared_video"))
                    video = stack.enter_context(
                        materialize_operator_file(video_record, self._artifact_store)
                    )
                else:
                    actual_fps = self.fps if self.fps is not None else _episode_fps(episode)
                    video = stack.enter_context(
                        acquire_video_path(episode, stream, self._media_accessor, source_only=True)
                    )
                description = str(episode.metadata.get("task_description", ""))
                if not description:
                    instructions = episode.fields.get("instructions", "")
                    description = instructions if isinstance(instructions, str) else ""
                raw = self._infer(
                    video,
                    camera_path,
                    episode.episode_uid,
                    actual_fps,
                    self.camera_backend,
                    self.track_ids,
                    self.static_camera,
                    self.run_prior,
                    self.result_phase,
                    self.hydra_overrides,
                    intrinsics_path,
                    Path(self.prior_config_path).expanduser() if self.prior_config_path else None,
                    description,
                    output_dir / "output",
                )
                _validate_dynhamer_result(raw)
                files = publish_operator_files(_output_files(raw), self._artifact_store)
        except (DataInvariantError, OSError, RuntimeError, ValueError) as error:
            message = str(error)
            no_tracks = "TRACK IDS []" in message and "batch_size=0" in message
            store_operator_result(
                episode,
                self.name,
                {
                    "success": False,
                    "skipped": no_tracks,
                    "reason": "no_valid_hand_tracks" if no_tracks else None,
                    "stream": stream,
                    "camera_backend": self.camera_backend,
                    "result_phase": self.result_phase,
                    "num_frames": 0,
                    "hands_present": [],
                    "error_message": "" if no_tracks else message,
                },
            )
            episode.add_tag("hand_pose_evaluated", stage_name=self.name)
            episode.record_attribute("hand_pose_frame_count", 0, stage_name=self.name)
            if no_tracks:
                episode.record_attribute("hand_pose_hand_count", 0, stage_name=self.name)
                episode.record_passed(self.name, "skipped=no_valid_hand_tracks")
            else:
                episode.mark_failed(self.name, message)
            return

        effective_config = {
            "stream": stream,
            "python_executable": self.python_executable,
            "repository_root": self.repository_root,
            "checkpoint_root": self.checkpoint_root,
            "camera_backend": self.camera_backend,
            "camera_path": self.camera_path,
            "intrinsics_path": self.intrinsics_path,
            "prior_config_path": self.prior_config_path,
            "fps": actual_fps,
            "track_ids": self.track_ids,
            "static_camera": self.static_camera,
            "run_prior": self.run_prior,
            "result_phase": self.result_phase,
            "hydra_overrides": list(self.hydra_overrides),
            "runtime_identity": dict(raw.get("runtime_identity", {})),
            "command_args": list(raw.get("command_args", [])),
        }
        digest = hashlib.sha256(
            json.dumps(effective_config, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        hands = raw["hands"]
        hands_present = sorted(
            side
            for side, payload in hands.items()
            if isinstance(payload, Mapping) and payload.get("present") is True
        )
        store_operator_result(
            episode,
            self.name,
            {
                "success": True,
                "stream": stream,
                "camera_backend": self.camera_backend,
                "result_phase": self.result_phase,
                "num_frames": int(raw["num_frames"]),
                "hands_present": hands_present,
                "effective_config_sha256": digest,
                "error_message": "",
            },
        )
        episode.add_tag("hand_pose_evaluated", stage_name=self.name)
        episode.add_tag("hand_pose_available", stage_name=self.name)
        for side in hands_present:
            episode.add_tag(f"{side}_hand_present", stage_name=self.name)
        episode.record_attribute(
            "hand_pose_frame_count", int(raw["num_frames"]), stage_name=self.name
        )
        episode.record_attribute("hand_pose_hand_count", len(hands_present), stage_name=self.name)
        store_operator_artifact(
            episode,
            self.name,
            {
                "manifest": {
                    "effective_config": effective_config,
                    "effective_config_sha256": digest,
                },
                "hands": hands,
                "outputs": dict(raw["outputs"]),
                "files": files,
            },
            artifact_store=self._artifact_store,
        )
        episode.record_passed(self.name, f"hands_present={','.join(hands_present) or 'none'}")

    def _camera_input(
        self, episode: Episode, stream: str, output_dir: Path, stack: ExitStack
    ) -> Path | None:
        if self.camera_backend == "vipe_artifact":
            import numpy as np

            record, _ = _vipe_stream(episode, stream)
            content = read_operator_file(_vipe_pose_record(episode, stream), self._artifact_store)
            camera = _write_vipe_camera_input(content, output_dir)
            with np.load(camera, allow_pickle=False) as archive:
                if record.get("expected_frame_count") != len(archive["w2c"]):
                    raise ValueError("VIPE camera count must match expected_frame_count")
            return camera
        if self.camera_backend == "provided":
            assert self.camera_path is not None
            return stack.enter_context(
                materialize_input_file(self.camera_path, self._source_stores)
            )
        if self.camera_backend == "vipe":
            assert self.camera_path is not None
            for name in (
                f"pose/{episode.episode_uid}.npz",
                f"intrinsics/{episode.episode_uid}.npz",
                f"intrinsics/{episode.episode_uid}_camera.txt",
            ):
                with materialize_input_file(
                    self.camera_path.rstrip("/") + "/" + name, self._source_stores
                ) as source:
                    destination = output_dir / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
            return output_dir
        return None


def _validate_track_ids(value: str | Sequence[int]) -> TrackIds:
    if value == "all":
        return "all"
    if isinstance(value, str) and re.fullmatch(r"longest-[1-9][0-9]*", value):
        return value
    if isinstance(value, (str, bytes)):
        raise ValueError("track_ids must be 'all' or a sequence of non-negative integers")
    tracks = tuple(value)
    if not tracks or any(
        isinstance(track, bool) or not isinstance(track, int) or track < 0 for track in tracks
    ):
        raise ValueError("track_ids must be 'all' or a sequence of non-negative integers")
    if len(set(tracks)) != len(tracks):
        raise ValueError("track_ids must not contain duplicates")
    return tracks


def _validate_hydra_overrides(overrides: Sequence[str]) -> tuple[str, ...]:
    if isinstance(overrides, (str, bytes)):
        raise ValueError("hydra_overrides must be a sequence of strings")
    normalized: list[str] = []
    for override in overrides:
        if not isinstance(override, str) or not override.strip() or "=" not in override:
            raise ValueError("hydra_overrides must contain non-empty key=value strings")
        value = override.strip()
        key = value.split("=", 1)[0].lstrip("+~")
        if re.search(r"password|credential|secret|token|api[_-]?key", key, re.IGNORECASE):
            raise ValueError("Hydra overrides must not contain credentials")
        if any(
            key == prefix or key.startswith(prefix + ".") for prefix in _MANAGED_OVERRIDE_PREFIXES
        ):
            raise ValueError(f"Hydra override {key!r} is managed by Curator")
        if key.split(".", 1)[0] not in {
            "optim",
            "model",
            "seed",
            "exp_name",
            "temporal_smooth",
            "HMP",
            "overwrite",
            "vis",
        }:
            raise ValueError(f"Hydra override {key!r} is not a supported public Dyn-HaMR setting")
        if "${oc.env:" in value:
            raise ValueError("Hydra overrides must not interpolate environment secrets")
        normalized.append(value)
    return tuple(normalized)


def _episode_fps(episode: Episode) -> float:
    return _validated_fps(episode.metadata.get("fps"), "episode fps")


def _validated_fps(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise DataInvariantError(f"{label} must be a finite positive number")
    return float(value)


def _vipe_pose_record(episode: Episode, stream: str) -> Mapping[str, object]:
    stream_record, files = _vipe_stream(episode, stream)
    return _named_file(files, stream_record.get("pose_file"))


def _vipe_stream(episode: Episode, stream: str) -> tuple[Mapping[str, Any], list[Any]]:
    artifacts = episode.metadata.get("operator_artifacts", {})
    matches = (
        [
            value
            for name, value in artifacts.items()
            if isinstance(name, str) and name.rsplit(".", 1)[-1] == "vipe_camera_pose"
        ]
        if isinstance(artifacts, Mapping)
        else []
    )
    if len(matches) > 1:
        raise DataInvariantError("Dyn-HaMR requires an unambiguous VIPE artifact producer")
    vipe = matches[0] if matches else None
    if not isinstance(vipe, Mapping):
        raise DataInvariantError("Dyn-HaMR camera_backend=vipe_artifact requires VIPE output")
    stream_records = vipe.get("streams")
    files = vipe.get("files")
    if not isinstance(stream_records, list) or not isinstance(files, list):
        raise DataInvariantError("VIPE artifact is missing streams or files")
    stream_record = next(
        (
            item
            for item in stream_records
            if isinstance(item, Mapping) and item.get("stream") == stream
        ),
        None,
    )
    if stream_record is None or not isinstance(stream_record.get("pose_file"), str):
        raise DataInvariantError(f"VIPE artifact has no pose file for stream {stream!r}")
    media = episode.media.get(stream)
    if media is None or stream_record.get("source_ref") != media.source_ref.to_dict():
        raise DataInvariantError("VIPE source_ref does not match the current Episode media stream")
    return stream_record, files


def _named_file(files: list[Any], name: object) -> Mapping[str, object]:
    if not isinstance(name, str):
        raise DataInvariantError("VIPE artifact is missing the exact prepared video or pose file")
    record = next(
        (item for item in files if isinstance(item, Mapping) and item.get("name") == name),
        None,
    )
    if record is None:
        raise DataInvariantError(f"VIPE artifact file {name!r} is missing")
    return record


def _default_disables_bmc(repository: Path) -> bool:
    """Only exclude BMC statistics when the deployed config explicitly disables the loss."""
    yaml = import_module("yaml")
    configs = repository / "dyn-hamr/confs"
    main = yaml.safe_load((configs / "config.yaml").read_text(encoding="utf-8"))
    if not isinstance(main, Mapping) or "optim" in main:
        return False
    defaults = main.get("defaults")
    if not isinstance(defaults, list) or defaults[-2:] != ["optim", "_self_"]:
        return False
    value: object = yaml.safe_load((configs / "optim.yaml").read_text(encoding="utf-8"))
    for key in ("optim", "loss_weights", "bio"):
        if not isinstance(value, Mapping):
            return False
        value = value.get(key)
    return value == [0, 0, 0]


def _prior_assets(checkpoints: Path, config_path: Path) -> list[Path]:
    yaml = import_module("yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping) or not isinstance(config.get("data"), Mapping):
        raise ValueError("prior_config_path must be a public HMP config containing data")
    data = config["data"]
    if not all(name in data for name in ("gender", "clip_length", "fps")):
        raise ValueError("HMP data config must specify gender, clip_length and fps")
    suffix = f"{data['gender']}-{data['clip_length']}-{data['fps']}fps.pt"
    model = checkpoints / "hmp_model" / "results" / "model"
    assets = [model / name for name in ("local_encoder.pth", "nemf.pth")]
    if data.get("root_transform"):
        assets.append(model / "global_encoder.pth")
    return assets + [checkpoints / "hmp_model" / f"{kind}-{suffix}" for kind in ("mean", "std")]


def _validate_dynhamer_result(result: Mapping[str, Any]) -> None:
    frame_count = result.get("num_frames")
    if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count <= 0:
        raise ValueError("Dyn-HaMR result num_frames must be a positive integer")
    if not isinstance(result.get("hands"), Mapping):
        raise ValueError("Dyn-HaMR result hands must be a mapping")
    files = _output_files(result)
    outputs = result.get("outputs")
    required = {"result_file", "track_info_file", "model_data_prefix"}
    optional = {
        "keypoints_video_file",
        "mano_raw_200d_file",
        "mano_smoothed_200d_file",
        "mano_visualization_video_file",
        "mano_visualization_report_file",
    }
    if (
        not isinstance(outputs, Mapping)
        or not required.issubset(outputs)
        or set(outputs) - required - optional
    ):
        raise ValueError("Dyn-HaMR result outputs descriptor is invalid")
    if any(not isinstance(value, str) or not value for value in outputs.values()):
        raise ValueError("Dyn-HaMR output descriptor values must be non-empty strings")
    for key, name in outputs.items():
        if key == "model_data_prefix":
            continue
        if name not in files:
            raise ValueError(f"Dyn-HaMR output descriptor references missing file: {name}")


def _output_files(result: Mapping[str, Any]) -> Mapping[str, Path | bytes]:
    files = result.get("output_files")
    if not isinstance(files, Mapping) or not files:
        raise ValueError("Dyn-HaMR result output_files must be a non-empty mapping")
    for name, content in files.items():
        if not isinstance(name, str) or not isinstance(content, (Path, bytes)):
            raise ValueError("Dyn-HaMR output_files must map names to paths or bytes")
    return files


def _create_dynhamer_backend(
    python_executable: str,
    repository_root: str,
    checkpoint_root: str,
    sam3_checkpoint: Path,
    detection_confidence_threshold: float,
) -> DynHamerInference:
    worker = Path(__file__)

    def infer(
        video: Path,
        camera_path: Path | None,
        sequence_id: str,
        fps: float,
        camera_backend: str,
        track_ids: TrackIds,
        static_camera: bool,
        run_prior: bool,
        result_phase: str,
        hydra_overrides: Sequence[str],
        intrinsics_path: Path | None,
        prior_config_path: Path | None,
        description: str,
        output_dir: Path,
    ) -> Mapping[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / "result.json"
        command = [
            *model_worker.worker_command(python_executable, worker),
            "--video",
            str(video),
            "--sequence-id",
            sequence_id,
            "--fps",
            str(fps),
            "--repository-root",
            repository_root,
            "--checkpoint-root",
            checkpoint_root,
            "--sam3-checkpoint",
            str(sam3_checkpoint),
            "--detection-confidence-threshold",
            str(detection_confidence_threshold),
            "--camera-backend",
            camera_backend,
            "--track-ids",
            track_ids if isinstance(track_ids, str) else "-".join(map(str, track_ids)),
            "--static-camera",
            str(static_camera).lower(),
            "--run-prior",
            str(run_prior).lower(),
            "--result-phase",
            result_phase,
            "--work-dir",
            str(output_dir),
            "--result",
            str(result_path),
            "--description",
            description,
        ]
        for flag, path in (
            ("--camera-path", camera_path),
            ("--intrinsics-path", intrinsics_path),
            ("--prior-config-path", prior_config_path),
        ):
            if path is not None:
                command.extend((flag, str(path.resolve())))
        for override in hydra_overrides:
            command.extend(("--hydra-override", override))
        with model_runtime_environment(python_executable) as environment:
            completed = subprocess.run(
                command,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout)[-12_000:]
            raise RuntimeError(f"Dyn-HaMR public worker failed ({completed.returncode}): {detail}")
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("Dyn-HaMR worker did not produce valid JSON") from error
        if not isinstance(payload, dict):
            raise RuntimeError("Dyn-HaMR worker result must be a JSON object")
        paths = payload.pop("output_file_paths", {})
        if not isinstance(paths, dict):
            raise RuntimeError("Dyn-HaMR worker output_file_paths must be a mapping")
        files = {name: Path(path) for name, path in paths.items()}
        for path in files.values():
            if not path.resolve().is_relative_to(output_dir.resolve()):
                raise ValueError("Dyn-HaMR output path escapes the episode work directory")
        payload["output_files"] = files
        return payload

    return infer
