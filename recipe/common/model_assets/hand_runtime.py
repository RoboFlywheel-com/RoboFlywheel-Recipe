"""Runtime binding and video utilities shared by the hand-model stages."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

EGL_VENDOR_CONFIG = (
    '{ "file_format_version":"1.0.0", "ICD":{ "library_path":"libEGL_nvidia.so.0" } }\n'
)


def validate_dynhamer_bindings(
    *, python_executable: str, repository_root: str, checkpoint_root: str
) -> None:
    from recipe.common.core.errors import ConfigurationError

    if not all(
        isinstance(path, str) and path.strip()
        for path in (python_executable, repository_root, checkpoint_root)
    ):
        raise ConfigurationError(
            "Dyn-HaMR requires CURATOR_DYNHAMER_PYTHON, CURATOR_DYNHAMER_ROOT, "
            "and CURATOR_DYNHAMER_CHECKPOINT_ROOT in the deployment environment"
        )


def checkpoint_root_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    return path / "_DATA" if (path / "_DATA").is_dir() else path


@contextmanager
def model_runtime_environment(python_executable: str) -> Iterator[dict[str, str]]:
    """Keep a private EGL configuration available for the model subprocess tree."""
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    environment.pop("PYTHONPATH", None)
    executable = shutil.which(python_executable)
    if executable is None:
        raise FileNotFoundError(python_executable)
    environment["PATH"] = (
        str(Path(executable).absolute().parent) + os.pathsep + environment.get("PATH", "")
    )
    environment["VIRTUAL_ENV"] = str(Path(executable).absolute().parent.parent)
    environment.setdefault("CUDA_VISIBLE_DEVICES", "0")
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    environment["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    environment["PYTHONFAULTHANDLER"] = "1"
    environment["PYOPENGL_PLATFORM"] = "egl"
    with TemporaryDirectory(prefix="curator-egl-") as directory:
        vendor_path = Path(directory) / "10_nvidia.json"
        vendor_path.write_text(EGL_VENDOR_CONFIG, encoding="utf-8")
        environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(vendor_path)
        yield environment


def prepared_video_info(path: Path) -> tuple[int, int, int, float]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot decode prepared video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count, width, height = 0, 0, 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            h, w = frame.shape[:2]
            if count and (w, h) != (width, height):
                raise ValueError("Prepared video has varying frame dimensions")
            count, width, height = count + 1, w, h
        if not count or fps <= 0:
            raise ValueError("Prepared video has no decodable frames or valid fps")
        return count, width, height, fps
    finally:
        capture.release()


def draw_hand_keypoints(frame: Any, points: Any, valid: Any, *, is_right: bool) -> None:
    import cv2

    hand_color = (0, 140, 255) if is_right else (255, 100, 0)
    fingers = (
        ((1, 2, 3, 4), (205, 80, 230)),
        ((5, 6, 7, 8), (220, 220, 60)),
        ((9, 10, 11, 12), (70, 90, 230)),
        ((13, 14, 15, 16), (90, 210, 90)),
        ((17, 18, 19, 20), (220, 90, 70)),
    )
    for finger, finger_color in fingers:
        for start, end in pairwise((0, *finger)):
            if valid[start] and valid[end]:
                p1 = tuple(round(float(value)) for value in points[start])
                p2 = tuple(round(float(value)) for value in points[end])
                cv2.line(frame, p1, p2, finger_color, 2)
    for index, point in enumerate(points):
        if valid[index]:
            center = tuple(round(float(value)) for value in point)
            cv2.circle(frame, center, 4, (255, 255, 255), -1)
            cv2.circle(frame, center, 3, hand_color, -1)
