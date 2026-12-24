"""Import the public capability boundary for one independently installed extra."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata

IMPORTS = {
    "minimal": ("recipe",),
    "lerobot": ("recipe.govern.stages.readers", "recipe.govern.stages.writers", "pyarrow"),
    "checkpoint": ("recipe.common.checkpoint.lmdb_store", "lmdb"),
    "ray": ("recipe.executor.ray_data", "ray"),
    "oss": ("recipe.common.storage.providers.aliyun_oss", "oss2"),
    "dev": ("recipe", "pyarrow", "scipy", "av", "cv2", "PIL", "lmdb", "ray", "oss2", "pynvml"),
}
QUALITY_AND_TEST_DISTRIBUTIONS = {"build", "mypy", "pytest", "pytest-cov", "ruff"}
FORBIDDEN = {
    "minimal": {
        "ray",
        "pyarrow",
        "lmdb",
        "oss2",
        "nvidia-ml-py",
        "lerobot",
        *QUALITY_AND_TEST_DISTRIBUTIONS,
    },
    "lerobot": {
        "ray",
        "lmdb",
        "oss2",
        "nvidia-ml-py",
        "lerobot",
        *QUALITY_AND_TEST_DISTRIBUTIONS,
    },
    "checkpoint": {
        "ray",
        "pyarrow",
        "oss2",
        "nvidia-ml-py",
        "lerobot",
        *QUALITY_AND_TEST_DISTRIBUTIONS,
    },
    "ray": {"lmdb", "oss2", "nvidia-ml-py", "lerobot", *QUALITY_AND_TEST_DISTRIBUTIONS},
    "oss": {
        "ray",
        "pyarrow",
        "lmdb",
        "nvidia-ml-py",
        "lerobot",
        *QUALITY_AND_TEST_DISTRIBUTIONS,
    },
    "dev": {"lerobot", "mypy"},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("extra", choices=sorted(IMPORTS))
    extra = parser.parse_args().extra
    for module in IMPORTS[extra]:
        importlib.import_module(module)
    installed = {
        distribution.metadata["Name"].lower() for distribution in importlib.metadata.distributions()
    }
    unexpected = sorted(FORBIDDEN[extra].intersection(installed))
    if unexpected:
        raise SystemExit(f"{extra} pulled unrelated dependencies: {unexpected}")
    print(f"PASS extra={extra} imports={','.join(IMPORTS[extra])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
