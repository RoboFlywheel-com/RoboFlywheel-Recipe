"""Current Deployment author fixtures; no historical-schema conversion."""

import subprocess
import sys
import venv
from pathlib import Path


def create_sealed_model_python(directory: Path, *, modules: dict[str, str] | None = None) -> Path:
    builder = venv.EnvBuilder(with_pip=False, symlinks=True)
    builder.create(directory)
    python = Path(builder.ensure_directories(directory).env_exe)
    if modules:
        site = Path(
            subprocess.check_output(
                [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
            ).strip()
        )
        for name, source in modules.items():
            (site / (name + ".py")).write_text(source, encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "recipe.common.model_assets.python_environment",
            "seal",
            "--python",
            str(python),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return python


def deployment_document(root: Path, *, source: str | None = None) -> dict:
    return {
        "schema_version": "3",
        "paths": {"local_root": str(root), "worker_root": str(root / "workers")},
        "runtime": {"plan_memory_budget_mib": 0, "checkpoint_lmdb_map_size_mib": 16},
        "storage": {
            "sources": []
            if source is None
            else [{"provider": "posix", "root_uri": source, "scope": "cluster_shared"}],
            "publication": {
                "provider": "posix",
                "root_uri": str(root / "publication"),
                "scope": "cluster_shared",
            },
            "cache": {"mode": "reusable"},
        },
    }
