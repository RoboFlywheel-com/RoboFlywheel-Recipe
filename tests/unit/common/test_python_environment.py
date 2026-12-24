from __future__ import annotations

import inspect
import json
import os
import py_compile
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from recipe.common.model_assets import python_environment


def _run(python: Path, command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            python_environment.__file__,
            command,
            "--python",
            str(python),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def environment(tmp_path: Path) -> tuple[Path, Path, Path]:
    prefix = tmp_path / "env"
    venv.EnvBuilder(with_pip=False).create(prefix)
    python = prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = Path(
        subprocess.check_output(
            [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    package = site / "model_dep"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('must not import model')\n")
    (package / "config.dat").write_bytes(b"weights-1")
    (site / "helper.py").write_text("VALUE = 1\n")
    (site / "native.so").write_bytes(b"native-1")
    return python, prefix, site


@pytest.mark.parametrize("name", ["helper.py", "native.so", "model_dep/config.dat"])
def test_verify_reads_actual_dependency_bytes_without_overwriting_seal(environment, name):
    python, prefix, site = environment
    marker = prefix / python_environment.MARKER_RELATIVE_PATH
    with pytest.raises((ValueError, OSError), match="seal"):
        python_environment.read_environment_digest(str(python))
    sealed = _run(python, "seal")
    assert sealed.returncode == 0, sealed.stderr
    digest = python_environment.read_environment_digest(str(python))
    assert len(digest) == 64 and sealed.stdout.strip() == digest
    original = marker.read_bytes(), marker.stat().st_mtime_ns
    assert _run(python, "seal").returncode == 0
    assert _run(python, "verify").returncode == 0
    assert (marker.read_bytes(), marker.stat().st_mtime_ns) == original
    target = site / name
    data = target.read_bytes()
    timestamp = target.stat().st_mtime_ns
    target.write_bytes(data.replace(b"1", b"2"))
    os.utime(target, ns=(timestamp, timestamp))
    assert python_environment.read_environment_digest(str(python)) == digest
    assert _run(python, "verify").returncode != 0
    assert _run(python, "seal").returncode != 0
    assert (marker.read_bytes(), marker.stat().st_mtime_ns) == original


def test_plain_pth_external_files_and_relocated_environment(environment, tmp_path: Path):
    python, prefix, site = environment
    external = tmp_path / "source-a"
    external.mkdir()
    helper = external / "loose.py"
    helper.write_text("VERSION = 1\n")
    (site / "extra.pth").write_text(str(external) + "\n")
    # Common installed hooks are permitted without importing the declared model.
    (site / "startup.pth").write_text("import os\n")
    metadata = site / "model_dep-1.dist-info"
    metadata.mkdir()
    (metadata / "RECORD").write_text(str(prefix))
    sealed = _run(python, "seal")
    assert sealed.returncode == 0, sealed.stderr
    destination = tmp_path / "relocated"
    shutil.copytree(prefix, destination, symlinks=True)
    relocated = destination / python.relative_to(prefix)
    relocated_site = destination / site.relative_to(prefix)
    moved = tmp_path / "source-b"
    shutil.copytree(external, moved)
    (relocated_site / "extra.pth").write_text(str(moved) + "\n")
    (relocated_site / "model_dep-1.dist-info/RECORD").write_text(str(destination))
    cache = relocated_site / "__pycache__"
    cache.mkdir(exist_ok=True)
    (cache / "unused.pyc").write_bytes(b"cache")
    verified = _run(relocated, "verify")
    assert verified.returncode == 0, verified.stderr
    assert verified.stdout == sealed.stdout
    (moved / helper.name).write_text("VERSION = 2\n")
    assert _run(relocated, "verify").returncode != 0


def test_invalid_manifest_cannot_be_read_or_resealed(environment):
    python, prefix, _ = environment
    assert _run(python, "seal").returncode == 0
    marker = prefix / python_environment.MARKER_RELATIVE_PATH
    value = json.loads(marker.read_text())
    for invalid in (b"invalid", b"{}", json.dumps({**value, "digest": "1" * 64}).encode()):
        marker.write_bytes(invalid)
        with pytest.raises((ValueError, OSError), match="verify"):
            python_environment.read_environment_digest(str(python))
        assert _run(python, "seal").returncode != 0
        assert marker.read_bytes() == invalid


def test_seal_refuses_unbounded_pth_root(environment):
    python, prefix, site = environment
    (site / "outside.pth").write_text(str(Path.home()) + "\n")
    result = _run(python, "seal")
    assert result.returncode != 0 and "root" in result.stderr
    assert not (prefix / python_environment.MARKER_RELATIVE_PATH).exists()


def test_editable_finder_tracks_source_content_and_survives_relocation(environment, tmp_path: Path):
    python, prefix, site = environment

    def install_editable(directory, project):
        source = project / "src/pose"
        source.mkdir(parents=True)
        (source / "__init__.py").write_text("RAISE_IF_IMPORTED = 1\n")
        metadata = directory / "pose-1.dist-info"
        metadata.mkdir(exist_ok=True)
        (metadata / "direct_url.json").write_text(
            json.dumps({"dir_info": {"editable": True}, "url": project.as_uri()})
        )
        (directory / "__editable___pose_finder.py").write_text(
            "import importlib.util, sys\n"
            f"MAPPING = {{'pose': {str(source)!r}}}\n"
            "class Finder:\n"
            "    @classmethod\n"
            "    def find_spec(cls, fullname, *args):\n"
            "        if fullname in MAPPING:\n"
            "            path = MAPPING[fullname] + '/__init__.py'\n"
            "            return importlib.util.spec_from_file_location(fullname, path)\n"
            "def install():\n"
            "    sys.meta_path.append(Finder)\n"
        )
        (directory / "pose.pth").write_text(
            "import __editable___pose_finder; __editable___pose_finder.install()\n"
        )
        return source

    install_editable(site, tmp_path / "origin")
    first = _run(python, "seal")
    assert first.returncode == 0, first.stderr
    other = tmp_path / "clone"
    shutil.copytree(prefix, other, symlinks=True)
    relocated = other / python.relative_to(prefix)
    source = install_editable(other / site.relative_to(prefix), tmp_path / "different-mount")
    assert _run(relocated, "verify").stdout == first.stdout
    unrelated = tmp_path / "different-mount/outputs"
    unrelated.mkdir()
    (unrelated / "dataset.bin").write_bytes(b"not part of the editable distribution")
    verified = _run(relocated, "verify")
    assert verified.returncode == 0, verified.stderr
    (source / "__init__.py").write_text("RAISE_IF_IMPORTED = 2\n")
    assert _run(relocated, "verify").returncode != 0


def test_standalone_importable_bytecode_is_sealed(environment):
    python, _, site = environment
    source = site / "byteonly.py"
    bytecode = source.with_suffix(".pyc")
    source.write_text("VALUE = 1\n")
    py_compile.compile(str(source), cfile=str(bytecode), doraise=True)
    source.unlink()
    assert _run(python, "seal").returncode == 0
    source.write_text("VALUE = 2\n")
    py_compile.compile(str(source), cfile=str(bytecode), doraise=True)
    source.unlink()
    assert _run(python, "verify").returncode != 0


def test_read_uses_selected_prefix_without_running_site_startup(tmp_path: Path):
    first, second = (tmp_path / name for name in ("first", "second"))
    for directory in (first, second):
        venv.EnvBuilder(with_pip=False, symlinks=True).create(directory)
    executable = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python, alternate = first / executable, second / executable
    assert python.samefile(alternate)
    site = Path(
        subprocess.check_output(
            [str(python), "-Ic", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )
    touched = tmp_path / "started"
    startup = f"import pathlib; pathlib.Path({str(touched)!r}).touch()\n"
    (site / "warmup.pth").write_text(startup)
    (site / "sitecustomize.py").write_text(startup)
    sealed = _run(python, "seal")
    assert sealed.returncode == 0, sealed.stderr
    touched.unlink()
    assert python_environment.read_environment_digest(str(python)) == sealed.stdout.strip()
    assert not touched.exists()
    with pytest.raises(ValueError, match="seal --python"):
        python_environment.read_environment_digest(str(alternate))


def _build_editable(wheel_directory, config_settings=None, metadata_directory=None):
    from pathlib import Path
    from zipfile import ZipFile

    wheel = "pose_dep-1-py3-none-any.whl"
    info = "pose_dep-1.dist-info"
    root = Path.cwd() / "src" if Path("src").is_dir() else Path.cwd()
    files = {
        "pose_dep.pth": str(root) + "\n",
        f"{info}/top_level.txt": "pose\n",
        f"{info}/METADATA": "Metadata-Version: 2.1\nName: pose-dep\nVersion: 1\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{info}/RECORD"] = "".join(f"{path},,\n" for path in [*files, f"{info}/RECORD"])
    with ZipFile(Path(wheel_directory) / wheel, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    return wheel


@pytest.mark.parametrize("layout", [".", "src"])
def test_pip_editable_install_tracks_code_and_data_across_mounts(environment, tmp_path, layout):
    python, prefix, site = environment
    subprocess.run([str(python), "-Im", "ensurepip"], check=True, capture_output=True)
    project = tmp_path / "first-mount"
    package = project / layout / "pose"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    (package / "weights").write_bytes(b"1")
    (project / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    (project / "backend.py").write_text(
        inspect.getsource(_build_editable) + "\nbuild_editable = _build_editable\n"
    )

    def install(interpreter, location):
        subprocess.run(
            [
                str(interpreter),
                "-Im",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-index",
                "--no-build-isolation",
                "--no-deps",
                "-e",
                str(location),
            ],
            check=True,
            capture_output=True,
        )

    install(python, project)
    assert json.loads((site / "pose_dep-1.dist-info/direct_url.json").read_text())["dir_info"] == {
        "editable": True
    }
    sealed = _run(python, "seal")
    assert sealed.returncode == 0, sealed.stderr
    relocated = tmp_path / "second-env"
    shutil.copytree(prefix, relocated, symlinks=True)
    other_python = relocated / python.relative_to(prefix)
    moved = tmp_path / "second-mount"
    shutil.copytree(project, moved)
    install(other_python, moved)
    (moved / layout / "outputs").mkdir()
    (moved / layout / "outputs/dataset.bin").write_bytes(b"unrelated")
    current = _run(other_python, "verify")
    assert current.returncode == 0 and current.stdout == sealed.stdout, current.stderr
    for file in ("__init__.py", "weights"):
        source = moved / layout / "pose" / file
        original = source.read_bytes()
        source.write_bytes(original.replace(b"1", b"2"))
        assert _run(other_python, "verify").returncode != 0
        source.write_bytes(original)
