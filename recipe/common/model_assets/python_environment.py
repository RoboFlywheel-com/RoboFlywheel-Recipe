"""Seal and verify an immutable, preinstalled model Python environment.

Deployment checks cover the isolated interpreter's active search path and local
editable distributions. External state accessed by custom loaders belongs to
the owning immutable image. Reading a seal bypasses Python site startup.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.machinery
import json
import os
import re
import shlex
import site
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

MARKER_RELATIVE_PATH = "share/roboflywheel-curator/python-environment-v1.json"
_SCHEMA = "python-environment/v1"
_DIGEST = re.compile("[0-9a-f]{64}")
_CACHE_DIRS = {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__"}
_SUFFIXES = tuple(importlib.machinery.all_suffixes())


def _sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _encoded(parts: Sequence[object]) -> bytes:
    return json.dumps(parts, separators=(",", ":")).encode("ascii") + b"\n"


def _interpreter_digest() -> str:
    identity = [
        sys.implementation.name,
        sys.implementation.cache_tag,
        list(sys.version_info),
        sysconfig.get_platform(),
        sysconfig.get_config_var("SOABI"),
        sys.byteorder,
        _sha(Path(sys.executable)),
    ]
    library = sysconfig.get_config_var("LDLIBRARY")
    libdir = sysconfig.get_config_var("LIBDIR")
    if library and libdir and (Path(libdir) / library).is_file():
        identity.append(_sha(Path(libdir) / library))
    return hashlib.sha256(_encoded(identity)).hexdigest()


def _check_root(root: Path) -> None:
    home = Path.home().resolve()
    if len(root.parts) < 3 or root in (
        home,
        *home.parents,
        Path(sys.prefix).resolve(),
        Path(sys.base_prefix).resolve(),
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp").resolve(),
    ):
        raise ValueError(f"unsafe Python dependency root {root}; use a dedicated package directory")


def _files(root: Path, directory: Path, ancestors: frozenset[Path]) -> Iterator[Path]:
    for path in sorted(directory.iterdir(), key=lambda entry: entry.name):
        if path.name in _CACHE_DIRS:
            continue
        if path.suffix in {".pyc", ".pyo"} and path.with_suffix(".py").is_file():
            continue
        if path.is_dir():
            if (path / "pyvenv.cfg").is_file():
                continue
            physical = path.resolve()
            if physical in ancestors:
                raise ValueError(f"cyclic Python dependency directory: {path}")
            if not physical.is_relative_to(root):
                _check_root(physical)
            yield from _files(root, path, ancestors | {physical})
        elif path.is_file():
            yield path
        else:
            raise ValueError(f"unsupported Python dependency file: {path}")


def _editable_projects(root: Path) -> Iterator[tuple[Path, Path]]:
    for description in sorted(root.glob("*.dist-info/direct_url.json")):
        data = json.loads(description.read_text(encoding="utf-8"))
        if data.get("dir_info", {}).get("editable") is not True:
            continue
        url = urlsplit(data["url"])
        if url.scheme != "file" or url.netloc not in {"", "localhost"}:
            raise ValueError(
                f"editable Python dependency needs a local project directory: {description}"
            )
        source = Path(url2pathname(url.path))
        if not source.is_absolute() or not source.is_dir():
            raise ValueError(f"missing editable Python project: {source}")
        yield description.parent, source
    for link in sorted(root.glob("*.egg-link")):
        # setup.py develop writes the source import root on the first line.
        lines = link.read_text(encoding="utf-8").splitlines()
        if not lines or not (source := root / lines[0]).is_dir():
            raise ValueError(f"missing editable Python project in {link}")
        yield link, source


def _module_file(candidate: Path) -> Path | None:
    if candidate.is_dir() or candidate.is_file():
        return candidate
    for suffix in _SUFFIXES:
        file = candidate.parent / (candidate.name + suffix)
        if file.is_file():
            return file
    return None


def _editable_modules(
    metadata: Path, project: Path, search_paths: list[Path], nested: set[Path]
) -> Iterator[tuple[str, Path]]:
    # Standard setuptools PEP 660 finders are installed by Python site startup.
    # Their mapping is already available without loading any editable package.
    record = metadata / "RECORD"
    finders: set[str] = set()
    if record.is_file():
        with record.open(encoding="utf-8", newline="") as stream:
            finders.update(
                row[0] for row in csv.reader(stream) if row and row[0].startswith("__editable__")
            )
    for name, module in sys.modules.copy().items():
        if not name.startswith("__editable__") or module is None:
            continue
        mapping = vars(module).get("MAPPING", {})
        namespaces = vars(module).get("NAMESPACES", {})
        owned = (name + ".py") in finders
        for package in sorted(mapping.keys() | namespaces.keys()):
            paths = [mapping[package]] if package in mapping else []
            for location in dict.fromkeys([*paths, *namespaces.get(package, [])]):
                candidate = Path(location).resolve()
                if (
                    owned
                    or candidate.is_relative_to(project)
                    and not any(candidate.is_relative_to(child) for child in nested)
                ):
                    source = _module_file(candidate)
                    if source is None:
                        raise ValueError(f"missing editable Python module {package}: {candidate}")
                    yield package, source

    # Path-based editables can expose a whole checkout. Select importable modules
    # and their package data, keeping unrelated datasets outside the traversal.
    if metadata.suffix == ".egg-link":
        metadata = project / (metadata.stem.replace("-", "_") + ".egg-info")
    top_level = metadata / "top_level.txt"
    declared = top_level.read_text().splitlines() if top_level.is_file() else []
    for root in search_paths:
        for path in sorted(root.iterdir()):
            if path.is_dir() and _module_file(path / "__init__") is not None:
                yield path.name, path
            if path.is_file() and path.name.endswith(_SUFFIXES):
                if path.suffix == ".pyc" and path.with_suffix(".py").is_file():
                    continue
                yield path.name, path
        for package in declared:
            if package.isidentifier() and (source := _module_file(root / package)) is not None:
                yield package, source


def _dependency_digest() -> str:
    standard = {Path(sysconfig.get_path(key)).resolve() for key in ("stdlib", "platstdlib")}
    dynload = sysconfig.get_config_var("DESTSHARED")
    if dynload:
        standard.add(Path(dynload).resolve())
    roots: list[tuple[str, Path]] = []
    for entry in sys.path:
        path = Path(entry).resolve()
        if path in standard or not path.exists() or any(path == seen for _, seen in roots):
            continue
        _check_root(path)
        roots.append((f"path/{len(roots)}", path))
    site_paths = {Path(path).resolve() for path in site.getsitepackages()}
    search_paths = [path for _, path in roots]
    projects = [
        (f"{label}/editable/{metadata.name}", metadata, source)
        for label, path in roots
        if path in site_paths
        for metadata, source in _editable_projects(path)
    ]
    checkouts = {source.resolve() for _, _, source in projects}
    source_roots = {
        path
        for path in search_paths
        if path not in site_paths
        and path.is_dir()
        and any(path.is_relative_to(project) for project in checkouts)
    }
    # Keep the relative order of Python's search path even when a checkout is
    # represented by its importable modules instead of its full directory tree.
    aliases = {str(path): label for label, path in roots}
    roots = [(label, path) for label, path in roots if path not in source_roots]
    for label, metadata, source in projects:
        project = source.resolve()
        _check_root(project)
        aliases[str(source)] = aliases[str(project)] = label
        nested = {
            child for child in checkouts if child != project and child.is_relative_to(project)
        }
        active = [
            path
            for path in search_paths
            if path in source_roots
            and path.is_relative_to(project)
            and not any(path.is_relative_to(child) for child in nested)
        ]
        bindings = sorted(set(_editable_modules(metadata, project, active, nested)))
        if not bindings:
            raise ValueError(f"no importable sources found for editable Python project: {project}")
        for name, path in bindings:
            resolved = path.resolve()
            _check_root(resolved)
            if not any(resolved.is_relative_to(existing) for _, existing in roots):
                roots.append((f"{label}/{name}", resolved))
    for name, path in roots:
        aliases.setdefault(str(path), name)
    replacements = sorted(aliases, key=len, reverse=True)
    value = hashlib.sha256()
    marker = (Path(sys.prefix) / MARKER_RELATIVE_PATH).resolve()
    for path in search_paths:
        value.update(_encoded(["search", aliases[str(path)]]))
    for label, root in roots:
        value.update(_encoded([label]))
        if root.is_file():
            value.update(_encoded(["archive", _sha(root)]))
            continue
        for path in _files(root, root, frozenset({root})):
            if path.name == marker.name and path.resolve() == marker:
                continue
            if path.parent.name.endswith(".dist-info") and path.name in {
                "RECORD",
                "direct_url.json",
                "INSTALLER",
                "REQUESTED",
                "uv_cache.json",
                "uv_build.json",
            }:
                continue
            if path.parent.name.endswith(".egg-info") and path.name in {
                "SOURCES.txt",
                "installed-files.txt",
            }:
                continue
            relative = path.relative_to(root).as_posix()
            if path.parent in site_paths and path.suffix == ".pth":
                # Declarative paths are represented by the actual ordered import roots.
                body = b"\n".join(
                    line
                    for line in path.read_bytes().splitlines()
                    if line.startswith((b"import ", b"import\t"))
                )
            elif (
                path.name.startswith("__editable__")
                and path.name.endswith("_finder.py")
                or (path.parent in site_paths and path.suffix == ".egg-link")
            ):
                # PEP 660 finders embed the physical mount of their source checkout.
                body = path.read_bytes()
            else:
                value.update(_encoded([relative, _sha(path)]))
                continue
            for alias in replacements:
                body = body.replace(os.fsencode(alias), ("@" + aliases[alias]).encode("utf-8"))
            value.update(_encoded([relative, hashlib.sha256(body).hexdigest()]))
    return value.hexdigest()


def _manifest(interpreter: str, dependencies: str) -> dict[str, str]:
    digest = hashlib.sha256(_encoded([_SCHEMA, interpreter, dependencies])).hexdigest()
    return {
        "schema_version": _SCHEMA,
        "interpreter": interpreter,
        "dependencies": dependencies,
        "digest": digest,
    }


def _read_marker(marker: Path) -> dict[str, str]:
    with marker.open("rb") as stream:
        raw = stream.read(2049)
    if len(raw) > 2048:
        raise ValueError(f"invalid environment marker: {marker}")
    pairs = json.loads(raw, object_pairs_hook=tuple)
    if isinstance(pairs, tuple) and len(pairs) == 4:
        data = dict(pairs)
        interpreter, dependencies = data.get("interpreter"), data.get("dependencies")
        if (
            isinstance(interpreter, str)
            and _DIGEST.fullmatch(interpreter)
            and isinstance(dependencies, str)
            and _DIGEST.fullmatch(dependencies)
        ):
            expected = _manifest(interpreter, dependencies)
            if data == expected:
                return expected
    raise ValueError(f"invalid environment marker: {marker}")


def _publish(marker: Path, manifest: dict[str, str]) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=marker.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(json.dumps(manifest, indent=2).encode("ascii") + b"\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.chmod(0o644)
        try:
            os.link(temporary, marker)
        except FileExistsError:
            if _read_marker(marker) != manifest:
                raise ValueError(
                    "sealed Python environment changed; publish a new environment"
                ) from None
    finally:
        temporary.unlink()


def _target(action: str) -> str:
    prefix = Path(sys.prefix)
    if action == "read":
        # Through Python 3.13 site normally sets a venv's prefix. With -S use
        # CPython's pyvenv.cfg discovery and preserve the executable's symlinks.
        directory = Path(sys.executable).absolute().parent
        if any((folder / "pyvenv.cfg").is_file() for folder in (directory, directory.parent)):
            prefix = directory.parent
        return _read_marker(prefix / MARKER_RELATIVE_PATH)["digest"]
    marker = prefix / MARKER_RELATIVE_PATH
    if action not in {"seal", "verify"}:
        raise ValueError(f"unknown environment action: {action}")
    saved = _read_marker(marker) if action == "verify" or marker.exists() else None
    actual = _manifest(_interpreter_digest(), _dependency_digest())
    if saved is None:
        _publish(marker, actual)
    elif saved != actual:
        raise ValueError("sealed Python environment changed; publish a new environment")
    return actual["digest"]


def _run(python: str, action: str) -> str:
    command = "python -m recipe.common.model_assets.python_environment"
    argument = f"--python {shlex.quote(python)}"
    advice = (
        f"Check the deployment with `{command} verify {argument}` "
        f"or seal a new environment with `{command} seal {argument}`."
    )
    try:
        options = ["-I", "-S"] if action == "read" else ["-I"]
        completed = subprocess.run(
            [python, *options, str(Path(__file__).resolve()), "--target", action],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise ValueError(f"cannot run target Python: {error}. {advice}") from error
    lines = completed.stdout.splitlines()
    if completed.returncode != 0 or not lines or not _DIGEST.fullmatch(lines[-1]):
        raise ValueError(
            f"Python environment {action} failed: {completed.stderr.strip()}. {advice}"
        )
    return lines[-1]


def read_environment_digest(python: str) -> str:
    """Read the validated deployment seal from the selected interpreter's sys.prefix."""
    return _run(python, "read")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "verify"))
    parser.add_argument("--python", default=sys.executable, help="target Python interpreter")
    args = parser.parse_args()
    try:
        print(_run(args.python, args.action))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--target":
        try:
            print(_target(sys.argv[2]))
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
            sys.exit(str(error))
    else:
        sys.exit(main())
