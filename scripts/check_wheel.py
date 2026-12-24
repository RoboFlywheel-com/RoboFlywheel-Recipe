"""Verify the public package contents of local release artifacts."""

from __future__ import annotations

import argparse
import hashlib
import re
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_LICENSE_FILES = ("LICENSE", "NOTICE", "docs/third-party-licenses.md")
_DEPENDENCY_NOTICES = "recipe/THIRD_PARTY_NOTICES.txt"

# Match previously removed bucket and personal directory names without
# reintroducing their full paths into the public source tree.
_PRIVATE_COMPONENTS = frozenset(
    {
        "726925d894f0141b6e05f26e94ada5800cac93edb3b7eb35e03d88edc42d37ea",
        "9f07318e22525a72f1ce7c319f6c958bc9a397f03399739511a0b554a610704f",
        "626156abd7b6fdf5772cc84a19f6840a5f40bc0bf1d2ed07130c78170a83d3a9",
        "4494dc7bf5dc4d0ea2089815c29fbf8e80ce6279cddc5a8437f005ff95fb5c34",
    }
)
_RUN_OR_CAPTURE = re.compile(r"\b[\w-]+-20\d{6}-\d{6}\b|_20\d{6}_\d{3}\.tar_extracted")
_RUNTIME_MARKERS = (
    "alibaba-inc",
    "/opt/trackb",
    "/users/",
    "openlm_hub",
    "awesome_models",
    "ego_intrins_txt",
    "ego_save_campose",
)


def contains_private_reference(text: str) -> bool:
    """Check source text, including comments, fixtures and ignore rules."""
    normalized = text.casefold().replace("\\", "/")
    return bool(_RUN_OR_CAPTURE.search(normalized)) or any(
        hashlib.sha256(component.encode()).hexdigest() in _PRIVATE_COMPONENTS
        for component in set(re.findall(r"/([a-z0-9_-]+)", normalized))
    )


def _check_content(kind: str, name: str, data: bytes) -> None:
    if name in (*_LICENSE_FILES, _DEPENDENCY_NOTICES) and (
        not data.strip() or data != (_ROOT / name).read_bytes()
    ):
        raise SystemExit(f"{kind} contains an empty or outdated notice: {name}")
    text = data.decode("utf-8").casefold()
    if contains_private_reference(text) or any(marker in text for marker in _RUNTIME_MARKERS):
        raise SystemExit(f"{kind} contains an internal runtime reference: {name}")


def _check_license_metadata(kind: str, data: bytes) -> None:
    headers = BytesHeaderParser().parsebytes(data)
    if headers.get_all("License-Expression") != ["Apache-2.0"]:
        raise SystemExit(f"{kind} must declare Apache-2.0 in License-Expression")
    if sorted(headers.get_all("License-File", [])) != sorted(_LICENSE_FILES):
        raise SystemExit(f"{kind} License-File entries must match the project license and notices")


def _package_files() -> set[str]:
    return {
        *(p.relative_to(_ROOT).as_posix() for p in (_ROOT / "recipe").rglob("*.py")),
        "recipe/py.typed",
        _DEPENDENCY_NOTICES,
        "recipe/deployment/docker/templates/Dockerfile.tmpl",
        "recipe/deployment/docker/templates/README.md.tmpl",
        "recipe/deployment/docker/templates/entrypoint.sh.tmpl",
    }


def verify_wheel(wheel: Path) -> None:
    """Fail with an actionable message when a release wheel is incomplete."""

    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        package_files = _package_files()
        for member in archive.infolist():
            name = member.filename
            top, _, relative = name.partition("/")
            if top.endswith(".dist-info"):
                if relative.startswith("licenses/"):
                    relative = relative.removeprefix("licenses/")
                    if relative not in _LICENSE_FILES:
                        raise SystemExit(f"wheel contains an unexpected license file: {name}")
                _check_content("wheel", relative, archive.read(member))
                continue
            if name not in package_files:
                raise SystemExit(f"wheel contains an unexpected file: {name}")
            _check_content("wheel", name, archive.read(member))
        entry_points = next(
            (name for name in names if name.endswith(".dist-info/entry_points.txt")),
            None,
        )
        if entry_points is None:
            raise SystemExit("wheel is missing .dist-info/entry_points.txt")
        metadata_dir = entry_points.rsplit("/", 1)[0]
        for filename in _LICENSE_FILES:
            if f"{metadata_dir}/licenses/{filename}" not in names:
                raise SystemExit(f"wheel is missing license file: {filename}")
        missing = sorted(package_files - names)
        if missing:
            raise SystemExit(f"wheel is missing package files: {missing}")
        metadata = f"{metadata_dir}/METADATA"
        if metadata not in names:
            raise SystemExit("wheel is missing .dist-info/METADATA")
        _check_license_metadata("wheel", archive.read(metadata))
        payload = archive.read(entry_points).decode("utf-8")
        for command in (
            "recipe-docker",
            "recipe-run",
            "recipe-verify",
            "recipe-status",
            "recipe-diagnose",
            "recipe-logs",
            "recipe-repro",
        ):
            if f"{command} =" not in payload:
                raise SystemExit(f"wheel is missing console command: {command}")


def verify_sdist(sdist: Path) -> None:
    """Check the public source archive before publishing it alongside the wheel."""

    required = _package_files() | {
        *_LICENSE_FILES,
        "MANIFEST.in",
        "PKG-INFO",
        "README.md",
        "pyproject.toml",
    }
    seen = set()
    metadata = b""
    with tarfile.open(sdist) as archive:
        for member in archive:
            if member.isdir():
                continue
            directory, _, relative = member.name.partition("/")
            if (
                not member.isfile()
                or not directory
                or ".." in Path(member.name).parts
                or (
                    relative not in required
                    and relative != "setup.cfg"
                    and not relative.startswith("roboflywheel_recipe.egg-info/")
                )
            ):
                raise SystemExit(f"sdist contains an unexpected file: {member.name}")
            source = archive.extractfile(member)
            if source is None:
                raise SystemExit(f"sdist contains an unreadable file: {member.name}")
            with source:
                data = source.read()
                _check_content("sdist", relative, data)
                if relative == "PKG-INFO":
                    metadata = data
            seen.add(relative)
    missing = sorted(required - seen)
    if missing:
        raise SystemExit(f"sdist is missing package files: {missing}")
    _check_license_metadata("sdist", metadata)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--sdist", type=Path)
    args = parser.parse_args()
    verify_wheel(args.wheel)
    if args.sdist is not None:
        verify_sdist(args.sdist)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
