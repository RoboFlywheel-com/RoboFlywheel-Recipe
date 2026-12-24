from __future__ import annotations

import io
import os
import re
import subprocess
import tarfile
import tempfile
from collections.abc import Iterator
from pathlib import Path

from scripts.check_wheel import contains_private_reference

ROOT = Path(__file__).resolve().parents[2]

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_EXTERNAL = ("http://", "https://", "mailto:", "#")
_EVIDENCE_ROOTS = (
    "runs",
    "run_dir",
    "outputs",
    "artifacts",
    "examples/output",
    "experiment",
    "tools/benchmarks",
)


def test_public_sources_omit_private_references() -> None:
    files = [
        ROOT / name
        for name in (
            ".gitignore",
            ".gitattributes",
            ".dockerignore",
            "README.md",
            "NOTICE",
            "recipe/THIRD_PARTY_NOTICES.txt",
            "pyproject.toml",
        )
    ]
    for directory in ("recipe", "tests", "scripts", "docs", "examples", "skills", "tools"):
        files.extend(
            path
            for path in (ROOT / directory).rglob("*")
            if path.suffix in {".py", ".md", ".sh", ".toml", ".yaml", ".yml", ".tmpl"}
            and path.is_file()
        )
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in files
        if contains_private_reference(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, f"private references in public sources: {offenders}"


def test_package_declares_apache_2_license() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text
    assert 'license = "Apache-2.0"' in pyproject


def test_package_modules_do_not_derive_roots_from_file_depth() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{number}"
        for path in sorted((ROOT / "recipe").rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if "__file__" in line and "parents[" in line
    ]
    assert not offenders, f"use recipe.common.core.layout instead: {offenders}"


def test_source_archive_omits_internal_checkout_files(tmp_path: Path) -> None:
    (tmp_path / ".gitattributes").write_bytes((ROOT / ".gitattributes").read_bytes())
    (tmp_path / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    public = {
        "README.md",
        "LICENSE",
        "NOTICE",
        "docs/third-party-licenses.md",
        "recipe/THIRD_PARTY_NOTICES.txt",
        "recipe/model.py",
    }
    excluded = {
        "internal/private.txt",
        ":memory:.ses",
        ".pyodps_config.json",
        "examples/data/model.safetensors",
        "tests/data/init.ckpt",
        "model.onnx",
        "sam3.pt",
        "assets/weights.pth",
        "assets/MANO_RIGHT.pkl",
        "mano_mean_params.npz",
        "worker/model-cache/download.bin",
        "model-seed/assets/model.bin",
        "prewarmed-models/model.bin",
    }
    for name in public | excluded:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("fixture", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    visible = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=tmp_path, text=True
    )
    expected = {".gitattributes", ".gitignore", *public}
    assert set(visible.splitlines()) == expected | {"internal/private.txt"}
    # Force-add the files to test export rules independently of local ignore rules.
    subprocess.run(["git", "add", "--force", "."], cwd=tmp_path, check=True)
    tree = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
    contents = subprocess.check_output(["git", "archive", tree], cwd=tmp_path)
    with tarfile.open(fileobj=io.BytesIO(contents)) as archive:
        assert {member.name for member in archive if member.isfile()} == expected


def _prose(text: str) -> str:
    return _INLINE_CODE.sub("", _FENCE.sub("", text))


def _local_link_targets(text: str) -> list[str]:
    targets = []
    for match in _LINK.finditer(text):
        target = match.group(1).split("#", 1)[0]
        if target and not target.startswith(_EXTERNAL):
            targets.append(target)
    return targets


def _markdown_files(root: Path, archive: bool) -> Iterator[Path]:
    if archive:
        # A shipped document can itself match .gitignore (e.g. a tracked dot-directory).
        for directory, subdirs, files in os.walk(root):
            if Path(directory) != root and ("pyvenv.cfg" in files or "CACHEDIR.TAG" in files):
                subdirs.clear()
                continue
            yield from (Path(directory) / name for name in files if name.endswith(".md"))
    else:
        names = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.md"],
            cwd=root,
            text=True,
        )
        deleted = set(
            subprocess.check_output(
                ["git", "ls-files", "--deleted", "-z", "--", "*.md"],
                cwd=root,
                text=True,
            ).split("\0")
        )
        yield from (root / name for name in names.split("\0") if name and name not in deleted)


def _excluded_targets(root: Path, missing: set[str], archive: bool) -> set[str]:
    # Git evaluates the delivered ignore and attribute rules even for an unpacked archive.
    with tempfile.TemporaryDirectory() as metadata:
        git = [
            "git",
            "-c",
            f"core.excludesFile={os.devnull}",
            "-c",
            f"core.attributesFile={os.devnull}",
        ]
        if archive:
            subprocess.run(["git", "init", "--quiet", "--bare", metadata], check=True)
            git += [f"--git-dir={metadata}", f"--work-tree={root}"]
        result = subprocess.run(
            [*git, "check-ignore", "--verbose", "--stdin", "-z"],
            input="\0".join(missing) + "\0",
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert result.returncode in (0, 1), result.stderr
        records = iter(result.stdout.split("\0")[:-1])
        excluded = {
            target
            for source, _, pattern, target in zip(records, records, records, records, strict=True)
            if Path(source).name == ".gitignore"
            and not pattern.startswith("!")
            and any(Path(target).is_relative_to(directory) for directory in _EVIDENCE_ROOTS)
        }
        if archive:
            # git archive omits the entire subtree when its directory has export-ignore.
            ancestors = {
                target: [
                    str(path) for path in (Path(target), *Path(target).parents) if path != Path(".")
                ]
                for target in missing - excluded
            }
            candidates = {path for paths in ancestors.values() for path in paths}
            if candidates:
                attrs = subprocess.check_output(
                    [*git, "check-attr", "-z", "--stdin", "export-ignore"],
                    input="\0".join(candidates) + "\0",
                    cwd=root,
                    text=True,
                )
                records = iter(attrs.split("\0")[:-1])
                omitted = {
                    path
                    for path, _, value in zip(records, records, records, strict=True)
                    if value == "set"
                }
                excluded.update(
                    target for target, paths in ancestors.items() if omitted.intersection(paths)
                )
    return excluded


def _markdown_link_errors(root: Path) -> list[str]:
    root = root.resolve()
    archive = not (root / ".git").exists()
    offenders: list[str] = []
    missing: dict[str, set[str]] = {}
    for path in _markdown_files(root, archive):
        name = path.relative_to(root).as_posix()
        if not path.resolve().is_relative_to(root) or not path.is_file():
            offenders.append(f"{name}: missing or out-of-tree document")
            continue
        for target in _local_link_targets(_prose(path.read_text(encoding="utf-8"))):
            if target.startswith("/"):
                offenders.append(f"{name}: machine-local absolute path {target}")
                continue
            resolved = (path.parent / target).resolve()
            try:
                relative = str(resolved.relative_to(root))
            except ValueError:
                offenders.append(f"{name}: link escapes the repository {target}")
                continue
            if not resolved.exists():
                missing.setdefault(relative, set()).add(name)
    if missing:
        excluded = _excluded_targets(root, set(missing), archive)
        offenders += [
            f"{', '.join(sorted(sources))}: missing {target}"
            for target, sources in sorted(missing.items())
            if target not in excluded
        ]
    return offenders


def test_markdown_links_resolve_or_point_at_ignored_run_evidence() -> None:
    offenders = _markdown_link_errors(ROOT)
    assert not offenders, f"broken markdown links: {offenders}"


def test_working_tree_doc_move_checks_live_links_without_staging(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    (tmp_path / "README.md").write_text("[guide](old.md)")
    old = tmp_path / "old.md"
    old.write_text("guide")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    old.rename(tmp_path / "new.md")
    assert _markdown_link_errors(tmp_path) == ["README.md: missing old.md"]
    (tmp_path / "README.md").write_text("[guide](new.md)")
    assert _markdown_link_errors(tmp_path) == []


def test_source_snapshot_checks_every_shipped_document_and_allows_declared_exclusions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "source"
    root.mkdir()
    (root / ".gitignore").write_text("outputs/*\n!outputs/published.json\n.hidden-docs/\n*.log\n")
    (root / ".gitattributes").write_text("/private export-ignore\n")
    (root / ".hidden-docs").mkdir()
    (root / ".hidden-docs" / "delivered.md").write_text(
        "[missing](../public/missing.md) [sibling](missing.md) [guide](../public/guide.log)"
    )
    (root / "README.md").write_text(
        "[report](outputs/runs/abc/report.md) [internal](private/package/README.md) "
        "[docs](.hidden-docs/delivered.md) [outside](../outside.md) "
        "[published](outputs/published.json)"
    )
    (tmp_path / "outside.md").write_text("outside")

    offenders = _markdown_link_errors(root)

    assert set(offenders) == {
        ".hidden-docs/delivered.md: missing public/missing.md",
        ".hidden-docs/delivered.md: missing .hidden-docs/missing.md",
        ".hidden-docs/delivered.md: missing public/guide.log",
        "README.md: link escapes the repository ../outside.md",
        "README.md: missing outputs/published.json",
    }
    assert not (root / ".git").exists()


def test_checkout_reports_links_to_missing_tracked_and_export_ignored_files(tmp_path: Path) -> None:
    (tmp_path / ".gitignore").write_text("outputs/*\n")
    (tmp_path / ".gitattributes").write_text("/private export-ignore\n")
    report = tmp_path / "outputs" / "report.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}")
    (tmp_path / "README.md").write_text(
        "[tracked](outputs/report.json) [private](private/missing.md)"
    )
    subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--force", str(report)], cwd=tmp_path, check=True)
    report.unlink()

    assert set(_markdown_link_errors(tmp_path)) == {
        "README.md: missing outputs/report.json",
        "README.md: missing private/missing.md",
    }
