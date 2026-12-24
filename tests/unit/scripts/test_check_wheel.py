from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import pytest
from scripts import check_wheel
from scripts.check_wheel import verify_sdist, verify_wheel


def test_private_reference_matches_path_components(monkeypatch: pytest.MonkeyPatch) -> None:
    digest = hashlib.sha256(b"fixture-name").hexdigest()
    monkeypatch.setattr(check_wheel, "_PRIVATE_COMPONENTS", {digest})
    assert check_wheel.contains_private_reference("oss://Fixture-Name/data")
    assert check_wheel.contains_private_reference("/docs/fixture-name/benchmarks/")
    assert not check_wheel.contains_private_reference("oss://fixture-name-public/data")
    assert check_wheel.contains_private_reference("sample_20000101" + "_001.tar_extracted")


def test_distribution_checks_metadata_and_comments(tmp_path: Path) -> None:
    payload = b"# demo-20000101" + b"-000000"
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fixture.dist-info/METADATA", payload)
    with pytest.raises(SystemExit, match="internal runtime reference.*METADATA"):
        verify_wheel(wheel)

    sdist = tmp_path / "fixture.tar.gz"
    with tarfile.open(sdist, "w:gz") as source:
        member = tarfile.TarInfo("release/recipe/__init__.py")
        member.size = len(payload)
        source.addfile(member, io.BytesIO(payload))
    with pytest.raises(SystemExit, match="internal runtime reference.*__init__"):
        verify_sdist(sdist)


def test_verify_wheel_reports_missing_entry_points(tmp_path: Path) -> None:
    wheel = tmp_path / "incomplete.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in (
            "recipe/deployment/docker/templates/Dockerfile.tmpl",
            "recipe/deployment/docker/templates/README.md.tmpl",
            "recipe/deployment/docker/templates/entrypoint.sh.tmpl",
        ):
            archive.writestr(name, "template")

    with pytest.raises(SystemExit, match=r"missing \.dist-info/entry_points\.txt"):
        verify_wheel(wheel)


@pytest.mark.parametrize("missing", ["LICENSE", "NOTICE", "docs/third-party-licenses.md"])
def test_wheel_requires_license_and_notices(tmp_path: Path, missing: str) -> None:
    wheel = tmp_path / "incomplete.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("fixture.dist-info/entry_points.txt", "")
        for name in ("LICENSE", "NOTICE", "docs/third-party-licenses.md"):
            if name != missing:
                archive.write(
                    Path(__file__).resolve().parents[3] / name, f"fixture.dist-info/licenses/{name}"
                )

    with pytest.raises(SystemExit, match=f"missing license file: {missing}"):
        verify_wheel(wheel)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("NOTICE", b"  \n"),
        ("docs/third-party-licenses.md", b"old terms"),
        ("recipe/THIRD_PARTY_NOTICES.txt", b"old dependency notices"),
    ],
)
def test_distributions_reject_empty_or_stale_notices(
    tmp_path: Path, name: str, data: bytes
) -> None:
    wheel = tmp_path / "stale.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        target = name if name.startswith("recipe/") else f"fixture.dist-info/licenses/{name}"
        archive.writestr(target, data)
    with pytest.raises(SystemExit, match="empty or outdated notice"):
        verify_wheel(wheel)

    sdist = tmp_path / "stale.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        member = tarfile.TarInfo("release/" + name)
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    with pytest.raises(SystemExit, match="empty or outdated notice"):
        verify_sdist(sdist)


def test_license_headers_must_cover_all_notices() -> None:
    headers = (
        b"License-Expression: Apache-2.0\n"
        b"License-File: LICENSE\n"
        b"License-File: NOTICE\n"
        b"License-File: docs/third-party-licenses.md\n"
    )
    check_wheel._check_license_metadata("wheel", headers)
    with pytest.raises(SystemExit, match="License-Expression"):
        check_wheel._check_license_metadata("wheel", headers.replace(b"Apache-2.0", b"MIT"))
    with pytest.raises(SystemExit, match="License-File"):
        check_wheel._check_license_metadata(
            "sdist", headers.replace(b"License-File: NOTICE\n", b"")
        )


@pytest.mark.parametrize(
    ("path", "payload", "error"),
    [
        ("internal/plugin.py", "", "unexpected file"),
        ("retired_package/__init__.py", "", "unexpected file"),
        ("recipe/retired_module.py", "", "unexpected file"),
        ("recipe/result.json", "{}", "unexpected file"),
        ("recipe/execution.py", "ROOT = '/Users/contributor/run'", "internal runtime reference"),
    ],
)
def test_verify_wheel_checks_distributed_files(
    tmp_path: Path, path: str, payload: str, error: str
) -> None:
    wheel = tmp_path / "invalid.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for template in ("Dockerfile.tmpl", "README.md.tmpl", "entrypoint.sh.tmpl"):
            archive.writestr("recipe/deployment/docker/templates/" + template, "")
        archive.writestr(path, payload)

    with pytest.raises(SystemExit, match=error):
        verify_wheel(wheel)


@pytest.mark.parametrize(
    "member", ["internal/plugin.py", ".local-config.json", "recipe/private.json"]
)
def test_sdist_excludes_checkout_files(tmp_path: Path, member: str) -> None:
    sdist = tmp_path / "release.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("release/" + member))

    with pytest.raises(SystemExit, match="unexpected file"):
        verify_sdist(sdist)


def test_sdist_requires_the_public_package_and_license(tmp_path: Path) -> None:
    sdist = tmp_path / "incomplete.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("release/PKG-INFO"))

    with pytest.raises(
        SystemExit,
        match=r"missing.*LICENSE.*NOTICE.*docs/third-party-licenses\.md.*recipe/__init__\.py",
    ):
        verify_sdist(sdist)
