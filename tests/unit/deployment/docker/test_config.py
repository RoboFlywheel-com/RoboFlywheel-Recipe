from __future__ import annotations

from pathlib import Path

import pytest

from recipe.deployment.docker import DockerContextError, load_docker_context_config


def _write_config(
    root: Path,
    *,
    python_block: str = "",
    runtime_block: str = "",
) -> Path:
    path = root / "docker.yaml"
    path.write_text(
        "\n".join(
            [
                'schema_version: "1"',
                "base_image: python:3.12-slim",
                "image_name: example/recipe:test",
                runtime_block,
                "system_packages:",
                "  - tini",
                "  - ffmpeg",
                "python:",
                python_block or "  extras: []",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_cpu_v2_accepts_empty_sources_without_changing_configuration(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    path.write_text(
        path.read_text().replace('schema_version: "1"', 'schema_version: "2"') + "variant: cpu\n"
    )
    expected = load_docker_context_config(path)
    path.write_text(path.read_text() + "sources: {}\n")
    assert load_docker_context_config(path) == expected


@pytest.mark.parametrize(
    "sources, error",
    [
        ("{github_proxy: https://example.com/}", "sources.*cpu.*variant"),
        ("[]", "sources must be a mapping"),
        ("null", "sources must be a mapping"),
    ],
)
def test_cpu_v2_rejects_unsupported_sources(tmp_path: Path, sources: str, error: str) -> None:
    path = _write_config(tmp_path)
    path.write_text(
        path.read_text().replace('schema_version: "1"', 'schema_version: "2"')
        + f"variant: cpu\nsources: {sources}\n"
    )
    with pytest.raises(DockerContextError, match=error):
        load_docker_context_config(path)


def test_load_config_normalizes_runtime_inputs(tmp_path: Path) -> None:
    (tmp_path / "runtime.txt").write_text("pyarrow==18.1.0\n", encoding="utf-8")
    config = load_docker_context_config(
        _write_config(
            tmp_path,
            python_block="\n".join(
                [
                    "  extras: [ray, checkpoint, lerobot]",
                    "  requirements: [runtime.txt]",
                    "  dependencies_locked: true",
                ]
            ),
        )
    )

    assert config.runtime_uid == 10001
    assert config.runtime_gid == 10001
    assert config.system_packages == ("ffmpeg", "tini")
    assert config.python_extras == ("checkpoint", "lerobot", "ray")
    assert config.dependencies_locked is True
    assert config.dependencies[0].source_name == "runtime.txt"
    assert config.normalized_dict()["runtime"] == {"uid": 10001, "gid": 10001}
    assert config.normalized_dict()["python"] == {
        "extras": ["checkpoint", "lerobot", "ray"],
        "requirements": ["runtime.txt"],
        "constraints": [],
        "overrides": [],
        "dependencies_locked": True,
    }


def test_load_config_accepts_explicit_non_root_runtime_identity(tmp_path: Path) -> None:
    config = load_docker_context_config(
        _write_config(
            tmp_path,
            runtime_block="runtime:\n  uid: 2000\n  gid: 2000",
        )
    )

    assert (config.runtime_uid, config.runtime_gid) == (2000, 2000)
    assert config.normalized_dict()["runtime"] == {"uid": 2000, "gid": 2000}


@pytest.mark.parametrize(
    ("runtime_block", "field"),
    [
        ("runtime:\n  uid: 0\n  gid: 2000", "runtime.uid"),
        ("runtime:\n  uid: true\n  gid: 2000", "runtime.uid"),
        ("runtime:\n  uid: 2000\n  gid: -1", "runtime.gid"),
        ("runtime:\n  uid: 2000\n  gid: user", "runtime.gid"),
    ],
)
def test_load_config_rejects_invalid_runtime_identity(
    tmp_path: Path,
    runtime_block: str,
    field: str,
) -> None:
    path = _write_config(tmp_path, runtime_block=runtime_block)

    with pytest.raises(DockerContextError, match=field):
        load_docker_context_config(path)


@pytest.mark.parametrize("extra", ["dev", "quality", "test", "lerobot-official"])
def test_load_config_rejects_non_runtime_extras(tmp_path: Path, extra: str) -> None:
    path = _write_config(tmp_path, python_block=f"  extras: [{extra}]")

    with pytest.raises(DockerContextError, match="non-runtime or unknown extras"):
        load_docker_context_config(path)


def test_load_config_rejects_dependency_outside_config_boundary(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-constraints.txt"
    outside.write_text("pyarrow==18.1.0\n", encoding="utf-8")
    path = _write_config(
        tmp_path,
        python_block="  extras: []\n  constraints: [../outside-constraints.txt]",
    )

    with pytest.raises(DockerContextError, match="escapes the config directory"):
        load_docker_context_config(path)


def test_load_config_rejects_dependency_under_credential_like_directory(
    tmp_path: Path,
) -> None:
    secret_dir = tmp_path / "secrets"
    secret_dir.mkdir()
    (secret_dir / "runtime.txt").write_text("pyarrow==18.1.0\n", encoding="utf-8")
    path = _write_config(
        tmp_path,
        python_block="  extras: []\n  requirements: [secrets/runtime.txt]",
    )

    with pytest.raises(DockerContextError, match="credential-like dependency path"):
        load_docker_context_config(path)


def test_load_config_rejects_credential_url(tmp_path: Path) -> None:
    (tmp_path / "runtime.txt").write_text(
        "--extra-index-url https://user:password@example.invalid/simple\n",
        encoding="utf-8",
    )
    path = _write_config(
        tmp_path,
        python_block="  extras: []\n  requirements: [runtime.txt]",
    )

    with pytest.raises(DockerContextError, match="credential-bearing URLs"):
        load_docker_context_config(path)


def test_load_config_requires_ffmpeg_and_tini(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    path.write_text(path.read_text(encoding="utf-8").replace("  - tini\n", ""), encoding="utf-8")

    with pytest.raises(DockerContextError, match="must include.*tini"):
        load_docker_context_config(path)


def test_load_config_rejects_non_digest_at_suffix(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "python:3.12-slim", "user:password@registry.example/recipe"
        ),
        encoding="utf-8",
    )

    with pytest.raises(DockerContextError, match="@ suffix must be a SHA-256 digest"):
        load_docker_context_config(path)


def test_load_config_rejects_credential_like_digest_reference(tmp_path: Path) -> None:
    path = _write_config(tmp_path)
    credential_like = "user:password@registry.example/recipe@sha256:" + "a" * 64
    path.write_text(
        path.read_text(encoding="utf-8").replace("python:3.12-slim", credential_like),
        encoding="utf-8",
    )

    with pytest.raises(DockerContextError, match="credential-free Docker image reference"):
        load_docker_context_config(path)


@pytest.mark.parametrize(
    "directive", ["-rother.txt", "--requirement=other.txt", "-cother.txt", "--constraint=other.txt"]
)
def test_load_config_rejects_all_nested_dependency_forms(tmp_path: Path, directive: str) -> None:
    (tmp_path / "runtime.txt").write_text(f"{directive}\n", encoding="utf-8")
    path = _write_config(
        tmp_path,
        python_block="  extras: []\n  requirements: [runtime.txt]",
    )

    with pytest.raises(DockerContextError, match="nested dependency files are not allowed"):
        load_docker_context_config(path)
