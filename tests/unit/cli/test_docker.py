from __future__ import annotations

from pathlib import Path

from recipe.cli import docker
from recipe.deployment.docker.generator import GeneratedContext


def test_create_cli_prints_explicit_commands(monkeypatch, capsys, tmp_path: Path) -> None:
    generated = GeneratedContext(
        output_path=tmp_path / "context",
        image_name="example:test",
        manifest={},
    )
    observed = {}

    def fake_create_or_build_from_source(**kwargs):
        observed.update(kwargs)
        return generated

    monkeypatch.setattr(docker, "create_or_build_from_source", fake_create_or_build_from_source)

    result = docker.main(
        [
            "create",
            "--config",
            "docker.yaml",
            "--wheel",
            "package.whl",
            "--output",
            "context",
        ]
    )

    assert result == 0
    assert observed == {
        "command": "create",
        "config_path": "docker.yaml",
        "output_path": "context",
        "wheel_path": "package.whl",
        "build_wheel": False,
    }
    output = capsys.readouterr().out
    assert f"context={generated.output_path}" in output
    assert "build_command=docker build --tag example:test" in output
    assert "run_command=docker run" in output
