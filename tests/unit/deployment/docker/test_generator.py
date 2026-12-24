from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised by the Python 3.10 test job
    import tomli as tomllib

from recipe.deployment.docker import (
    DockerBuildPlan,
    DockerContextConfig,
    DockerContextError,
    build_docker_image,
    build_project_wheel,
    create_docker_context,
    generator,
)


def _inputs(
    tmp_path: Path,
    *,
    digest_pinned: bool = False,
    runtime_identity: tuple[int, int] | None = None,
    apt_mirror: str | None = None,
    pip_index_url: str | None = None,
) -> tuple[Path, Path]:
    (tmp_path / "constraints.txt").write_text(
        "PyYAML==6.0.2\npyarrow==18.1.0\n",
        encoding="utf-8",
    )
    base_image = "python:3.12-slim"
    if digest_pinned:
        base_image += "@sha256:" + "a" * 64
    runtime_block = ""
    if runtime_identity is not None:
        uid, gid = runtime_identity
        runtime_block = f"runtime:\n  uid: {uid}\n  gid: {gid}\n"
    mirror_block = ""
    if apt_mirror is not None:
        mirror_block += f"apt_mirror: {apt_mirror}\n"
    if pip_index_url is not None:
        mirror_block += f"pip_index_url: {pip_index_url}\n"
    config = tmp_path / "docker.yaml"
    config.write_text(
        f"""schema_version: "1"
base_image: {base_image}
image_name: roboflywheel/recipe:test
{runtime_block}{mirror_block}system_packages: [tini, ffmpeg]
python:
  extras: [oss, ray, checkpoint, lerobot]
  constraints: [constraints.txt]
  dependencies_locked: true
""",
        encoding="utf-8",
    )
    wheel = tmp_path / "roboflywheel_curator-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"wheel-content")
    return config, wheel


def _context_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _v2_inputs(tmp_path: Path, *, mirrored: bool = True) -> tuple[Path, Path]:
    config, wheel = _inputs(
        tmp_path,
        apt_mirror="http://mirrors.aliyun.com" if mirrored else None,
        pip_index_url="https://mirrors.aliyun.com/pypi/simple/" if mirrored else None,
    )
    content = config.read_text(encoding="utf-8").replace(
        'schema_version: "1"', 'schema_version: "2"'
    )
    content = content.replace(
        "extras: [oss, ray, checkpoint, lerobot]",
        "extras: [checkpoint, faiss, fk, lerobot, media, oss, ray]",
    )
    content += "variant: cpu\n"
    if mirrored:
        content += "huggingface_endpoint: https://hf-mirror.com\n"
    config.write_text(content, encoding="utf-8")
    return config, wheel


def test_fk_extra_is_locked_to_numpy_1_compatible_pin() -> None:
    root = Path(__file__).resolve().parents[4]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    packages = {package["name"]: package for package in lock["package"]}

    assert project["project"]["optional-dependencies"]["fk"] == ["pin==2.7.0"]
    assert packages["pin"]["version"] == "2.7.0"
    assert packages["cmeel-boost"]["version"] == "1.83.0"


def test_v2_minimal_cpu_installs_only_cpu_runtime_dependencies(tmp_path: Path) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "extras: [checkpoint, faiss, fk, lerobot, media, oss, ray]",
            "extras: []",
        ),
        encoding="utf-8",
    )
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")

    shared = "ray==2.58.0 numpy==1.26.4 opencv-python-headless==4.11.0.86"
    install = next(
        command
        for command in re.findall(r"^RUN (.*?)(?=\n\S|\Z)", dockerfile, re.MULTILINE | re.DOTALL)
        if "/opt/venv/bin/pip install" in command and shared in command
    )
    assert dockerfile.index(f"RUN {install}") < dockerfile.index('"/tmp/wheels/')
    assert "import cv2, numpy, ray" in dockerfile
    assert "torch==" not in dockerfile
    assert "transformers==" not in dockerfile


def test_v2_cpu_context_checks_pyarrow_compatibility_during_build(tmp_path: Path) -> None:
    config, wheel = _v2_inputs(tmp_path)
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")

    assert 'import pyarrow; assert pyarrow.__version__ == "25.0.1"' in dockerfile


def test_v2_cpu_context_contains_no_gpu_toolchain(tmp_path: Path) -> None:
    config, wheel = _v2_inputs(tmp_path)
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.count("python3.12 -m venv /opt/venv") == 1
    assert "/opt/vipe-env" not in dockerfile
    assert "/opt/dynhamer-env" not in dockerfile
    assert "/opt/uv-python" not in dockerfile
    assert "torch==" not in dockerfile
    assert "transformers==" not in dockerfile
    assert "python==3.12" not in dockerfile
    assert "cuda==12.8" not in dockerfile
    assert "torchvision==" not in dockerfile
    assert "torchaudio==" not in dockerfile
    assert "nvidia-vipe" not in dockerfile
    assert "torch-scatter" not in dockerfile
    assert "/opt/Dyn-HaMR" not in dockerfile
    assert "vllm==" not in dockerfile
    assert "modelscope==" not in dockerfile
    assert "HF_ENDPOINT=https://hf-mirror.com" in dockerfile
    assert "HF_HOME=/cache/huggingface" in dockerfile
    assert result.manifest["config"]["variant"] == "cpu"
    assert result.manifest["environment"] == {
        "python": "3.12",
        "cuda": None,
        "ray": "2.58.0",
        "numpy": "1.26.4",
        "pyarrow": "25.0.1",
        "opencv-python-headless": "4.11.0.86",
    }


def test_runtime_stage_persists_venv_on_login_shell_path(tmp_path: Path) -> None:
    # Debian base images reset PATH in /etc/profile for login shells, which
    # drops the ENV-injected venv and breaks the Ray launcher (`ray: command
    # not found` during head setup, observed on the ECS cluster with the
    # python:3.12-slim CPU image). /etc/profile.d is sourced after that reset
    # on both Debian and Ubuntu, so the runtime stage must persist the venv
    # PATH there instead of relying on ENV alone.
    config, wheel = _v2_inputs(tmp_path)
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    runtime_stage = dockerfile.split("FROM system AS runtime", 1)[1]
    assert "/etc/profile.d/recipe-venv.sh" in runtime_stage
    profile_line = next(
        line for line in runtime_stage.splitlines() if "/etc/profile.d/recipe-venv.sh" in line
    )
    assert "/opt/venv/bin" in profile_line
    assert "export PATH=" in profile_line


@pytest.mark.parametrize("identity", [(2000, 2000), (10001, 10001)])
def test_runtime_cache_is_owned_by_nonroot_identity(
    tmp_path: Path, identity: tuple[int, int]
) -> None:
    config, wheel = _v2_inputs(tmp_path)
    uid, gid = identity
    with config.open("a") as stream:
        stream.write(f"runtime:\n  uid: {uid}\n  gid: {gid}\n")
    context = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    runtime = (context.output_path / "Dockerfile").read_text().split("FROM system AS runtime")[1]
    mkdir = re.search(r"mkdir -p ([^\\\n]+)", runtime)
    chown = re.search(rf"chown {uid}:{gid} \\\n\s+([^\\\n]+)", runtime)
    assert mkdir is not None and "/cache" in mkdir.group(1).split()
    assert chown is not None and "/cache" in chown.group(1).split()
    assert runtime.index("chown") < runtime.index(f"USER {uid}:{gid}")
    assert "HF_HOME=/cache/huggingface" in runtime


@pytest.mark.parametrize("endpoint", [None, "https://hf.internal.example"])
def test_runtime_huggingface_endpoint_is_optional_and_configured(
    tmp_path: Path, endpoint: str | None
) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            "huggingface_endpoint: https://hf-mirror.com\n",
            "" if endpoint is None else f"huggingface_endpoint: {endpoint}\n",
        ),
        encoding="utf-8",
    )
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    runtime = (
        (result.output_path / "Dockerfile")
        .read_text(encoding="utf-8")
        .split("FROM system AS runtime", 1)[1]
    )
    assert ("HF_ENDPOINT=" in runtime) is (endpoint is not None)
    assert ("HF_HOME=" in runtime) is (endpoint is not None)
    if endpoint is not None:
        assert f"HF_ENDPOINT={endpoint}" in runtime
        assert result.manifest["config"]["huggingface_endpoint"] == endpoint


def test_context_generation_is_byte_deterministic_and_wheel_only(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path, digest_pinned=True)
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=first,
    )
    create_docker_context(config_path=config, wheel_path=wheel, output_path=second)

    assert _context_bytes(first) == _context_bytes(second)
    assert sorted(_context_bytes(first)) == [
        "Dockerfile",
        "README.md",
        "dependencies/constraints-00-constraints.txt",
        "entrypoint.sh",
        "manifest.json",
        "wheels/roboflywheel_curator-0.1.0-py3-none-any.whl",
    ]
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == first_result.manifest
    assert manifest["schema_version"] == "1"
    assert "sources" not in manifest
    assert "environment" not in manifest
    assert "variant" not in manifest["config"]
    assert manifest["locked"] == {
        "base_image": True,
        "image_reproducible": True,
        "python_dependencies": True,
    }
    assert manifest["dependencies"][0]["source"] == "constraints.txt"
    dockerfile = (first / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim@sha256:" in dockerfile
    assert "AS system" in dockerfile
    assert "FROM system AS builder" in dockerfile
    assert "FROM system AS runtime" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "ray start" not in dockerfile
    assert "COPY wheels/" in dockerfile
    assert "COPY ." not in dockerfile
    entrypoint = (first / "entrypoint.sh").read_text(encoding="utf-8")
    assert "${ROBOFLYWHEEL_REQUIRED_WRITABLE_PATHS:-/var/lib/roboflywheel/workspace}" in entrypoint
    assert 'exec "$@"' in entrypoint
    assert "ray start" not in entrypoint


def test_context_generation_renders_configured_runtime_identity(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path, runtime_identity=(2000, 2000))

    result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
    )

    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    entrypoint = (result.output_path / "entrypoint.sh").read_text(encoding="utf-8")
    readme = (result.output_path / "README.md").read_text(encoding="utf-8")
    assert "groupadd --gid 2000 recipe" in dockerfile
    assert "getent group 2000" in dockerfile
    assert "getent passwd 2000" in dockerfile
    assert "useradd --uid 2000 --gid 2000" in dockerfile
    assert "HOME=/home/recipe" in dockerfile
    assert "/home/recipe /workspace /cache /var/lib/roboflywheel/workspace" in dockerfile
    assert "USER 2000:2000" in dockerfile
    assert "writable by uid 2000" in entrypoint
    assert "UID/GID `2000:2000`" in readme
    assert result.manifest["config"]["runtime"] == {"uid": 2000, "gid": 2000}
    assert result.run_command[4] == "2000:2000"
    assert not any(item.startswith("EC_RUN_DIR=") for item in result.run_command)
    assert not any(item.startswith("EC_CHECKPOINT_DIR=") for item in result.run_command)
    assert "$PWD/outputs/roboflywheel:/var/lib/roboflywheel/workspace:rw" in result.run_command


def test_context_manifest_does_not_overstate_image_reproducibility(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path)

    result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
    )

    assert result.manifest["context_deterministic"] is True
    assert result.manifest["locked"]["base_image"] is False
    assert result.manifest["locked"]["image_reproducible"] is False


def test_context_generation_rejects_nonempty_output(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path)
    output = tmp_path / "context"
    output.mkdir()
    (output / "keep.txt").write_text("user data", encoding="utf-8")

    with pytest.raises(DockerContextError, match="must be empty"):
        create_docker_context(config_path=config, wheel_path=wheel, output_path=output)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "user data"


def test_template_rendering_rejects_unresolved_placeholders(monkeypatch) -> None:
    monkeypatch.setattr(generator, "_template", lambda name: "@@KNOWN@@\n@@MISSING@@\n")

    with pytest.raises(
        DockerContextError,
        match=r"broken\.tmpl contains unresolved placeholders: @@MISSING@@",
    ):
        generator._render_template("broken.tmpl", {"KNOWN": "value"})


def test_build_invokes_native_docker_after_context_generation(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path)
    calls: list[tuple[str, ...]] = []

    def runner(command: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        assert kwargs == {"check": True, "text": True}
        return subprocess.CompletedProcess(command, 0)

    result = build_docker_image(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
        runner=runner,
    )

    assert calls == [result.build_command]
    assert calls[0][:4] == ("docker", "build", "--tag", "roboflywheel/recipe:test")


def test_wheel_build_uses_clean_source_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "source"
    package = source / "recipe"
    stale_package = source / "build" / "lib" / "recipe" / "docker_context"
    package.mkdir(parents=True)
    stale_package.mkdir(parents=True)
    (source / "pyproject.toml").write_text("[build-system]\n", encoding="utf-8")
    (source / "README.md").write_text("project\n", encoding="utf-8")
    (source / "LICENSE").write_text("project license\n", encoding="utf-8")
    (source / "NOTICE").write_text("project notice\n", encoding="utf-8")
    (source / "docs").mkdir()
    (source / "docs/third-party-licenses.md").write_text("model terms\n", encoding="utf-8")
    (source / "docs/other.md").write_text("other docs\n", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (stale_package / "__init__.py").write_text("", encoding="utf-8")
    destination = tmp_path / "dist"

    def runner(command: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        snapshot = Path(command[-1])
        assert snapshot != source
        for name in ("LICENSE", "NOTICE", "docs/third-party-licenses.md"):
            assert (snapshot / name).read_bytes() == (source / name).read_bytes()
        assert not (snapshot / "docs/other.md").exists()
        assert (snapshot / "recipe" / "__init__.py").is_file()
        assert not (snapshot / "build").exists()
        assert kwargs == {"check": True, "text": True}
        (destination / "package.whl").write_bytes(b"wheel")
        return subprocess.CompletedProcess(command, 0)

    wheel = build_project_wheel(
        source_root=source,
        destination=destination,
        runner=runner,
    )

    assert wheel == destination / "package.whl"


def test_context_without_mirrors_keeps_stock_apt_and_pip(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path)

    result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
    )

    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    assert "RUN apt-get update" in dockerfile
    assert "sed -i" not in dockerfile
    assert "PIP_INDEX_URL" not in dockerfile
    assert "PIP_TRUSTED_HOST" not in dockerfile
    assert "apt_mirror" not in result.manifest["config"]
    assert "pip_index_url" not in result.manifest["config"]


def test_context_with_mirrors_rewrites_apt_hosts_and_sets_pip_index(tmp_path: Path) -> None:
    config, wheel = _inputs(
        tmp_path,
        apt_mirror="http://mirrors.cloud.aliyuncs.com",
        pip_index_url="https://mirrors.aliyun.com/pypi/simple/",
    )

    result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
    )

    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    assert r'sed -i "s|http://deb\.debian\.org|http://mirrors.cloud.aliyuncs.com|g' in dockerfile
    assert r"s|https://archive\.ubuntu\.com|http://mirrors.cloud.aliyuncs.com|g" in dockerfile
    assert r"s|https://security\.ubuntu\.com|http://mirrors.cloud.aliyuncs.com|g" in dockerfile
    assert "/etc/apt/sources.list.d/*.sources" in dockerfile
    assert "PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/" in dockerfile
    assert "PIP_TRUSTED_HOST" not in dockerfile
    assert result.manifest["config"]["apt_mirror"] == "http://mirrors.cloud.aliyuncs.com"
    assert result.manifest["config"]["pip_index_url"] == "https://mirrors.aliyun.com/pypi/simple/"
    assert "cp -a /etc/apt /tmp/recipe-apt-original" in dockerfile
    assert "cp -a /tmp/recipe-apt-original/. /etc/apt/" in dockerfile
    assert "apt-get update -o APT::Update::Error-Mode=any" in dockerfile
    assert "--index-url https://pypi.org/simple/" in dockerfile


def test_context_with_http_pip_index_adds_trusted_host_with_port(tmp_path: Path) -> None:
    config, wheel = _inputs(tmp_path, pip_index_url="http://mirror.internal:8080/pypi/simple/")

    result = create_docker_context(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
    )

    dockerfile = (result.output_path / "Dockerfile").read_text(encoding="utf-8")
    assert "PIP_INDEX_URL=http://mirror.internal:8080/pypi/simple/" in dockerfile
    assert "PIP_TRUSTED_HOST=mirror.internal:8080" in dockerfile


@pytest.mark.parametrize(
    ("apt_mirror", "pip_index_url", "message"),
    [
        ("http://mirrors.example.com/debian", None, "must identify a mirror host without a path"),
        ("ftp://mirrors.example.com", None, r"must be an absolute http\(s\) URL"),
        (None, "https://user:secret@mirrors.example.com/simple/", "must not contain credentials"),
        (None, "https://mirrors.example.com/pypi simple", "must not contain whitespace"),
        (
            None,
            "https://mirrors.example.com/$PATH/simple/",
            "path contains characters that must be percent-encoded",
        ),
    ],
)
def test_context_rejects_invalid_mirror_configuration(
    tmp_path: Path,
    apt_mirror: str | None,
    pip_index_url: str | None,
    message: str,
) -> None:
    config, wheel = _inputs(tmp_path, apt_mirror=apt_mirror, pip_index_url=pip_index_url)

    with pytest.raises(DockerContextError, match=message):
        create_docker_context(
            config_path=config,
            wheel_path=wheel,
            output_path=tmp_path / "context",
        )


def _custom_plan(base: DockerContextConfig, root: Mapping[str, Any]) -> DockerBuildPlan:
    assert base.variant == root["variant"] == "custom"
    return DockerBuildPlan(
        settings={},
        sources={},
        environment={"numpy": "1.26.4"},
        builder_image="python:3.12",
        builder_setup="",
        install="RUN pip install numpy==1.26.4",
        build_steps="",
        runtime_copies="",
        runtime_env=("CUSTOM_IMAGE=1",),
        sanity_check="RUN python -c 'import numpy'",
        readme="Custom environment.",
    )


def test_explicit_variant_is_scoped_to_one_build(tmp_path: Path) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(config.read_text().replace("variant: cpu", "variant: custom"))

    result = build_docker_image(
        config_path=config,
        wheel_path=wheel,
        output_path=tmp_path / "context",
        variants={"custom": _custom_plan},
        runner=lambda command, **kwargs: subprocess.CompletedProcess(command, 0),
    )
    dockerfile = (result.output_path / "Dockerfile").read_text()
    assert "FROM python:3.12 AS builder" in dockerfile
    assert "RUN python3.12 -m venv /opt/venv" in dockerfile
    assert "CUSTOM_IMAGE=1" in dockerfile
    assert result.manifest["environment"] == {"numpy": "1.26.4"}
    assert result.manifest["locked"]["python_dependencies"] is False
    with pytest.raises(DockerContextError, match="unsupported Docker variant"):
        create_docker_context(config_path=config, wheel_path=wheel, output_path=tmp_path / "other")


@pytest.mark.parametrize("asset_version", [1, 2])
def test_variant_copies_runtime_files_before_model_prewarm(
    tmp_path: Path, asset_version: int
) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(
        config.read_text().replace("variant: cpu", "variant: custom")
        + f"prewarm_models: true\nmodel_assets_version: {asset_version}\n"
    )
    copy = "COPY --from=builder /opt/variant /opt/variant"

    def plan(base: DockerContextConfig, root: Mapping[str, Any]) -> DockerBuildPlan:
        return replace(
            _custom_plan(base, root),
            build_steps="RUN mkdir /opt/variant && touch /opt/variant/model.bin",
            runtime_copies=copy,
        )

    output = tmp_path / "context"
    create_docker_context(
        config_path=config, wheel_path=wheel, output_path=output, variants={"custom": plan}
    )
    text = (output / "Dockerfile").read_text()
    bootstrap = "/opt/venv/bin/python /opt/recipe-extensions/extension-bootstrap.py"
    assert text.count(bootstrap) == 1
    assert text.index("COPY --from=builder /opt/venv") < text.index(copy) < text.index(bootstrap)
    assert text.index(bootstrap) < text.index("python_environment seal")


@pytest.mark.parametrize("version", ["3.10", "3.11", "3.12", "3.13"])
def test_variant_uses_declared_python_for_venv(tmp_path: Path, version: str) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(
        config.read_text().replace("variant: cpu", "variant: custom").replace("3.12", version)
    )

    def plan(base: DockerContextConfig, root: Mapping[str, Any]) -> DockerBuildPlan:
        return replace(
            _custom_plan(base, root),
            builder_image=base.base_image,
            environment={"python": version},
        )

    output = tmp_path / "context"
    result = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=output, variants={"custom": plan}
    )
    assert result.manifest["environment"]["python"] == version
    assert f"RUN python{version} -m venv /opt/venv" in (output / "Dockerfile").read_text()


@pytest.mark.parametrize("version", ["3.9", "3.14", "3.11.2", "3.11 -V", "", None, 3.11])
def test_invalid_variant_python_fails_before_context_creation(tmp_path: Path, version: Any) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(config.read_text().replace("variant: cpu", "variant: custom"))

    def plan(base: DockerContextConfig, root: Mapping[str, Any]) -> DockerBuildPlan:
        return replace(_custom_plan(base, root), environment={"python": version})

    output = tmp_path / "context"
    with pytest.raises(DockerContextError, match="environment.*python"):
        create_docker_context(
            config_path=config, wheel_path=wheel, output_path=output, variants={"custom": plan}
        )
    assert not output.exists()


def test_gpu_variant_requires_external_generator(tmp_path: Path) -> None:
    config, wheel = _v2_inputs(tmp_path)
    config.write_text(config.read_text().replace("variant: cpu", "variant: gpu") + "gpu: {}\n")
    with pytest.raises(DockerContextError, match="unsupported Docker variant"):
        create_docker_context(
            config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
        )
    assert not (tmp_path / "context").exists()


def test_public_docker_example_installs_training_samples(tmp_path: Path) -> None:
    wheel = tmp_path / "recipe-1-py3-none-any.whl"
    wheel.write_bytes(b"wheel")
    example = Path(__file__).resolve().parents[4] / "examples/config/docker.yaml"
    result = create_docker_context(
        config_path=example, wheel_path=wheel, output_path=tmp_path / "context"
    )
    assert "training-samples" in (result.output_path / "Dockerfile").read_text()
