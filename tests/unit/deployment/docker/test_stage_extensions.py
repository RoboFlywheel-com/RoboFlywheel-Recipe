from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from recipe.cli import docker
from recipe.deployment.docker import DockerContextError, create_docker_context

SOURCE = """from recipe.stage import Operator, OperatorProperties, component, ComponentKind
STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}
@component(name="customer_docker_probe", kind=ComponentKind.OPERATOR)
class Probe(Operator):
    def __init__(self):
        raise RuntimeError("build must not construct Stage instances")
    def process_episode(self, episode):
        pass
"""


@pytest.fixture(autouse=True)
def subprocess_source_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[4]))


def make_config(tmp_path: Path, source: str = SOURCE, **extra: object) -> Path:
    (tmp_path / "user.py").write_text(source)
    config = {
        "schema_version": "1",
        "base_image": "example/framework@sha256:" + "a" * 64,
        "image_name": "example/customer:local",
        "system_packages": ["ffmpeg", "tini"],
        "stage_extensions": {"contract_version": 1, "files": [{"path": "user.py"}]},
        **extra,
    }
    path = tmp_path / "docker.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("with_wheel", [False, True], ids=["derived", "wheel"])
def test_environment_is_sealed_after_extension_install_and_verified_as_the_worker(
    tmp_path: Path, with_wheel: bool
) -> None:
    config = make_config(tmp_path, python={"extras": ["media"]})
    wheel = None
    if with_wheel:
        wheel = tmp_path / "roboflywheel_curator-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"wheel")
    output = create_docker_context(
        config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
    )
    dockerfile = (output.output_path / "Dockerfile").read_text()
    environment = "RUN /opt/venv/bin/python -m recipe.common.model_assets.python_environment"
    seal = dockerfile.index(environment + " seal")
    remove_inherited = dockerfile.index(
        "rm -f /opt/venv/share/roboflywheel-curator/python-environment-v1.json"
    )
    assert remove_inherited < seal
    if not with_wheel:
        assert dockerfile.index("USER 0") < remove_inherited < dockerfile.rindex("pip install")
    assert dockerfile.rindex("pip install") < seal
    assert dockerfile.rindex("extension-bootstrap.py") < seal
    assert seal < dockerfile.rindex("USER ") < dockerfile.index(environment + " verify")


def test_derived_image_uses_only_frozen_explicit_source_no_framework_wheel(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    (tmp_path / ".env").write_text("not a build input")
    first = create_docker_context(config_path=config, output_path=tmp_path / "one")
    second = create_docker_context(config_path=config, output_path=tmp_path / "two")
    names = [p.relative_to(first.output_path) for p in first.output_path.rglob("*") if p.is_file()]
    assert names
    assert all(
        (first.output_path / name).read_bytes() == (second.output_path / name).read_bytes()
        for name in names
    )
    assert not (first.output_path / "wheels").exists()
    assert not any(p.name == ".env" for p in first.output_path.rglob("*"))
    manifest = first.manifest
    assert manifest["framework"]["source"] == "base-image"
    reference = manifest["stage_extensions"]["bundles"][0]
    assert reference["sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    snapshot = first.output_path / "extensions" / "v1" / reference["bundle_digest"] / "stage.py"
    assert snapshot.read_text() == SOURCE
    dockerfile = (first.output_path / "Dockerfile").read_text()
    assert "COPY wheels" not in dockerfile
    assert "COPY extensions/ /opt/recipe-extensions/extensions/" in dockerfile
    assert "extension-bootstrap.py" in dockerfile
    assert "python-environment.txt" in dockerfile
    assert str(tmp_path / "user.py") not in json.dumps(manifest)
    (tmp_path / "user.py").unlink()
    subprocess.run(
        [sys.executable, str(first.output_path / "extension-bootstrap.py"), str(first.output_path)],
        check=True,
    )
    fragment = json.loads((first.output_path / "deployment-extensions.json").read_text())
    assert fragment["runtime"]["stage_extensions"]["files"][0]["sha256"] == reference["sha256"]


@pytest.mark.parametrize("asset_version", [1, 2])
def test_generated_prewarm_reuses_runtime_asset_identity_and_explicit_bindings(
    tmp_path: Path,
    asset_version: int,
) -> None:
    model = b"fixture model bytes"
    source = SOURCE.replace(
        '@component(name="customer_docker_probe", kind=ComponentKind.OPERATOR)',
        """from recipe.stage import StageRuntimeSpec, ModelAssetSpec, ModelFileSpec
def prepare(context):
    (context.directory / "model.bin").write_bytes(b"fixture model bytes")
SPEC = StageRuntimeSpec(1, (ModelAssetSpec("weights", (
    ModelFileSpec("model.bin", "SHA_PLACEHOLDER"),
)),), prepare=prepare, prepare_version="1")
@component(name="customer_docker_probe", kind=ComponentKind.OPERATOR, runtime=SPEC)""".replace(
            "SHA_PLACEHOLDER", hashlib.sha256(model).hexdigest()
        ),
    )
    config = make_config(tmp_path, source, prewarm_models=True, model_assets_version=asset_version)
    generated = create_docker_context(config_path=config, output_path=tmp_path / "context")
    root = generated.output_path
    subprocess.run([sys.executable, str(root / "extension-bootstrap.py"), str(root)], check=True)
    fragment = json.loads((root / "deployment-extensions.json").read_text())
    policy = fragment["runtime"]["model_assets"]
    if asset_version == 1:
        binding = policy["bindings"][0]
        assert binding["stage"] == "customer_docker_probe"
        assert binding["model"] == "weights"
        asset_root = Path(binding["root"])
    else:
        assert policy["contract_version"] == 2
        assert "bindings" not in policy
        seed = Path(policy["seed_roots"][0])
        asset_root = next((seed / "assets/v2").iterdir())
        manifest = json.loads((root / "model-assets-manifest.json").read_text())
        assert asset_root.name in manifest["assets"]
        dockerfile = (root / "Dockerfile").read_text()
        assert "--mount=type=cache,target=/var/cache/recipe-model-assets" in dockerfile
        # Recreating the build cache must not remove the image's delivered files.
        shutil.rmtree(root / "build-model-cache")
    assert (asset_root / "model.bin").read_bytes() == model
    assert "customer_docker_probe" in generated.manifest["stage_runtime_contracts"]
    before = (asset_root / "model.bin").stat().st_mtime_ns
    subprocess.run([sys.executable, str(root / "extension-bootstrap.py"), str(root)], check=True)
    assert (asset_root / "model.bin").stat().st_mtime_ns == before


def test_v2_prewarm_code_update_reuses_build_cache(tmp_path: Path) -> None:
    counter = tmp_path / "conversions"
    model = b"build model"
    source = SOURCE.replace(
        '@component(name="customer_docker_probe", kind=ComponentKind.OPERATOR)',
        f'''from recipe.stage import StageRuntimeSpec, ModelAssetSpec, ModelFileSpec
def prepare(context):
    with open({str(counter)!r}, "a") as stream:
        stream.write("converted\\n")
    (context.directory / "model.bin").write_bytes({model!r})
SPEC = StageRuntimeSpec(1, (ModelAssetSpec("weights", (
    ModelFileSpec("model.bin", "{hashlib.sha256(model).hexdigest()}"),
)),), prepare=prepare, prepare_version="1")
@component(name="customer_docker_probe", kind=ComponentKind.OPERATOR, runtime=SPEC)''',
    )
    cache = tmp_path / "build-cache"
    manifests = []
    for index in range(2):
        config = make_config(
            tmp_path,
            source + f"\n# code version {index}\n",
            prewarm_models=True,
            model_assets_version=2,
        )
        root = create_docker_context(
            config_path=config, output_path=tmp_path / str(index)
        ).output_path
        subprocess.run(
            [sys.executable, str(root / "extension-bootstrap.py"), str(root), str(cache)],
            check=True,
        )
        manifests.append(json.loads((root / "model-assets-manifest.json").read_text()))
    assert counter.read_text().splitlines() == ["converted"]
    assert manifests[0]["assets"] == manifests[1]["assets"]


@pytest.mark.parametrize("value", [0, 3, True, "2"])
def test_invalid_model_asset_build_version_fails(tmp_path: Path, value: object) -> None:
    config = make_config(tmp_path, prewarm_models=True, model_assets_version=value)
    with pytest.raises(DockerContextError, match="model_assets_version"):
        create_docker_context(config_path=config, output_path=tmp_path / "context")


@pytest.mark.parametrize("with_wheel", [False, True], ids=["derived", "wheel"])
@pytest.mark.parametrize("umask", [0o022, 0o077], ids=["default-umask", "private-umask"])
def test_image_extensions_are_readable_by_non_root_runtime_user(
    tmp_path: Path, with_wheel: bool, umask: int
) -> None:
    config = make_config(tmp_path)
    wheel = None
    if with_wheel:
        wheel = tmp_path / "recipe-0.1.0-py3-none-any.whl"
        wheel.write_bytes(b"wheel")
    previous_umask = os.umask(umask)
    try:
        generated = create_docker_context(
            config_path=config, wheel_path=wheel, output_path=tmp_path / "context"
        )
        root = generated.output_path
        subprocess.run(
            [sys.executable, str(root / "extension-bootstrap.py"), str(root)], check=True
        )
    finally:
        os.umask(previous_umask)
    bundle = next((root / "extensions/v1").iterdir())
    assert stat.S_IMODE(bundle.stat().st_mode) == 0o700
    dockerfile = (root / "Dockerfile").read_text()
    repair = next(line for line in dockerfile.splitlines() if line.startswith("RUN chmod -R"))
    assert dockerfile.index("extension-bootstrap.py") < dockerfile.index(repair)
    assert dockerfile.index("python-environment.txt") < dockerfile.index(repair)
    assert dockerfile.index(repair) < dockerfile.rindex("USER 10001:10001")

    # Docker COPY retains the private bundle mode but changes ownership to root.
    image_root = tmp_path / "image-extensions"
    shutil.copytree(root, image_root)
    subprocess.run(
        [
            "sh",
            "-c",
            repair.removeprefix("RUN ").replace(
                "/opt/recipe-extensions", shlex.quote(str(image_root))
            ),
        ],
        check=True,
    )
    for path in (image_root, *image_root.rglob("*")):
        mode = path.stat().st_mode
        assert mode & stat.S_IROTH, path
        if path.is_dir():
            assert mode & stat.S_IXOTH, path
        assert not mode & (stat.S_IWGRP | stat.S_IWOTH), path
    assert stat.S_IMODE(bundle.stat().st_mode) == 0o700
    fragment = json.loads((image_root / "deployment-extensions.json").read_text())
    entry = fragment["runtime"]["stage_extensions"]["files"][0]
    source = image_root / Path(entry["path"]).relative_to(root)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == entry["sha256"]


def test_external_build_requires_fixed_base_and_validates_source_sha(tmp_path: Path) -> None:
    config = make_config(tmp_path, base_image="example/framework:latest")
    with pytest.raises(DockerContextError, match="digest-pinned"):
        create_docker_context(config_path=config, output_path=tmp_path / "context")
    config = make_config(
        tmp_path,
        stage_extensions={
            "contract_version": 1,
            "files": [{"path": "user.py", "sha256": "0" * 64}],
        },
    )
    with pytest.raises(DockerContextError, match="sha256 mismatch"):
        create_docker_context(config_path=config, output_path=tmp_path / "context")
    assert not (tmp_path / "context").exists()


def test_cli_external_stage_file_can_derive_without_wheel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = make_config(tmp_path)
    document = yaml.safe_load(config.read_text())
    document.pop("stage_extensions")
    config.write_text(yaml.safe_dump(document))
    result = docker.main(
        [
            "create",
            "--config",
            str(config),
            "--stage-file",
            str(tmp_path / "user.py"),
            "--output",
            str(tmp_path / "context"),
        ]
    )
    assert result == 0
    assert "build_command=docker build" in capsys.readouterr().out
    assert not (tmp_path / "context" / "wheels").exists()


def test_no_wheel_without_external_stage_is_explicit_error(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    document = yaml.safe_load(config.read_text())
    document.pop("stage_extensions")
    config.write_text(yaml.safe_dump(document))
    with pytest.raises(DockerContextError, match="wheel path is required"):
        create_docker_context(config_path=config, output_path=tmp_path / "context")


@pytest.mark.parametrize("endpoint", [None, "https://hf.internal.example"])
def test_derived_image_applies_optional_huggingface_endpoint_before_prewarm(
    tmp_path: Path, endpoint: str | None
) -> None:
    config = make_config(tmp_path, huggingface_endpoint=endpoint, prewarm_models=True)
    generated = create_docker_context(config_path=config, output_path=tmp_path / "context")
    dockerfile = (generated.output_path / "Dockerfile").read_text()
    assert ("HF_ENDPOINT=" in dockerfile) is (endpoint is not None)
    assert ("HF_HOME=" in dockerfile) is (endpoint is not None)
    if endpoint is not None:
        assert f"ENV HF_ENDPOINT={endpoint}" in dockerfile
        assert "HF_HOME=/cache/huggingface" in dockerfile
        assert dockerfile.index("HF_ENDPOINT=") < dockerfile.index("extension-bootstrap.py")
        assert generated.manifest["config"]["huggingface_endpoint"] == endpoint
