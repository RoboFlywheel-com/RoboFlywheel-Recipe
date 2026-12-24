"""Declarative model initialization: purity, integrity, concurrency and legacy hooks."""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, ContractError
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, ComponentRegistry, component
from recipe.common.core.stage import initialize_stage
from recipe.common.core.stage_runtime import (
    ModelAssetSpec,
    ModelAssetsPolicy,
    ModelFileSpec,
    ModelPreparationContext,
    RuntimeDependency,
    StageRuntimeBinding,
    StageRuntimeSpec,
)
from recipe.common.model_assets import preparation

CONTENT = b"small immutable test model"
DIGEST = hashlib.sha256(CONTENT).hexdigest()


def convert(context: ModelPreparationContext) -> None:
    (context.directory / "output.bin").write_bytes((context.directory / "input.bin").read_bytes())


SPEC = StageRuntimeSpec(
    contract_version=1,
    models=(
        ModelAssetSpec(
            "detector",
            (
                ModelFileSpec("input.bin", DIGEST, "https://example.invalid/model"),
                ModelFileSpec("output.bin", DIGEST),
            ),
        ),
    ),
    prepare=convert,
    prepare_version="copy-v1",
)


@pytest.mark.parametrize(
    "installed, valid",
    [
        ({"runtime-cpu": "1.0"}, True),
        ({"runtime-gpu": "1.0"}, True),
        ({"runtime-cpu": "0.9", "runtime-gpu": "1.0"}, True),
        ({}, False),
        ({"runtime-gpu": "0.9"}, False),
    ],
)
def test_runtime_dependency_accepts_exact_cpu_or_gpu_distribution(
    monkeypatch, installed, valid
) -> None:
    def version(package):
        if package not in installed:
            raise preparation.PackageNotFoundError(package)
        return installed[package]

    monkeypatch.setattr(preparation, "version", version)
    spec = replace(
        SPEC,
        dependencies=(RuntimeDependency(cpu="runtime-cpu==1.0", gpu="runtime-gpu==1.0"),),
    )
    identity = spec.identity(ToyOperator)
    assert identity == json.loads(json.dumps(identity))
    assert identity["dependencies"] == [{"cpu": "runtime-cpu==1.0", "gpu": "runtime-gpu==1.0"}]
    if valid:
        preparation.check_dependencies(spec.dependencies)
    else:
        with pytest.raises(ConfigurationError, match="model (dependency|requires)"):
            preparation.check_dependencies(spec.dependencies)


def test_dependency_alternatives_work_in_conversion_interpreter() -> None:
    actual = preparation.version("packaging")
    preparation.check_dependencies(
        (RuntimeDependency(cpu=f"packaging=={actual}", gpu="missing-test-runtime==1.0"),),
        sys.executable,
    )
    with pytest.raises(ConfigurationError, match="missing model dependency"):
        preparation.check_dependencies(
            (RuntimeDependency(cpu="missing-cpu-runtime==1.0", gpu="missing-gpu-runtime==1.0"),),
            sys.executable,
        )


@pytest.mark.parametrize(
    "dependency",
    [
        RuntimeDependency(cpu="runtime-cpu>=1", gpu="runtime-gpu==1"),
        RuntimeDependency(cpu="runtime-cpu==1", gpu=""),
    ],
)
def test_runtime_alternatives_still_require_exact_pins(dependency) -> None:
    with pytest.raises(ConfigurationError, match="pin exact"):
        replace(SPEC, dependencies=(dependency,))


@component(name="toy_model", kind=ComponentKind.OPERATOR, runtime=SPEC)
class ToyOperator(Operator):
    def __init__(self) -> None:
        super().__init__(name="toy_model", properties=OperatorProperties(True, True, False, True))
        self.calls: list[str] = []

    def setup_on_node(self) -> None:
        self.calls.append("node")

    def setup(self) -> None:
        assert self.runtime.model_path("detector", "output.bin").read_bytes() == CONTENT
        self.calls.append("load")

    def process_episode(self, episode: Episode) -> None:
        self.calls.append("infer")


def binding(root: Path, **kwargs) -> StageRuntimeBinding:
    return StageRuntimeBinding(
        "toy_model",
        SPEC,
        json.dumps(SPEC.identity(ToyOperator), sort_keys=True),
        ModelAssetsPolicy(root, **kwargs),
    )


def test_hub_client_only_required_for_uncached_hf_files(tmp_path, monkeypatch):
    file = ModelFileSpec("input.bin", DIGEST, "hf://owner/repo/input.bin", "a" * 40)
    spec = StageRuntimeSpec(contract_version=1, models=(ModelAssetSpec("detector", (file,)),))
    cache = tmp_path / "cache"
    value = StageRuntimeBinding(
        "toy_model",
        spec,
        json.dumps(spec.identity(ToyOperator), sort_keys=True),
        ModelAssetsPolicy(cache, contract_version=2, offline=True),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(ConfigurationError, match="Install 'huggingface-hub"):
        preparation.prepare_models(value)

    def download(**kwargs):
        assert kwargs == {
            "repo_id": "owner/repo",
            "filename": file.name,
            "revision": file.revision,
            "cache_dir": str(cache / "huggingface"),
            "local_files_only": True,
        }
        source = tmp_path / "source.bin"
        source.write_bytes(CONTENT)
        return source

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    ready = preparation.prepare_models(value)
    assert ready.model_path("detector", file.name).read_bytes() == CONTENT
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    cached = preparation.prepare_models(value)
    assert cached.model_path("detector", file.name).read_bytes() == CONTENT


class Response(io.BytesIO):
    url = "https://example.invalid/model"


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    log = tmp_path / "downloads"

    def download(*args, **kwargs):
        with log.open("a") as stream:
            stream.write(f"{os.getpid()}\n")
        time.sleep(0.03)
        return Response(CONTENT)

    monkeypatch.setattr(preparation, "urlopen", download)
    return log


def test_static_discovery_and_binding_do_not_prepare(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("static code performed model I/O")

    monkeypatch.setattr(preparation, "prepare_models", forbidden)
    registry = ComponentRegistry(model_assets=ModelAssetsPolicy(tmp_path / "absent"))
    registry.register_declared(ToyOperator, dependencies={})
    registry.validate_parameters("toy_model", kind=ComponentKind.OPERATOR)
    stage = registry.create("toy_model", kind=ComponentKind.OPERATOR)
    assert isinstance(stage, ToyOperator)
    assert stage.worker_setup_signature == (True, True)
    assert ToyOperator.describe(name="toy", parameters={})[0].worker_setup_signature == (True, True)
    assert stage.calls == []
    assert not (tmp_path / "absent").exists()
    assert stage.fusion_barrier


def test_cold_hot_and_instance_lifetime(tmp_path, downloads, monkeypatch):
    stage = ToyOperator()
    stage.bind_runtime(binding(tmp_path / "cache"))
    initialize_stage(stage)
    initialize_stage(stage)
    assert stage.calls == ["node", "load"]
    stage.process_episode(None)  # type: ignore[arg-type]
    stage.process_episode(None)  # type: ignore[arg-type]
    assert stage.calls == ["node", "load", "infer", "infer"]
    monkeypatch.setattr(preparation, "urlopen", lambda *a, **k: pytest.fail("hot network"))
    second = ToyOperator()
    second.bind_runtime(binding(tmp_path / "cache", offline=True))
    initialize_stage(second)
    assert second.calls == ["node", "load"]
    assert len(downloads.read_text().splitlines()) == 1


def _prepare_child(value: StageRuntimeBinding) -> None:
    preparation.prepare_models(value)


def test_two_processes_prepare_same_key_once(tmp_path, downloads):
    context = multiprocessing.get_context("fork")
    children = [
        context.Process(target=_prepare_child, args=(binding(tmp_path / "cache"),))
        for _ in range(2)
    ]
    for child in children:
        child.start()
    for child in children:
        child.join(15)
        assert not child.is_alive()
        assert child.exitcode == 0
    assert len(downloads.read_text().splitlines()) == 1


def test_corrupt_cache_offline_failure_then_online_repair(tmp_path, downloads):
    value = binding(tmp_path / "cache")
    ready = preparation.prepare_models(value)
    ready.model_path("detector", "output.bin").write_bytes(b"corrupt")
    with pytest.raises(ConfigurationError, match="offline"):
        preparation.prepare_models(replace(value, policy=replace(value.policy, offline=True)))
    repaired = preparation.prepare_models(value)
    assert repaired.model_path("detector", "output.bin").read_bytes() == CONTENT
    assert len(downloads.read_text().splitlines()) == 2


def test_readonly_override_never_repaired(tmp_path, downloads):
    source = tmp_path / "source"
    source.mkdir()
    (source / "input.bin").write_bytes(CONTENT)
    (source / "output.bin").write_bytes(b"wrong")
    with pytest.raises(ConfigurationError, match="read-only"):
        preparation.prepare_models(
            binding(tmp_path / "cache", bindings=(("toy_model", "detector", source),))
        )
    assert (source / "output.bin").read_bytes() == b"wrong"
    assert not downloads.exists()


def test_failed_source_never_becomes_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, "urlopen", lambda *a, **k: Response(b"truncated"))
    stage = ToyOperator()
    stage.bind_runtime(binding(tmp_path / "cache"))
    with pytest.raises(ContractError, match="SHA256"):
        initialize_stage(stage)
    assert stage.calls == []
    assert not list((tmp_path / "cache").rglob("manifest.json"))
    with pytest.raises(ContractError, match="failed"):
        initialize_stage(stage)


def test_code_drift_rejected_before_preparing(tmp_path, downloads):
    stage = ToyOperator()
    value = binding(tmp_path / "cache")
    stage.bind_runtime(replace(value, identity_json="{}"))
    with pytest.raises(ContractError, match="implementation differs"):
        initialize_stage(stage)
    assert not downloads.exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../b", "a\\b", "a//b"])
def test_asset_paths_cannot_escape(name):
    with pytest.raises(ConfigurationError):
        ModelFileSpec(name, DIGEST)


def test_unknown_versions_and_unfixed_sources_fail():
    with pytest.raises(ConfigurationError, match="version"):
        replace(SPEC, contract_version=2)
    with pytest.raises(ConfigurationError, match="fixed commit"):
        ModelFileSpec("input", DIGEST, "hf://owner/repo/file", "main")
    with pytest.raises(ConfigurationError, match="credentials"):
        ModelFileSpec("input", DIGEST, "https://example.com/model?token=secret")


def test_legacy_hooks_unchanged():
    class Legacy(Operator):
        def __init__(self):
            super().__init__(name="legacy", properties=OperatorProperties(True, True, False, True))
            self.calls = []

        def setup_on_node(self):
            self.calls.append("node")

        def setup(self):
            self.calls.append("setup")

        def process_episode(self, episode):
            pass

    stage = Legacy()
    initialize_stage(stage)
    assert stage.calls == ["node", "setup"]
    assert stage.runtime_contract is None
    assert not stage.fusion_barrier


def test_v2_content_identity_ignores_names_sources_and_file_order():
    asset = SPEC.models[0]
    changed = ModelAssetSpec(
        "renamed",
        tuple(
            replace(file, source="https://other.invalid/model") if file.source else file
            for file in reversed(asset.files)
        ),
    )
    assert asset.asset_id == changed.asset_id
    expected = {
        "asset_schema": 2,
        "files": [
            {"name": "input.bin", "sha256": DIGEST},
            {"name": "output.bin", "sha256": DIGEST},
        ],
    }
    assert (
        asset.asset_id
        == hashlib.sha256(
            json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    assert (
        replace(asset, files=(replace(asset.files[0], sha256="0" * 64),)).asset_id != asset.asset_id
    )


def test_v2_code_change_reuses_files_but_keeps_preparation_provenance(tmp_path, downloads):
    value = binding(tmp_path / "cache", contract_version=2)
    first = preparation.prepare_models(value)
    path = first.model_path("detector", "output.bin")
    manifest = path.parent / "manifest.json"
    before = manifest.read_bytes(), path.stat().st_mtime_ns
    changed = replace(value, identity_json=json.dumps({"implementation_sha256": "f" * 64}))
    changed = replace(changed, policy=replace(value.policy, offline=True, prepare_python="/absent"))
    second = preparation.prepare_models(changed)
    assert second.model_path("detector", "output.bin") == path
    assert before == (manifest.read_bytes(), path.stat().st_mtime_ns)
    assert json.loads(before[0])["preparation"]["runtime_identity"] == value.identity
    assert len(downloads.read_text().splitlines()) == 1


def test_v2_seed_is_read_only_and_needs_no_cache_or_converter(tmp_path, downloads):
    seed = tmp_path / "seed"
    prepared = preparation.prepare_models(binding(seed, contract_version=2))
    value = binding(
        tmp_path / "uncreated-cache",
        contract_version=2,
        seed_roots=(seed,),
        offline=True,
        prepare_python="/absent",
    )
    result = preparation.prepare_models(value)
    assert result.paths == prepared.paths
    assert not value.policy.cache_root.exists()
    assert len(downloads.read_text().splitlines()) == 1


def test_v2_seed_miss_falls_back_but_corrupt_seed_does_not(tmp_path, downloads):
    empty = tmp_path / "empty-seed"
    empty.mkdir()
    cache = tmp_path / "cache"
    value = binding(cache, contract_version=2, seed_roots=(empty,))
    result = preparation.prepare_models(value)
    assert result.model_path("detector", "output.bin").is_relative_to(cache)
    seed = tmp_path / "seed"
    seeded = preparation.prepare_models(binding(seed, contract_version=2))
    seeded.model_path("detector", "output.bin").write_bytes(b"corrupt")
    with pytest.raises(ConfigurationError, match="SHA256"):
        preparation.prepare_models(replace(value, policy=replace(value.policy, seed_roots=(seed,))))
    assert seeded.model_path("detector", "output.bin").read_bytes() == b"corrupt"
    assert len(downloads.read_text().splitlines()) == 2


def test_v2_first_existing_seed_corruption_never_skips_to_next(tmp_path, downloads):
    roots = (tmp_path / "first", tmp_path / "second")
    for root in roots:
        preparation.prepare_models(binding(root, contract_version=2))
    manifest = roots[0] / "assets/v2" / SPEC.models[0].asset_id / "manifest.json"
    manifest.write_text("{}")
    with pytest.raises(ConfigurationError, match="manifest identity"):
        preparation.prepare_models(
            binding(tmp_path / "cache", contract_version=2, seed_roots=roots)
        )
    assert not (tmp_path / "cache").exists()


def test_v2_missing_seed_and_invalid_binding_fail_before_fallback(tmp_path, downloads):
    with pytest.raises(ConfigurationError, match="missing-seed"):
        preparation.prepare_models(
            binding(tmp_path / "cache", contract_version=2, seed_roots=(tmp_path / "missing-seed",))
        )
    seed = tmp_path / "seed"
    preparation.prepare_models(binding(seed, contract_version=2))
    with pytest.raises(ConfigurationError, match="read-only binding"):
        preparation.prepare_models(
            binding(
                tmp_path / "cache",
                contract_version=2,
                seed_roots=(seed,),
                bindings=(("toy_model", "detector", tmp_path / "missing"),),
            )
        )
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    "damage", ["bytes", "manifest", "manifest-directory", "file-instead-of-directory"]
)
def test_v2_corrupt_cache_offline_fails_online_repairs(tmp_path, downloads, damage):
    import shutil

    value = binding(tmp_path / "cache", contract_version=2)
    prepared = preparation.prepare_models(value)
    root = prepared.model_path("detector", "output.bin").parent
    if damage == "bytes":
        (root / "output.bin").write_bytes(b"bad")
    elif damage == "manifest":
        (root / "manifest.json").write_text("{")
    elif damage == "manifest-directory":
        (root / "manifest.json").unlink()
        (root / "manifest.json").mkdir()
    else:
        shutil.rmtree(root)
        root.write_bytes(b"bad")
    with pytest.raises(ConfigurationError, match="offline"):
        preparation.prepare_models(replace(value, policy=replace(value.policy, offline=True)))
    repaired = preparation.prepare_models(value)
    assert repaired.model_path("detector", "output.bin").read_bytes() == CONTENT
    assert len(downloads.read_text().splitlines()) == 2


def test_v2_two_processes_different_code_prepare_same_asset_once(tmp_path, downloads):
    context = multiprocessing.get_context("fork")
    value = binding(tmp_path / "cache", contract_version=2)
    changed = replace(value, identity_json='{"implementation_sha256":"changed"}')
    children = [context.Process(target=_prepare_child, args=(item,)) for item in (value, changed)]
    for child in children:
        child.start()
    for child in children:
        child.join(15)
        assert not child.is_alive()
        assert child.exitcode == 0
    assert len(downloads.read_text().splitlines()) == 1


def test_v2_exact_v1_cache_fallback_is_read_only(tmp_path, downloads):
    value = binding(tmp_path / "cache")
    old = preparation.prepare_models(value)
    manifest = old.model_path("detector", "output.bin").parent / "manifest.json"
    before = manifest.read_bytes(), manifest.stat().st_mtime_ns
    upgraded = replace(value, policy=replace(value.policy, contract_version=2, offline=True))
    assert preparation.prepare_models(upgraded).paths == old.paths
    assert before == (manifest.read_bytes(), manifest.stat().st_mtime_ns)
    assert not (tmp_path / "cache/assets").exists()


def test_v2_offline_conversion_from_verified_source_only_seed(tmp_path, downloads):
    seed = tmp_path / "seed"
    inputs_spec = replace(
        SPEC,
        models=(replace(SPEC.models[0], files=SPEC.models[0].files[:1]),),
        prepare=None,
        prepare_version=None,
    )
    preparation.prepare_models(
        replace(binding(seed, contract_version=2), specification=inputs_spec)
    )
    seen = []

    def offline_convert(context):
        seen.append(context.offline)
        convert(context)

    value = binding(tmp_path / "cache", contract_version=2, seed_roots=(seed,), offline=True)
    result = preparation.prepare_models(
        replace(value, specification=replace(SPEC, prepare=offline_convert))
    )
    assert result.model_path("detector", "output.bin").read_bytes() == CONTENT
    assert seen == [True]
    assert len(downloads.read_text().splitlines()) == 1


def test_v2_offline_missing_inputs_does_not_download(tmp_path, downloads):
    with pytest.raises(ConfigurationError, match="offline model input"):
        preparation.prepare_models(binding(tmp_path / "cache", contract_version=2, offline=True))
    assert not downloads.exists()
    assert not list((tmp_path / "cache").rglob("manifest.json"))


def test_v2_corrupt_source_cache_offline_fails_online_repairs(tmp_path, downloads):
    value = binding(tmp_path / "cache", contract_version=2)
    inputs_spec = replace(
        SPEC,
        models=(replace(SPEC.models[0], files=SPEC.models[0].files[:1]),),
        prepare=None,
        prepare_version=None,
    )
    inputs = preparation.prepare_models(replace(value, specification=inputs_spec))
    source = inputs.model_path("detector", "input.bin")
    source.write_bytes(b"corrupt")
    with pytest.raises(ConfigurationError, match="offline model cache corrupt"):
        preparation.prepare_models(replace(value, policy=replace(value.policy, offline=True)))
    assert source.read_bytes() == b"corrupt"
    assert len(downloads.read_text().splitlines()) == 1
    result = preparation.prepare_models(value)
    assert source.read_bytes() == CONTENT
    assert result.model_path("detector", "output.bin").read_bytes() == CONTENT
    assert len(downloads.read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "name,scratch", [(".previous", False), (".previous", True), (".ready", True)]
)
def test_v2_publication_paths_do_not_collide_with_conversion(tmp_path, downloads, name, scratch):
    output = "output.bin" if scratch else name
    asset = replace(SPEC.models[0], files=(SPEC.models[0].files[0], ModelFileSpec(output, DIGEST)))

    def prepare(context):
        (context.directory / output).write_bytes((context.directory / "input.bin").read_bytes())
        if scratch:
            directory = context.directory / name
            directory.mkdir()
            (directory / "metadata").write_text("converter scratch")

    value = replace(
        binding(tmp_path / "cache", contract_version=2),
        specification=replace(SPEC, models=(asset,), prepare=prepare),
    )
    result = preparation.prepare_models(value)
    result.model_path("detector", output).write_bytes(b"corrupt")
    repaired = preparation.prepare_models(value)
    assert repaired.model_path("detector", output).read_bytes() == CONTENT
    assert len(downloads.read_text().splitlines()) == 2


def test_v2_invalid_conversion_never_publishes(tmp_path, downloads):
    def invalid(context):
        (context.directory / "output.bin").write_bytes(b"wrong")

    value = binding(tmp_path / "cache", contract_version=2)
    with pytest.raises(ConfigurationError, match="declared file identities"):
        preparation.prepare_models(replace(value, specification=replace(SPEC, prepare=invalid)))
    assert not list((tmp_path / "cache").rglob("manifest.json"))


@pytest.mark.parametrize("seed", ["cache", "cache/nested", "."])
def test_v2_rejects_overlapping_roots(tmp_path, seed):
    with pytest.raises(ConfigurationError, match="overlap"):
        ModelAssetsPolicy(tmp_path / "cache", contract_version=2, seed_roots=(tmp_path / seed,))


def test_v2_revalidates_worker_symlink_roots(tmp_path):
    seed = tmp_path / "seed"
    cache = tmp_path / "cache"
    value = binding(cache, contract_version=2, seed_roots=(seed,))
    cache.mkdir()
    seed.symlink_to(cache, target_is_directory=True)
    with pytest.raises(ConfigurationError, match="overlap"):
        preparation.prepare_models(value)


@pytest.mark.parametrize("link", ["locks", "lock-file"])
def test_v2_lock_symlink_cannot_write_to_seed(tmp_path, downloads, link):
    seed = tmp_path / "seed"
    cache = tmp_path / "cache"
    seed.mkdir()
    cache.mkdir()
    value = binding(cache, contract_version=2, seed_roots=(seed,))
    if link == "locks":
        (cache / "locks").symlink_to(seed, target_is_directory=True)
    else:
        locks = cache / "locks" / "v2"
        locks.mkdir(parents=True)
        asset_id = SPEC.models[0].asset_id
        (locks / f"{asset_id}.lock").symlink_to(seed / "foreign.lock")
    with pytest.raises(ConfigurationError, match="lock escapes"):
        preparation.prepare_models(value)
    assert list(seed.iterdir()) == []
    assert not (cache / "assets").exists()
    assert not downloads.exists()


def test_v1_config_encoding_unchanged_and_v2_roundtrip(tmp_path):
    original = ModelAssetsPolicy(tmp_path / "cache")
    assert original.to_dict() == {
        "contract_version": 1,
        "cache_root": str(tmp_path / "cache"),
        "offline": False,
        "bindings": [],
    }
    with pytest.raises(ConfigurationError, match="require"):
        ModelAssetsPolicy.from_dict({**original.to_dict(), "seed_roots": []})
    upgraded = replace(original, contract_version=2, seed_roots=(tmp_path / "seed",))
    assert ModelAssetsPolicy.from_dict(upgraded.to_dict()) == upgraded
