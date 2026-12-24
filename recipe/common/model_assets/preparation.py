"""Prepare immutable model files during Worker initialization, never planning."""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import urlopen

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage_runtime import (
    ModelAssetSpec,
    ModelFileSpec,
    ModelPreparationContext,
    PinnedDependency,
    PreparedStageRuntime,
    RuntimeDependency,
    StageRuntimeBinding,
    sha256_file,
)
from recipe.common.utils.filesystem import fsync_directory

_LOGGER = logging.getLogger(__name__)


def check_dependencies(
    requirements: tuple[PinnedDependency, ...], python: str | None = None
) -> None:
    if not requirements:
        return
    groups = tuple(
        (item.cpu, item.gpu) if isinstance(item, RuntimeDependency) else (item,)
        for item in requirements
    )
    packages = tuple(dict.fromkeys(item.split("==")[0] for group in groups for item in group))
    if python is None:
        actual: dict[str, str | None] = {}
        for package in packages:
            try:
                actual[package] = version(package)
            except PackageNotFoundError:
                actual[package] = None
    else:
        script = (
            "import json,sys\n"
            "from importlib.metadata import version,PackageNotFoundError\n"
            "actual={}\n"
            "for package in sys.argv[1:]:\n"
            " try: actual[package]=version(package)\n"
            " except PackageNotFoundError: actual[package]=None\n"
            "print(json.dumps(actual))\n"
        )
        result = subprocess.run(
            [python, "-c", script, *packages],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode:
            raise ConfigurationError(
                f"model conversion environment is unavailable: {result.stderr[-2000:]}"
            )
        actual = json.loads(result.stdout)
    for group in groups:
        if any(
            actual[package] is not None and str(actual[package]).split("+")[0] == expected
            for package, expected in (item.split("==") for item in group)
        ):
            continue
        declaration = " or ".join(group)
        found = {item.split("==")[0]: actual[item.split("==")[0]] for item in group}
        if not any(value is not None for value in found.values()):
            raise ConfigurationError(
                f"missing model dependency {declaration}; "
                "install the declared environment before running"
            )
        raise ConfigurationError(f"model requires {declaration}, found {found}")


@contextmanager
def _asset_lock(path: Path) -> Iterator[None]:
    with path.open("a+b") as lock:
        deadline = time.monotonic() + 1800
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"model cache lock timed out: {path}") from None
                time.sleep(0.1)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _verified(root: Path, asset: ModelAssetSpec) -> bool:
    resolved = root.resolve()
    for file in asset.files:
        path = root / file.name
        if (
            not path.resolve().is_relative_to(resolved)
            or not path.is_file()
            or sha256_file(path) != file.sha256
        ):
            return False
    return True


def prepare_models(binding: StageRuntimeBinding) -> PreparedStageRuntime:
    """Serialize same-key preparation and publish only fully verified directories."""
    spec, policy = binding.specification, binding.policy
    check_dependencies(spec.dependencies)
    if policy.contract_version == 2:
        return _prepare_models_v2(binding)
    paths: list[tuple[str, str, Path]] = []
    for asset in spec.models:
        started = time.monotonic()
        identity = {**binding.identity, "asset": asset.to_dict()}
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(canonical.encode()).hexdigest()
        override = next(
            (
                root
                for stage, model, root in policy.bindings
                if (stage, model) == (binding.component_name, asset.name)
            ),
            None,
        )
        if override is not None:
            if not _verified(override, asset):
                raise ConfigurationError(
                    f"stage={binding.component_name} model={asset.name}: "
                    "read-only binding is missing files or has incorrect SHA256"
                )
            root, cache_hit = override, True
        else:
            namespace = policy.cache_root / "v1"
            namespace.mkdir(parents=True, exist_ok=True)
            root = namespace / key
            with _asset_lock(namespace / f"{key}.lock"):
                if root.is_symlink():
                    raise ConfigurationError("model cache entry cannot be a symlink")
                manifest = root / "manifest.json"
                cache_hit = (
                    manifest.is_file()
                    and manifest.read_text() == canonical
                    and _verified(root, asset)
                )
                if not cache_hit:
                    if policy.offline:
                        raise ConfigurationError(
                            f"stage={binding.component_name} model={asset.name}: "
                            "offline cache missing or corrupt"
                        )
                    with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=namespace) as directory:
                        work = Path(directory)
                        _prepare_files(binding, asset, work)
                        # Copy only declared outputs; converter scratch is not part of the cache.
                        ready = work / ".ready"
                        ready.mkdir()
                        for file in asset.files:
                            target = ready / file.name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(work / file.name, target)
                        (ready / "manifest.json").write_text(canonical)
                        if root.is_symlink():
                            raise ConfigurationError("model cache entry cannot be a symlink")
                        if root.exists():
                            shutil.rmtree(root)
                        ready.replace(root)
        paths.extend((asset.name, file.name, root / file.name) for file in asset.files)
        _LOGGER.info(
            "stage=%s model=%s cache_hit=%s preparation_seconds=%.3f",
            binding.component_name,
            asset.name,
            cache_hit,
            time.monotonic() - started,
        )
    return PreparedStageRuntime(tuple(paths))


def _prepare_files(
    binding: StageRuntimeBinding,
    asset: ModelAssetSpec,
    work: Path,
    *,
    offline: bool = False,
    inputs: Path | None = None,
) -> None:
    spec, policy = binding.specification, binding.policy
    python = policy.prepare_python or sys.executable
    if spec.prepare is not None:
        check_dependencies(spec.prepare_dependencies, python)
    for file in asset.files:
        if file.source is None:
            continue
        destination = work / file.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if inputs is not None:
            shutil.copyfile(inputs / file.name, destination)
        else:
            _download_file(file, destination, policy.cache_root, offline=offline)
        if sha256_file(destination) != file.sha256:
            raise ConfigurationError(f"model source SHA256 mismatch: {file.name}")
    if spec.prepare is not None:
        spec.prepare(ModelPreparationContext(asset, work, python, offline=offline))
    if not _verified(work, asset):
        raise ConfigurationError("model preparation did not produce the declared file identities")


def _download_file(file: ModelFileSpec, destination: Path, cache: Path, *, offline: bool) -> None:
    assert file.source is not None
    if file.source.startswith("hf://"):
        owner, repo, filename = file.source[5:].split("/", 2)
        try:
            hub = importlib.import_module("huggingface_hub")
        except ModuleNotFoundError as error:
            if error.name != "huggingface_hub":
                raise
            raise ConfigurationError(
                "hf:// downloads require huggingface-hub. Install 'huggingface-hub>=0.26,<2' "
                "in the model preparation process or bind verified model files."
            ) from error
        options = {"local_files_only": True} if offline else {}
        downloaded = hub.hf_hub_download(
            repo_id=f"{owner}/{repo}",
            filename=filename,
            revision=file.revision,
            cache_dir=str(cache / "huggingface"),
            **options,
        )
        shutil.copyfile(downloaded, destination)
    else:
        if offline:
            raise ConfigurationError(f"offline model input unavailable: {file.name}")
        with urlopen(file.source, timeout=60) as response, destination.open("wb") as target:
            if not response.url.startswith("https://"):
                raise ConfigurationError("model download redirected away from HTTPS")
            shutil.copyfileobj(response, target, length=1024 * 1024)


def _entry_exists(path: Path) -> bool:
    if path.is_symlink():
        raise ConfigurationError(f"model asset entry cannot be a symlink: {path}")
    try:
        path.stat()
    except FileNotFoundError:
        return False
    return True


def _validate_asset(root: Path, asset: ModelAssetSpec) -> None:
    if root.name != asset.asset_id:
        raise ConfigurationError("model asset directory identity differs")
    try:
        with (root / "manifest.json").open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        json.JSONDecodeError,
        UnicodeDecodeError,
    ) as error:
        raise ConfigurationError(f"model asset manifest missing or invalid: {root}") from error
    identity = asset.content_identity()
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("asset_schema")) is not int
        or manifest.get("asset_schema") != identity["asset_schema"]
        or manifest.get("asset_id") != asset.asset_id
        or manifest.get("files") != identity["files"]
        or not isinstance(manifest.get("preparation"), dict)
    ):
        raise ConfigurationError(f"model asset manifest identity differs: {root}")
    if not _verified(root, asset):
        raise ConfigurationError(f"model asset files missing or SHA256 differs: {root}")


def _seed_asset(binding: StageRuntimeBinding, asset: ModelAssetSpec) -> Path | None:
    for seed in binding.policy.seed_roots:
        # Opening the configured root distinguishes an inaccessible root from a target miss.
        with os.scandir(seed):
            pass
        root = seed / "assets" / "v2" / asset.asset_id
        if not root.resolve().is_relative_to(seed.resolve()):
            raise ConfigurationError(f"model seed asset escapes configured root: {root}")
        if _entry_exists(root):
            _validate_asset(root, asset)
            return root
    return None


def _legacy_asset(binding: StageRuntimeBinding, asset: ModelAssetSpec) -> Path | None:
    canonical = json.dumps(
        {**binding.identity, "asset": asset.to_dict()}, sort_keys=True, separators=(",", ":")
    )
    key = hashlib.sha256(canonical.encode()).hexdigest()
    root = binding.policy.cache_root / "v1" / key
    if not _entry_exists(root):
        return None
    try:
        matches = (root / "manifest.json").read_text() == canonical
    except FileNotFoundError:
        return None
    return root if matches and _verified(root, asset) else None


def _local_inputs(binding: StageRuntimeBinding, asset: ModelAssetSpec) -> Path | None:
    """Resolve an exact source-only asset without scanning or mixing directories."""
    files = tuple(file for file in asset.files if file.source is not None)
    if not files or len(files) == len(asset.files):
        return None
    inputs = ModelAssetSpec(asset.name, files)
    seed = _seed_asset(binding, inputs)
    if seed is not None:
        return seed
    root = binding.policy.cache_root / "assets" / "v2" / inputs.asset_id
    if _entry_exists(root):
        input_binding = replace(
            binding,
            specification=replace(
                binding.specification,
                models=(inputs,),
                prepare=None,
                prepare_version=None,
                prepare_dependencies=(),
            ),
        )
        return _resolve_asset_v2(input_binding, inputs)[0]
    return None


def _publish_asset(
    binding: StageRuntimeBinding,
    asset: ModelAssetSpec,
    work: Path,
    root: Path,
    *,
    inputs: Path | None,
) -> None:
    ready = work.parent / "ready"
    ready.mkdir()
    for file in asset.files:
        target = ready / file.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / file.name, target)
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
    manifest = {
        **asset.content_identity(),
        "asset_id": asset.asset_id,
        "preparation": {
            "stage": binding.component_name,
            "runtime_identity": binding.identity,
            "asset_declaration": asset.to_dict(),
            "offline": binding.policy.offline,
            "input_source": None if inputs is None else str(inputs),
        },
    }
    with (ready / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    for directory in sorted(
        (p for p in ready.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True
    ):
        fsync_directory(directory)
    fsync_directory(ready)
    previous = work.parent / "previous"
    if _entry_exists(root):
        root.replace(previous)
    try:
        ready.replace(root)
    except OSError:
        if previous.exists() and not root.exists():
            previous.replace(root)
        raise
    fsync_directory(root.parent)


def _resolve_asset_v2(binding: StageRuntimeBinding, asset: ModelAssetSpec) -> tuple[Path, str]:
    policy = binding.policy
    override = next(
        (
            root
            for stage, model, root in policy.bindings
            if (stage, model) == (binding.component_name, asset.name)
        ),
        None,
    )
    if override is not None:
        if not _verified(override, asset):
            raise ConfigurationError(
                f"read-only binding missing files or incorrect SHA256: {override}"
            )
        return override, "binding"
    seed = _seed_asset(binding, asset)
    if seed is not None:
        return seed, "seed"
    namespace = policy.cache_root / "assets" / "v2"
    root = namespace / asset.asset_id
    if not namespace.resolve().is_relative_to(policy.cache_root.resolve()):
        raise ConfigurationError(f"model cache namespace escapes configured root: {namespace}")
    # Healthy immutable cache hits do not require write access or conversion dependencies.
    exists = _entry_exists(root)
    if exists:
        try:
            _validate_asset(root, asset)
        except ConfigurationError:
            if policy.offline:
                raise ConfigurationError(f"offline model cache corrupt: {root}") from None
        else:
            return root, "cache"
    legacy = None if exists else _legacy_asset(binding, asset)
    if legacy is not None:
        return legacy, "legacy-v1"
    locks = policy.cache_root / "locks" / "v2"
    lock_path = locks / f"{asset.asset_id}.lock"
    if not locks.resolve().is_relative_to(policy.cache_root.resolve()) or lock_path.is_symlink():
        raise ConfigurationError(f"model cache lock escapes configured root: {lock_path}")
    namespace.mkdir(parents=True, exist_ok=True)
    locks.mkdir(parents=True, exist_ok=True)
    with _asset_lock(lock_path):
        if _entry_exists(root):
            try:
                _validate_asset(root, asset)
            except ConfigurationError:
                if policy.offline:
                    raise ConfigurationError(f"offline model cache corrupt: {root}") from None
                _LOGGER.warning(
                    "stage=%s asset_id=%s repairing model cache %s",
                    binding.component_name,
                    asset.asset_id,
                    root,
                )
            else:
                return root, "cache"
        inputs = _local_inputs(binding, asset)
        with tempfile.TemporaryDirectory(prefix=f".{asset.asset_id}-", dir=namespace) as directory:
            work = Path(directory) / "files"
            work.mkdir()
            _prepare_files(binding, asset, work, offline=policy.offline, inputs=inputs)
            _publish_asset(binding, asset, work, root, inputs=inputs)
    return root, "prepared"


def _prepare_models_v2(binding: StageRuntimeBinding) -> PreparedStageRuntime:
    binding.policy.validate_roots()
    paths: list[tuple[str, str, Path]] = []
    for asset in binding.specification.models:
        started = time.monotonic()
        try:
            root, source = _resolve_asset_v2(binding, asset)
        except Exception as error:
            raise ConfigurationError(
                f"stage={binding.component_name} model={asset.name} asset_id={asset.asset_id}: "
                f"{error}"
            ) from error
        paths.extend((asset.name, file.name, root / file.name) for file in asset.files)
        _LOGGER.info(
            "stage=%s model=%s asset_id=%s source=%s root=%s preparation_seconds=%.3f",
            binding.component_name,
            asset.name,
            asset.asset_id,
            source,
            root,
            time.monotonic() - started,
        )
    return PreparedStageRuntime(tuple(paths))
