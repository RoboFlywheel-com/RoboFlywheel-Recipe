"""Serializable, backend-independent declarations for opt-in Stage runtimes."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from recipe.common.core.contracts import digest as canonical_digest
from recipe.common.core.errors import ConfigurationError
from recipe.common.utils.filesystem import sha256_file as sha256_file


@dataclass(frozen=True, slots=True)
class RuntimeDependency:
    """Mutually exclusive CPU/GPU distributions implementing one runtime dependency."""

    cpu: str
    gpu: str


PinnedDependency = str | RuntimeDependency


def _relative(value: str) -> None:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
        or "\\" in value
        or "\0" in value
    ):
        raise ConfigurationError(f"invalid model relative path: {value!r}")


@dataclass(frozen=True, slots=True)
class ModelFileSpec:
    name: str
    sha256: str
    source: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        _relative(self.name)
        if self.name in {"manifest.json", ".ready"} or self.name.startswith(".ready/"):
            raise ConfigurationError("model file conflicts with reserved cache metadata")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ConfigurationError("model file sha256 must contain 64 lowercase hex characters")
        if self.source is None:
            if self.revision is not None:
                raise ConfigurationError("converted files cannot declare a source revision")
            return
        uri = urlsplit(self.source)
        if uri.username or uri.password or uri.query or uri.fragment:
            raise ConfigurationError(
                "model sources cannot contain credentials, queries or fragments"
            )
        if uri.scheme == "hf":
            parts = (uri.netloc + uri.path).split("/", 2)
            if (
                len(parts) != 3
                or not all(parts)
                or not re.fullmatch(r"[a-f0-9]{40}", self.revision or "")
            ):
                raise ConfigurationError(
                    "HF source requires hf://owner/repo/file and a fixed commit"
                )
            _relative(parts[2])
        elif uri.scheme != "https" or not uri.netloc or self.revision is not None:
            raise ConfigurationError("model sources support fixed HTTPS files or HF commits")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "source": self.source,
            "revision": self.revision,
        }


@dataclass(frozen=True, slots=True)
class ModelAssetSpec:
    name: str
    files: tuple[ModelFileSpec, ...]

    def __post_init__(self) -> None:
        if (
            not self.name.isidentifier()
            or not self.files
            or len({f.name for f in self.files}) != len(self.files)
        ):
            raise ConfigurationError("model assets require a unique name and nonempty unique files")
        names = {f.name for f in self.files}
        if any(str(parent) in names for name in names for parent in PurePosixPath(name).parents):
            raise ConfigurationError("model files cannot overlap parent directories")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "files": [f.to_dict() for f in self.files]}

    def content_identity(self) -> dict[str, Any]:
        """Identify the complete file set independently of code and preparation."""
        return {
            "asset_schema": 2,
            "files": [
                {"name": file.name, "sha256": file.sha256}
                for file in sorted(self.files, key=lambda item: item.name)
            ],
        }

    @property
    def asset_id(self) -> str:
        return canonical_digest(self.content_identity())


@dataclass(frozen=True, slots=True)
class ModelPreparationContext:
    asset: ModelAssetSpec
    directory: Path
    python_executable: str
    offline: bool = False


@dataclass(frozen=True, slots=True)
class StageRuntimeSpec:
    contract_version: int
    models: tuple[ModelAssetSpec, ...]
    dependencies: tuple[PinnedDependency, ...] = ()
    prepare: Callable[[ModelPreparationContext], None] | None = None
    prepare_version: str | None = None
    prepare_dependencies: tuple[PinnedDependency, ...] = ()
    code_dependencies: tuple[Callable[..., Any], ...] = ()

    def __post_init__(self) -> None:
        if type(self.contract_version) is not int or self.contract_version != 1:
            raise ConfigurationError("unsupported Stage runtime contract version")
        if not self.models or len({m.name for m in self.models}) != len(self.models):
            raise ConfigurationError("Stage runtime requires nonempty unique model assets")
        if any(f.source is None for m in self.models for f in m.files) and self.prepare is None:
            raise ConfigurationError("converted model files require a prepare function")
        if self.prepare is not None and (not callable(self.prepare) or not self.prepare_version):
            raise ConfigurationError("model preparation requires a callable and fixed version")
        for requirement in (*self.dependencies, *self.prepare_dependencies):
            options = (
                (requirement.cpu, requirement.gpu)
                if isinstance(requirement, RuntimeDependency)
                else (requirement,)
            )
            if any(
                not isinstance(option, str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", option)
                for option in options
            ):
                raise ConfigurationError("runtime dependencies must pin exact package versions")

    def identity(self, component: type) -> dict[str, Any]:
        path = inspect.getsourcefile(component)
        if path is None:
            raise ConfigurationError("runtime declarations require an inspectable Stage module")
        if self.prepare is not None and self.prepare.__module__ != component.__module__:
            raise ConfigurationError("model prepare must be declared in the Stage module")
        code = {}
        for dependency in self.code_dependencies:
            source = inspect.getsourcefile(dependency)
            if source is None:
                raise ConfigurationError("runtime code dependencies must have inspectable source")
            code[dependency.__module__] = sha256_file(Path(source))
        return {
            "code_dependencies": code,
            "contract_version": self.contract_version,
            "models": [m.to_dict() for m in self.models],
            "dependencies": [
                {"cpu": item.cpu, "gpu": item.gpu} if isinstance(item, RuntimeDependency) else item
                for item in self.dependencies
            ],
            "prepare": None if self.prepare is None else self.prepare.__qualname__,
            "prepare_version": self.prepare_version,
            "prepare_dependencies": [
                {"cpu": item.cpu, "gpu": item.gpu} if isinstance(item, RuntimeDependency) else item
                for item in self.prepare_dependencies
            ],
            "implementation_sha256": sha256_file(Path(path)),
        }


@dataclass(frozen=True, slots=True)
class ModelAssetsPolicy:
    cache_root: Path
    offline: bool = False
    bindings: tuple[tuple[str, str, Path], ...] = ()
    prepare_python: str | None = None
    contract_version: int = 1
    seed_roots: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if type(self.contract_version) is not int or self.contract_version not in (1, 2):
            raise ConfigurationError("model_assets.contract_version must be 1 or 2")
        if self.contract_version == 1 and self.seed_roots:
            raise ConfigurationError("seed_roots require model_assets.contract_version 2")
        if self.contract_version == 2:
            self.validate_roots()

    def validate_roots(self) -> None:
        """Check again on the Worker after resolving its actual mounts/symlinks."""
        cache = self.cache_root.resolve()
        seeds = tuple(root.resolve() for root in self.seed_roots)
        if len(set(seeds)) != len(seeds):
            raise ConfigurationError("model_assets.seed_roots must be unique")
        for seed in seeds:
            if seed.is_relative_to(cache) or cache.is_relative_to(seed):
                raise ConfigurationError("model seed_roots and cache_root must not overlap")

    @classmethod
    def from_dict(
        cls, raw: Mapping[str, Any], *, default_root: Path | None = None
    ) -> ModelAssetsPolicy:
        if set(raw) - {
            "contract_version",
            "cache_root",
            "offline",
            "bindings",
            "prepare_python",
            "seed_roots",
        }:
            raise ConfigurationError("unknown runtime.model_assets field")
        contract = raw.get("contract_version")
        if type(contract) is not int or contract not in (1, 2):
            raise ConfigurationError("model_assets.contract_version must be 1 or 2")
        if contract == 1 and "seed_roots" in raw:
            raise ConfigurationError("seed_roots require model_assets.contract_version 2")
        root = raw.get("cache_root", default_root)
        if not isinstance(root, (str, Path)) or not str(root).strip():
            raise ConfigurationError("model_assets.cache_root must be a local path")
        offline = raw.get("offline", False)
        if type(offline) is not bool:
            raise ConfigurationError("model_assets.offline must be boolean")
        python = raw.get("prepare_python")
        if python is not None and (not isinstance(python, str) or not python.strip()):
            raise ConfigurationError("model_assets.prepare_python must be an executable path")
        bindings = []
        values = raw.get("bindings", [])
        if not isinstance(values, list):
            raise ConfigurationError("model_assets.bindings must be a list")
        for item in values:
            if (
                not isinstance(item, Mapping)
                or set(item) != {"stage", "model", "root"}
                or any(not isinstance(v, str) or not v.strip() for v in item.values())
            ):
                raise ConfigurationError("model binding requires stage, model, root strings")
            bindings.append(
                (item["stage"], item["model"], Path(item["root"]).expanduser().resolve())
            )
        if len({(s, m) for s, m, _ in bindings}) != len(bindings):
            raise ConfigurationError("duplicate model asset binding")
        seeds = raw.get("seed_roots", [])
        if not isinstance(seeds, list) or any(
            not isinstance(seed, str) or not seed.strip() or "://" in seed or "\0" in seed
            for seed in seeds
        ):
            raise ConfigurationError("model_assets.seed_roots must contain local paths")
        return cls(
            Path(root).expanduser().resolve(),
            offline,
            tuple(bindings),
            python,
            contract,
            tuple(Path(seed).expanduser().resolve() for seed in seeds),
        )

    def to_dict(self) -> dict[str, Any]:
        value = {
            "contract_version": self.contract_version,
            "cache_root": str(self.cache_root),
            "offline": self.offline,
            "bindings": [{"stage": s, "model": m, "root": str(p)} for s, m, p in self.bindings],
        }
        if self.prepare_python is not None:
            value["prepare_python"] = self.prepare_python
        if self.contract_version == 2:
            value["seed_roots"] = [str(root) for root in self.seed_roots]
        return value


@dataclass(frozen=True, slots=True)
class StageRuntimeBinding:
    component_name: str
    specification: StageRuntimeSpec
    identity_json: str
    policy: ModelAssetsPolicy

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(self.identity_json)  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class PreparedStageRuntime:
    paths: tuple[tuple[str, str, Path], ...]

    def model_path(self, model: str, filename: str) -> Path:
        for asset, name, path in self.paths:
            if (model, filename) == (asset, name):
                return path
        raise ConfigurationError(f"undeclared model file: {model}/{filename}")
