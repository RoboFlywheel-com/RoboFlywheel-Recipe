"""Strict configuration loading for deterministic Docker contexts."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.deployment.docker.errors import DockerContextError
from recipe.deployment.stage_extensions import StageExtensionsConfig
from recipe.stage_extensions import StageExtensionFile

_SCHEMA_VERSIONS = frozenset({"1", "2"})
_RUNTIME_EXTRAS = frozenset(
    {
        "checkpoint",
        "faiss",
        "fk",
        "gpu",
        "lerobot",
        "media",
        "models",
        "oss",
        "ray",
        "training-samples",
    }
)
_REQUIRED_SYSTEM_PACKAGES = frozenset({"ffmpeg", "tini"})
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+:_-]*$")
_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_IMAGE_REFERENCE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9./:@_-]*$")
_DIGEST_PIN = re.compile(r".+@sha256:[0-9a-fA-F]{64}$")
_IMAGE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9./:_-]*$")
_URL = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_SAFE_URL_PATH = re.compile(r"^(?:|/[A-Za-z0-9._~%+,:@/=-]*)$")
_FORBIDDEN_FILENAME_PARTS = ("credential", "secret", "token")
_DEFAULT_RUNTIME_UID = 10001
_DEFAULT_RUNTIME_GID = 10001
_MAX_RUNTIME_ID = 2**31 - 1


@dataclass(frozen=True, slots=True)
class DependencyInput:
    """One validated dependency file inside the configuration input boundary."""

    kind: str
    source_path: Path
    source_name: str


@dataclass(frozen=True, slots=True)
class DockerBuildPlan:
    """Build instructions from a trusted, explicitly supplied schema-v2 variant.

    Only the registered Python factory can produce Dockerfile instructions.
    YAML supplies validated inputs. A separate builder always marks the
    resulting image as unlocked.
    """

    settings: Mapping[str, Any]
    sources: Mapping[str, Any]
    environment: Mapping[str, str]
    builder_image: str
    builder_setup: str
    install: str
    build_steps: str
    runtime_copies: str
    runtime_env: tuple[str, ...]
    sanity_check: str
    readme: str
    prebuilt_dir: Path | None = None
    gpu_runtime: bool = False


@dataclass(frozen=True, slots=True)
class DockerContextConfig:
    """Normalized configuration consumed by context generation."""

    schema_version: str
    base_image: str
    image_name: str
    runtime_uid: int
    runtime_gid: int
    system_packages: tuple[str, ...]
    python_extras: tuple[str, ...]
    dependencies: tuple[DependencyInput, ...]
    dependencies_locked: bool
    stages: tuple[str, ...] = ()
    variant: str | None = None
    plan: DockerBuildPlan | None = None
    apt_mirror: str | None = None
    pip_index_url: str | None = None
    huggingface_endpoint: str | None = None
    stage_files: tuple[StageExtensionFile, ...] = ()
    prewarm_models: bool = False
    model_assets_version: int = 1

    def normalized_dict(self) -> dict[str, Any]:
        grouped: dict[str, list[str]] = {
            "requirements": [],
            "constraints": [],
            "overrides": [],
        }
        for dependency in self.dependencies:
            grouped[dependency.kind].append(dependency.source_name)
        normalized: dict[str, Any] = {
            "schema_version": self.schema_version,
            "base_image": self.base_image,
            "image_name": self.image_name,
            "runtime": {"uid": self.runtime_uid, "gid": self.runtime_gid},
            "system_packages": list(self.system_packages),
            "python": {
                "extras": list(self.python_extras),
                "requirements": grouped["requirements"],
                "constraints": grouped["constraints"],
                "overrides": grouped["overrides"],
                "dependencies_locked": self.dependencies_locked,
            },
        }
        if self.stages:
            normalized["stages"] = list(self.stages)
        if self.stage_files:
            normalized["stage_extensions"] = {
                "contract_version": 1,
                "files": [
                    {"path": str(item.path), **({"sha256": item.sha256} if item.sha256 else {})}
                    for item in self.stage_files
                ],
            }
        if self.prewarm_models:
            normalized["prewarm_models"] = True
        if self.model_assets_version != 1:
            normalized["model_assets_version"] = self.model_assets_version
        if self.apt_mirror is not None:
            normalized["apt_mirror"] = self.apt_mirror
        if self.pip_index_url is not None:
            normalized["pip_index_url"] = self.pip_index_url
        if self.huggingface_endpoint is not None:
            normalized["huggingface_endpoint"] = self.huggingface_endpoint
        if self.variant is not None:
            normalized["variant"] = self.variant
        if self.plan is not None:
            normalized.update(self.plan.settings)
        return normalized


DockerVariant = Callable[[DockerContextConfig, Mapping[str, Any]], DockerBuildPlan]


def load_docker_context_config(
    path: str | Path, *, variants: Mapping[str, DockerVariant] | None = None
) -> DockerContextConfig:
    """Load and validate one Docker context YAML file."""

    configured_path = Path(path).expanduser()
    try:
        config_path = configured_path.resolve(strict=True)
    except OSError as error:
        raise DockerContextError(f"Docker config does not exist: {configured_path}") from error
    if not config_path.is_file():
        raise DockerContextError(f"Docker config is not a file: {configured_path}")

    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise DockerContextError(f"failed to load Docker config {config_path}: {error}") from error
    root = require_mapping(document, field="root")
    schema_version = required_string(root, "schema_version")
    if schema_version not in _SCHEMA_VERSIONS:
        raise DockerContextError(
            f"unsupported Docker config schema_version {schema_version!r}; expected one of: 1, 2"
        )
    allowed_root_fields = {
        "stages",
        "schema_version",
        "base_image",
        "image_name",
        "runtime",
        "system_packages",
        "python",
        "apt_mirror",
        "pip_index_url",
        "huggingface_endpoint",
        "stage_extensions",
        "prewarm_models",
        "model_assets_version",
    }
    variant: str | None = None
    if schema_version == "2":
        allowed_root_fields.update({"variant", "sources"})
        variant = required_string(root, "variant")
        if variant == "cpu":
            if require_mapping(root.get("sources", {}), field="sources"):
                raise DockerContextError(
                    "sources must be empty for cpu. Remove it or use a variant "
                    "that supports the configured download sources."
                )
        else:
            if not variants or variant not in variants:
                raise DockerContextError(
                    f"unsupported Docker variant {variant!r}. "
                    "Use cpu or a generator that provides this variant."
                )
            allowed_root_fields.add(variant)
    reject_unknown(root, allowed_root_fields, field="root")

    stage_files: tuple[StageExtensionFile, ...] = ()
    if "stage_extensions" in root:
        try:
            submission = StageExtensionsConfig.from_dict(
                require_mapping(root["stage_extensions"], field="stage_extensions")
            )
        except ConfigurationError as error:
            raise DockerContextError(str(error)) from error
        stage_files = tuple(
            StageExtensionFile(
                item.path if item.path.is_absolute() else config_path.parent / item.path,
                item.sha256,
            )
            for item in submission.files
        )
    prewarm_models = root.get("prewarm_models", False)
    if type(prewarm_models) is not bool:
        raise DockerContextError("prewarm_models must be a boolean")
    model_assets_version = root.get("model_assets_version", 1)
    if type(model_assets_version) is not int or model_assets_version not in (1, 2):
        raise DockerContextError("model_assets_version must be 1 or 2")
    if model_assets_version == 2 and not prewarm_models:
        raise DockerContextError("model_assets_version 2 requires prewarm_models")

    stages = root.get("stages", [])
    if (
        not isinstance(stages, list)
        or any(not isinstance(s, str) or not s.strip() for s in stages)
        or len(set(stages)) != len(stages)
    ):
        raise DockerContextError("stages must contain unique registered Stage names")
    base_image = image_reference(root, "base_image")
    image_name = _optional_string(root, "image_name", default="roboflywheel-curator:local")
    if not _IMAGE_NAME.fullmatch(image_name) or "@" in image_name:
        raise DockerContextError("image_name must be a taggable Docker image name without a digest")

    runtime = require_mapping(root.get("runtime", {}), field="runtime")
    reject_unknown(runtime, {"uid", "gid"}, field="runtime")
    runtime_uid = _runtime_id(runtime, "uid", default=_DEFAULT_RUNTIME_UID)
    runtime_gid = _runtime_id(runtime, "gid", default=_DEFAULT_RUNTIME_GID)

    system_packages = _unique_sorted_strings(
        root.get("system_packages", []), field="system_packages"
    )
    invalid_packages = [item for item in system_packages if not _SAFE_TOKEN.fullmatch(item)]
    if invalid_packages:
        raise DockerContextError(
            f"system_packages contains invalid package names: {invalid_packages}"
        )
    missing_packages = sorted(_REQUIRED_SYSTEM_PACKAGES.difference(system_packages))
    if missing_packages:
        raise DockerContextError(
            "system_packages must include the runtime contract packages: "
            + ", ".join(missing_packages)
        )

    apt_mirror = optional_url(root, "apt_mirror", allow_path=False)
    pip_index_url = optional_url(root, "pip_index_url", allow_path=True)
    huggingface_endpoint = optional_url(root, "huggingface_endpoint", allow_path=False)

    python = require_mapping(root.get("python", {}), field="python")
    reject_unknown(
        python,
        {"extras", "requirements", "constraints", "overrides", "dependencies_locked"},
        field="python",
    )
    extras = _unique_sorted_strings(python.get("extras", []), field="python.extras")
    unknown_extras = sorted(set(extras).difference(_RUNTIME_EXTRAS))
    if unknown_extras:
        raise DockerContextError(
            "python.extras contains non-runtime or unknown extras: " + ", ".join(unknown_extras)
        )
    if variant == "cpu" and "gpu" in extras:
        raise DockerContextError("python.extras must not include gpu when variant is 'cpu'")
    dependencies_locked = python.get("dependencies_locked", False)
    if not isinstance(dependencies_locked, bool):
        raise DockerContextError("python.dependencies_locked must be a boolean")

    input_root = config_path.parent
    dependencies = tuple(
        dependency
        for kind in ("requirements", "constraints", "overrides")
        for dependency in _load_dependency_inputs(
            python.get(kind, []),
            kind=kind,
            input_root=input_root,
        )
    )
    if dependencies_locked and not dependencies:
        raise DockerContextError(
            "python.dependencies_locked=true requires at least one dependency input file"
        )

    config = DockerContextConfig(
        schema_version=schema_version,
        base_image=base_image,
        image_name=image_name,
        runtime_uid=runtime_uid,
        runtime_gid=runtime_gid,
        system_packages=system_packages,
        python_extras=extras,
        dependencies=dependencies,
        dependencies_locked=dependencies_locked,
        stages=tuple(stages),
        variant=variant,
        apt_mirror=apt_mirror,
        pip_index_url=pip_index_url,
        huggingface_endpoint=huggingface_endpoint,
        stage_files=stage_files,
        prewarm_models=prewarm_models,
        model_assets_version=model_assets_version,
    )
    if variant is not None and variant != "cpu" and variants:
        plan = variants[variant](config, root)
        if "python" in plan.environment and plan.environment["python"] not in (
            "3.10",
            "3.11",
            "3.12",
            "3.13",
        ):
            raise DockerContextError(
                "DockerBuildPlan.environment['python'] must be a supported Python "
                "major.minor string (3.10, 3.11, 3.12 or 3.13)"
            )
        return replace(config, plan=plan)
    return config


def _load_dependency_inputs(
    raw_paths: object,
    *,
    kind: str,
    input_root: Path,
) -> tuple[DependencyInput, ...]:
    paths = _string_sequence(raw_paths, field=f"python.{kind}")
    dependencies: list[DependencyInput] = []
    seen: set[Path] = set()
    for raw_path in paths:
        configured = Path(raw_path)
        if configured.is_absolute():
            raise DockerContextError(
                f"python.{kind} paths must be relative to the config directory"
            )
        try:
            resolved = (input_root / configured).resolve(strict=True)
        except OSError as error:
            raise DockerContextError(f"dependency input does not exist: {raw_path}") from error
        if not resolved.is_relative_to(input_root):
            raise DockerContextError(f"dependency input escapes the config directory: {raw_path}")
        if not resolved.is_file():
            raise DockerContextError(f"dependency input is not a file: {raw_path}")
        if resolved in seen:
            raise DockerContextError(f"duplicate python.{kind} dependency input: {raw_path}")
        seen.add(resolved)
        _validate_dependency_path(configured)
        _validate_dependency_contents(resolved)
        dependencies.append(
            DependencyInput(
                kind=kind,
                source_path=resolved,
                source_name=configured.as_posix(),
            )
        )
    return tuple(sorted(dependencies, key=lambda item: item.source_name))


def _validate_dependency_path(path: Path) -> None:
    for component in path.parts:
        lowered = component.lower()
        if not _SAFE_FILENAME.fullmatch(component):
            raise DockerContextError(
                f"dependency path contains unsafe characters: {path.as_posix()}"
            )
        if (
            component == ".netrc"
            or component.startswith(".env")
            or any(part in lowered for part in _FORBIDDEN_FILENAME_PARTS)
        ):
            raise DockerContextError(
                f"refusing to copy credential-like dependency path: {path.as_posix()}"
            )


def _validate_dependency_contents(path: Path) -> None:
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise DockerContextError(f"dependency input must be UTF-8 text: {path.name}") from error
    for line_number, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith(("-r", "--requirement", "-c", "--constraint")):
            raise DockerContextError(
                f"{path.name}:{line_number}: nested dependency files are not allowed; "
                "list every input explicitly in the Docker config"
            )
        for raw_url in _URL.findall(stripped):
            parsed = urlsplit(raw_url.rstrip("'\"),]"))
            if parsed.username is not None or parsed.password is not None:
                raise DockerContextError(
                    f"{path.name}:{line_number}: credential-bearing URLs are not allowed"
                )


def require_mapping(value: object, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise DockerContextError(f"{field} must be a mapping with string keys")
    return value


def reject_unknown(value: Mapping[str, Any], allowed: set[str], *, field: str) -> None:
    unknown = sorted(set(value).difference(allowed))
    if unknown:
        raise DockerContextError(f"{field} contains unknown fields: {', '.join(unknown)}")


def required_string(value: Mapping[str, Any], key: str) -> str:
    raw = value.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise DockerContextError(f"{key} must be a non-empty string")
    return raw.strip()


def image_reference(
    value: Mapping[str, Any],
    key: str,
    *,
    field: str | None = None,
) -> str:
    image = required_string(value, key)
    name = field or key
    if (
        not _IMAGE_REFERENCE.fullmatch(image)
        or image.count("@") > 1
        or ("@" in image and _DIGEST_PIN.fullmatch(image) is None)
    ):
        raise DockerContextError(
            f"{name} must be one credential-free Docker image reference; "
            "an @ suffix must be a SHA-256 digest"
        )
    return image


def _optional_string(value: Mapping[str, Any], key: str, *, default: str) -> str:
    raw = value.get(key, default)
    if not isinstance(raw, str) or not raw.strip():
        raise DockerContextError(f"{key} must be a non-empty string")
    return raw.strip()


def _runtime_id(value: Mapping[str, Any], key: str, *, default: int) -> int:
    raw = value.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise DockerContextError(f"runtime.{key} must be an integer")
    if not 1 <= raw <= _MAX_RUNTIME_ID:
        raise DockerContextError(
            f"runtime.{key} must be between 1 and {_MAX_RUNTIME_ID} for a non-root container"
        )
    return cast(int, raw)


def optional_url(
    value: Mapping[str, Any],
    key: str,
    *,
    allow_path: bool,
) -> str | None:
    raw = value.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise DockerContextError(f"{key} must be a non-empty http(s) URL")
    url = raw.strip()
    if any(character.isspace() for character in url):
        raise DockerContextError(f"{key} must not contain whitespace")
    try:
        parsed = urlsplit(url)
    except ValueError as error:
        raise DockerContextError(f"{key} is not a valid URL") from error
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise DockerContextError(f"{key} must be an absolute http(s) URL with a host")
    if parsed.username is not None or parsed.password is not None:
        raise DockerContextError(f"{key} must not contain credentials")
    netloc_match = re.fullmatch(r"[A-Za-z0-9.\-]+(?::(\d+))?", parsed.netloc)
    if netloc_match is None:
        raise DockerContextError(f"{key} must contain a plain host with an optional numeric port")
    port = netloc_match.group(1)
    if port is not None and not 1 <= int(port) <= 65535:
        raise DockerContextError(f"{key} contains an invalid port")
    if not allow_path and parsed.path not in {"", "/"}:
        raise DockerContextError(f"{key} must identify a mirror host without a path")
    if parsed.query or parsed.fragment:
        raise DockerContextError(f"{key} must not contain a query or fragment")
    if not _SAFE_URL_PATH.fullmatch(parsed.path) or re.search(r"%(?![0-9A-Fa-f]{2})", parsed.path):
        raise DockerContextError(f"{key} path contains characters that must be percent-encoded")
    return url


def _string_sequence(value: object, *, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise DockerContextError(f"{field} must be a list of non-empty strings")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise DockerContextError(f"{field} must contain only non-empty strings")
        result.append(item.strip())
    return tuple(result)


def _unique_sorted_strings(value: object, *, field: str) -> tuple[str, ...]:
    items = _string_sequence(value, field=field)
    if len(set(items)) != len(items):
        raise DockerContextError(f"{field} must not contain duplicate values")
    return tuple(sorted(items))
