"""Frozen module definitions and exact bindings within an existing Execution."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from recipe.common.core.errors import ConfigurationError
from recipe.execution_identity import private_run_id, validate_execution_name
from recipe.schema import Recipe


def module_configs(recipe: Recipe) -> dict[str, Any]:
    document = recipe.to_dict()
    return {
        f"{kind}.{name}": config
        for section, kind in (("govern", "govern"), ("mixes", "mix"), ("training", "training"))
        for name, config in document.get(section, {}).items()
    }


def _recipe_from_configs(name: str, configs: Mapping[str, Any]) -> Recipe:
    document: dict[str, Any] = {
        "recipe": {"name": name, "schema_version": "1.0"},
        "govern": {},
        "mixes": {},
        "training": {},
    }
    for address, config in configs.items():
        kind, separator, module_name = address.partition(".")
        if not separator or kind not in {"govern", "mix", "training"}:
            raise ConfigurationError(f"invalid registered module address: {address!r}")
        validate_execution_name(module_name, field="registered module name")
        section = "mixes" if kind == "mix" else kind
        document[section][module_name] = config
    return Recipe.from_dict(document)


def load_execution_context(root: Path) -> Recipe | None:
    """Read only the explicitly selected Execution; never discover a latest result."""
    recipe_path = root / "recipe.yaml"
    plan_path = root / "execution-plan.json"
    if not recipe_path.is_file():
        if plan_path.exists():
            raise ConfigurationError(f"Execution has no original Recipe snapshot: {recipe_path}")
        return None
    try:
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigurationError(f"invalid Execution Recipe snapshot: {recipe_path}") from error
    original = Recipe.from_dict(raw)
    if not plan_path.exists():
        return original
    plan = read_json(plan_path)
    if (
        plan.get("schema_version") != "recipe-execution-plan/v1"
        or plan.get("execution_id") != root.name
        or plan.get("recipe_digest") != original.digest
    ):
        raise ConfigurationError(
            f"Execution plan identity differs from its original snapshot: {root}"
        )
    configs = plan.get("module_configs", module_configs(original))
    if (
        not isinstance(configs, dict)
        or not isinstance(plan.get("modules"), list)
        or any(not isinstance(address, str) for address in plan["modules"])
        or set(plan["modules"]) != set(configs)
        or len(plan["modules"]) != len(configs)
    ):
        raise ConfigurationError(f"Execution plan has inconsistent module definitions: {plan_path}")
    if any(configs.get(key) != value for key, value in module_configs(original).items()):
        raise ConfigurationError(f"Execution plan changed an original module: {plan_path}")
    context = _recipe_from_configs(original.name, configs)
    expected_ids = {f"govern.{name}": private_run_id(root.name, name) for name, _ in context.govern}
    if plan.get("private_run_ids") != expected_ids:
        raise ConfigurationError(f"Execution plan has inconsistent Govern run IDs: {plan_path}")
    return context


def changed_paths(existing: object, requested: object, path: str = "") -> list[str]:
    if isinstance(existing, Mapping) and isinstance(requested, Mapping):
        changes = []
        for key in sorted(set(existing) | set(requested)):
            child = f"{path}.{key}" if path else str(key)
            if key not in existing or key not in requested:
                changes.append(child)
            else:
                changes.extend(changed_paths(existing[key], requested[key], child))
        return changes
    if isinstance(existing, list) and isinstance(requested, list):
        changes = []
        for index in range(max(len(existing), len(requested))):
            child = f"{path}[{index}]"
            if index >= min(len(existing), len(requested)):
                changes.append(child)
            else:
                changes.extend(changed_paths(existing[index], requested[index], child))
        return changes
    return [] if existing == requested else [path]


def module_conflict(
    address: str, changes: list[str], *, binding: bool = False
) -> ConfigurationError:
    kind, name = address.split(".", 1)
    reason = "upstream binding" if binding else "configuration"
    if kind == "govern":
        action = "choose a new execution_id to change Govern inputs or logic"
    else:
        section = "mixes" if kind == "mix" else "training"
        action = f"rename {section}.{name} to a new {kind.title()} name"
        if kind == "mix":
            action += "; update downstream training.use and give changed Trainings new names too"
    return ConfigurationError(
        f"Module {address} {reason} changed at {', '.join(changes[:12])}; "
        f"keep the frozen values to resume, or {action}. Existing results are preserved."
    )


def validate_registered_modules(context: Recipe, recipe: Recipe) -> None:
    """Diagnose frozen definitions before constructing deployment resources."""
    if context.name != recipe.name:
        raise ConfigurationError(
            f"recipe.name changed; keep {context.name!r}, or choose a new execution_id"
        )
    registered = module_configs(context)
    conflicts = []
    for address, config in module_configs(recipe).items():
        if address in registered and registered[address] != config:
            conflicts.append(
                str(module_conflict(address, changed_paths(registered[address], config)))
            )
    if conflicts:
        raise ConfigurationError("\n".join(conflicts))


def register_execution(
    root: Path,
    recipe: Recipe,
    execution_id: str,
    *,
    stage_extensions: Mapping[str, object] | None = None,
    stage_extension_sources: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Append definitions atomically under the coordinator's existing Execution lock."""
    context = load_execution_context(root)
    from recipe.execution_extensions import frozen_extension_references, validate_module_extensions

    if stage_extensions is None:
        stage_extensions = frozen_extension_references(root)
    if stage_extension_sources is None:
        path = root / "execution-plan.json"
        stage_extension_sources = (
            read_json(path).get("stage_extension_sources", {}) if path.is_file() else {}
        )
    validate_module_extensions(root, stage_extensions)
    incoming = module_configs(recipe)
    if context is not None:
        validate_registered_modules(context, recipe)
        configs = {**module_configs(context), **incoming}
    else:
        configs = incoming
    # One plan commit owns registration. A crash before status.json is written is
    # recovered by treating only the newly registered addresses as planned.
    original_path = root / "recipe.yaml"
    if not original_path.exists():
        write_bytes(original_path, yaml.safe_dump(recipe.to_dict(), sort_keys=True).encode())
    original = Recipe.from_dict(yaml.safe_load(original_path.read_text()))
    plan = {
        **(
            {"stage_extension_sources": dict(stage_extension_sources)}
            if stage_extension_sources
            else {}
        ),
        **({"stage_extensions": dict(stage_extensions)} if stage_extensions else {}),
        "schema_version": "recipe-execution-plan/v1",
        "recipe_digest": original.digest,
        "execution_id": execution_id,
        "modules": list(configs),
        "private_run_ids": {
            address: private_run_id(execution_id, address.removeprefix("govern."))
            for address in configs
            if address.startswith("govern.")
        },
        "module_configs": configs,
    }
    path = root / "execution-plan.json"
    if not path.exists() or read_json(path) != plan:
        write_json(path, plan)
    return configs


def bind_module_inputs(root: Path, address: str, dependencies: Mapping[str, object]) -> None:
    """Freeze exact upstream results before executing or resuming a consumer."""
    kind, name = address.split(".", 1)
    path = root / "modules" / kind / name / "bindings.json"
    if path.exists():
        existing = read_json(path)
        if existing != dependencies:
            raise module_conflict(address, changed_paths(existing, dependencies), binding=True)
    else:
        write_json(path, dependencies)


def read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"invalid Execution JSON at {path}") from error
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Execution JSON must be a mapping: {path}")
    return raw


def write_json(path: Path, value: Mapping[str, object]) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    write_bytes(path, f"{payload}\n".encode())


def write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
