"""Explicit trusted single-file Stage snapshots and their versioned identity.

This loader executes trusted Python, not sandboxed Python. Only immutable module
definitions are shared between runs; dependency bindings belong to each Registry.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import FunctionType, MethodType, ModuleType
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version

from recipe import __version__
from recipe.common.core.dataset_outputs import canonical_dataset_output_descriptors
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.operator import Operator
from recipe.common.core.registry import ComponentDeclaration, ComponentKind, discover_components

_MODULE_LOCK = threading.RLock()
_SHA = re.compile(r"[a-f0-9]{64}")
_SCHEMA = "StageExtensionBundle/v1"
_LOGGER = logging.getLogger(__name__)
_DEFAULT_GETSTATE = getattr(object, "__getstate__", None)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _write_durable(path: Path, payload: bytes) -> None:
    with path.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _metadata(source: bytes, origin: str) -> tuple[int, str]:
    try:
        tree = ast.parse(source, filename=origin)
        declarations = []
        for statement in tree.body:
            if (
                isinstance(statement, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "STAGE_EXTENSION"
                    for target in statement.targets
                )
                or (
                    isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                    and statement.target.id == "STAGE_EXTENSION"
                )
            ):
                declarations.append(statement.value)
        if len(declarations) != 1 or declarations[0] is None:
            raise ValueError("exactly one literal STAGE_EXTENSION declaration is required")
        metadata = ast.literal_eval(declarations[0])
        if not isinstance(metadata, dict) or set(metadata) != {"api_version", "requires_recipe"}:
            raise ValueError("STAGE_EXTENSION requires api_version and requires_recipe")
        api = metadata["api_version"]
        if type(api) is not int or api not in (1, 2):
            raise ValueError("unsupported Stage extension api_version")
        requirement = metadata["requires_recipe"]
        if not isinstance(requirement, str) or not requirement.strip():
            raise ValueError("requires_recipe must be a nonempty PEP 440 version range")
        specifier = SpecifierSet(requirement)
        if not specifier.contains(Version(__version__), prereleases=True):
            raise ValueError(f"requires_recipe {requirement!r} excludes framework {__version__}")
        return api, requirement
    except (SyntaxError, ValueError, TypeError, InvalidSpecifier) as error:
        raise ConfigurationError(f"invalid Stage extension {origin}: {error}") from error


def _callable_identity(value: object) -> str | None:
    if value is None:
        return None
    return f"{getattr(value, '__module__', '')}:{getattr(value, '__qualname__', '')}"


def _declaration(factory: type[Any]) -> dict[str, Any]:
    declaration = vars(factory)["__component_declaration__"]
    assert isinstance(declaration, ComponentDeclaration)
    return {
        "name": declaration.name,
        "kind": declaration.kind.value,
        "class": factory.__qualname__,
        "inject": list(declaration.inject),
        "dataset_outputs": [
            item.to_dict()
            for item in canonical_dataset_output_descriptors(
                getattr(factory, "DATASET_OUTPUTS", ())
            )
        ],
        "dataset_output_resolver": _callable_identity(declaration.dataset_output_resolver),
        "stage_description": _callable_identity(declaration.stage_description),
        "configuration_validator": _callable_identity(declaration.configuration_validator),
        "runtime": None if declaration.runtime is None else declaration.runtime.identity(factory),
    }


def _factory(module: ModuleType, api_version: int) -> type[Any]:
    factories = discover_components((module,))
    factory = factories[0] if len(factories) == 1 else None
    expected = "Operator" if api_version == 1 else "Driver Converge operation"
    if not isinstance(factory, type) or inspect.isabstract(factory):
        raise ConfigurationError(
            f"an extension must directly declare exactly one concrete {expected}"
        )
    declaration = vars(factory)["__component_declaration__"]
    if api_version == 1:
        if declaration.kind is ComponentKind.OPERATOR and issubclass(factory, Operator):
            return factory
    elif declaration.kind is ComponentKind.CONVERGE_OP:
        from recipe.govern.pipeline.multipass.converge import ConvergeContract
        from recipe.govern.pipeline.multipass.converge_execution import (
            ConvergeExecutionMode,
            converge_execution_mode,
        )

        if (
            isinstance(getattr(factory, "contract", None), ConvergeContract)
            and callable(getattr(factory, "converge", None))
            and converge_execution_mode(factory) is ConvergeExecutionMode.DRIVER
        ):
            return factory
    raise ConfigurationError(f"an extension must directly declare exactly one concrete {expected}")


def _import_source(source: bytes, sha256: str, origin: str, *, api_version: int) -> ModuleType:
    package_name = f"recipe_ext_{sha256}"
    name = f"{package_name}.stage"
    with _MODULE_LOCK:
        existing = sys.modules.get(name)
        package = sys.modules.get(package_name)
        if existing is not None or package is not None:
            if (
                existing is None
                or package is None
                or vars(existing).get("__stage_extension_source__") != source
                or vars(package).get("__stage_extension_source_sha__") != sha256
            ):
                raise ConfigurationError(
                    f"reserved Stage extension module namespace conflict: {name}"
                )
            return existing
        directory = Path(tempfile.mkdtemp(prefix=f"recipe-extension-{sha256[:12]}-"))
        path = directory / "stage.py"
        path.write_bytes(source)
        package = ModuleType(package_name)
        package.__path__ = [str(directory)]
        vars(package)["__stage_extension_source_sha__"] = sha256
        module = ModuleType(name)
        module.__file__ = str(path)
        module.__package__ = package_name
        vars(module)["__stage_extension_source__"] = source
        sys.modules[package_name] = package
        sys.modules[name] = module
        vars(package)["stage"] = module
        started = time.monotonic()
        try:
            exec(compile(source, str(path), "exec"), vars(module))
            factory = _factory(module, api_version)
        except Exception as error:
            sys.modules.pop(name, None)
            sys.modules.pop(package_name, None)
            shutil.rmtree(directory)
            raise ConfigurationError(
                f"failed to import Stage extension {origin} sha256={sha256}: {error}"
            ) from error
        _LOGGER.info(
            "Stage extension imported stage=%s sha256=%s bytes=%s import_seconds=%.6f module=%s",
            vars(factory)["__component_declaration__"].name,
            sha256,
            len(source),
            time.monotonic() - started,
            name,
        )
        return module


@dataclass(frozen=True, slots=True)
class StageExtensionFile:
    path: Path
    sha256: str | None = None

    def __post_init__(self) -> None:
        if self.sha256 is not None and not _SHA.fullmatch(self.sha256):
            raise ConfigurationError("Stage extension sha256 must be 64 lowercase hex characters")


@dataclass(frozen=True, slots=True)
class StageExtensionBundle:
    """Framework-only transport value; no user Python object is captured."""

    source: bytes
    sha256: str
    api_version: int
    requires_recipe: str
    module_name: str
    declaration_json: str
    bundle_digest: str

    @property
    def name(self) -> str:
        return str(json.loads(self.declaration_json)["name"])

    @property
    def kind(self) -> ComponentKind:
        return ComponentKind(json.loads(self.declaration_json)["kind"])

    def reference(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA,
            "sha256": self.sha256,
            "api_version": self.api_version,
            "requires_recipe": self.requires_recipe,
            "module_name": self.module_name,
            "declaration": json.loads(self.declaration_json),
            "bundle_digest": self.bundle_digest,
        }

    def validate(self) -> None:
        if (
            not isinstance(self.source, bytes)
            or not isinstance(self.sha256, str)
            or not _SHA.fullmatch(self.sha256)
            or _hash(self.source) != self.sha256
            or self.module_name != f"recipe_ext_{self.sha256}.stage"
            or type(self.api_version) is not int
        ):
            raise ConfigurationError(f"corrupt Stage extension bundle sha256={self.sha256}")
        api, requirement = _metadata(self.source, f"bundle sha256={self.sha256}")
        if api != self.api_version or requirement != self.requires_recipe:
            raise ConfigurationError("Stage extension metadata differs from frozen bundle")
        try:
            reference = self.reference()
            declaration = reference["declaration"]
            if not isinstance(declaration, dict) or not isinstance(declaration.get("name"), str):
                raise ValueError("invalid declaration")
            if self.declaration_json != _json(declaration):
                raise ValueError("noncanonical declaration")
            reference.pop("bundle_digest")
            if _hash(_json(reference).encode() + b"\0" + self.source) != self.bundle_digest:
                raise ValueError("bundle digest mismatch")
        except (ValueError, TypeError, KeyError) as error:
            raise ConfigurationError(f"corrupt Stage extension bundle: {error}") from error

    @classmethod
    def from_source(
        cls, source: bytes, *, origin: str, expected_sha256: str | None = None
    ) -> StageExtensionBundle:
        sha256 = _hash(source)
        if expected_sha256 is not None and expected_sha256 != sha256:
            raise ConfigurationError(
                f"Stage extension {origin} sha256 mismatch: "
                f"expected {expected_sha256}, actual {sha256}"
            )
        api, requirement = _metadata(source, f"{origin} sha256={sha256}")
        module = _import_source(source, sha256, origin, api_version=api)
        try:
            declaration = _json(_declaration(_factory(module, api)))
        except (ConfigurationError, ValueError, TypeError) as error:
            raise ConfigurationError(
                f"invalid Stage extension declaration {origin} sha256={sha256}: {error}"
            ) from error
        provisional = cls(source, sha256, api, requirement, module.__name__, declaration, "")
        reference = provisional.reference()
        reference.pop("bundle_digest")
        digest = _hash(_json(reference).encode() + b"\0" + source)
        bundle = cls(source, sha256, api, requirement, module.__name__, declaration, digest)
        vars(module)["__stage_extension_bundle__"] = bundle
        return bundle


def load_bundles(bundles: Sequence[StageExtensionBundle]) -> tuple[type[Any], ...]:
    """Validate every bundle before executing any user module."""
    for bundle in bundles:
        if not isinstance(bundle, StageExtensionBundle):
            raise ConfigurationError("unsupported Stage extension bundle transport")
        bundle.validate()
    factories = []
    for bundle in bundles:
        module = _import_source(
            bundle.source,
            bundle.sha256,
            f"bundle {bundle.bundle_digest}",
            api_version=bundle.api_version,
        )
        factory = _factory(module, bundle.api_version)
        if _json(_declaration(factory)) != bundle.declaration_json:
            raise ConfigurationError(
                f"Stage extension declaration changed: {bundle.name} sha256={bundle.sha256}"
            )
        vars(module)["__stage_extension_bundle__"] = bundle
        factories.append(factory)
    return tuple(factories)


@dataclass(frozen=True, slots=True)
class ExtensionSet:
    bundles: tuple[StageExtensionBundle, ...] = ()
    sources: tuple[StageExtensionFile, ...] = ()

    def __post_init__(self) -> None:
        for bundle in self.bundles:
            bundle.validate()
        names = [bundle.name for bundle in self.bundles]
        if len(set(names)) != len(names):
            raise ConfigurationError(f"duplicate external Stage registration names: {names}")

    @classmethod
    def from_files(cls, files: Sequence[str | Path | StageExtensionFile]) -> ExtensionSet:
        bundles: dict[str, StageExtensionBundle] = {}
        sources: dict[Path, bytes] = {}
        submissions: dict[Path, StageExtensionFile] = {}
        for item in files:
            entry = item if isinstance(item, StageExtensionFile) else StageExtensionFile(Path(item))
            path = Path(entry.path)
            if path.suffix != ".py" or not path.is_file():
                raise ConfigurationError(f"Stage extension requires a regular .py file: {path}")
            try:
                absolute = path.resolve()
                if absolute not in sources:
                    sources[absolute] = path.read_bytes()
                source = sources[absolute]
            except OSError as error:
                raise ConfigurationError(f"cannot read Stage extension {path}: {error}") from error
            bundle = StageExtensionBundle.from_source(
                source, origin=str(path), expected_sha256=entry.sha256
            )
            bundles[bundle.bundle_digest] = bundle
            submissions[absolute] = StageExtensionFile(absolute, bundle.sha256)
        return cls(
            tuple(bundles[key] for key in sorted(bundles)),
            tuple(submissions[key] for key in sorted(submissions)),
        )

    def load_modules(self) -> tuple[type[Any], ...]:
        return load_bundles(self.bundles)

    def references_for(self, names: Iterable[str]) -> list[dict[str, Any]]:
        selected = frozenset(names)
        return [bundle.reference() for bundle in self.bundles if bundle.name in selected]

    def persist(self, root: Path) -> None:
        for bundle in self.bundles:
            bundle.validate()
            parent = root / "extensions" / "v1"
            target = parent / bundle.bundle_digest
            parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                ExtensionSet.load(root, [bundle.reference()])
                continue
            temporary = Path(tempfile.mkdtemp(prefix=".bundle-", dir=parent))
            try:
                _write_durable(temporary / "stage.py", bundle.source)
                _write_durable(
                    temporary / "manifest.json", (_json(bundle.reference()) + "\n").encode()
                )
                _sync_directory(temporary)
                try:
                    os.rename(temporary, target)
                except OSError:
                    if not target.exists():
                        raise
                    ExtensionSet.load(root, [bundle.reference()])
                _sync_directory(parent)
                _sync_directory(parent.parent)
                _sync_directory(root)
                _sync_directory(root.parent)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    @classmethod
    def load(cls, root: Path, references: Sequence[Mapping[str, Any]]) -> ExtensionSet:
        bundles = []
        for reference in references:
            digest = reference.get("bundle_digest")
            if not isinstance(digest, str) or not _SHA.fullmatch(digest):
                raise ConfigurationError("invalid Stage extension bundle reference")
            directory = root / "extensions" / "v1" / digest
            try:
                manifest = json.loads((directory / "manifest.json").read_text())
                if manifest != dict(reference) or manifest.get("schema_version") != _SCHEMA:
                    raise ValueError("manifest differs from frozen reference")
                bundle = StageExtensionBundle(
                    (directory / "stage.py").read_bytes(),
                    manifest["sha256"],
                    manifest["api_version"],
                    manifest["requires_recipe"],
                    manifest["module_name"],
                    _json(manifest["declaration"]),
                    digest,
                )
                bundle.validate()
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ConfigurationError(
                    f"cannot restore Stage extension bundle {directory}: {error}"
                ) from error
            bundles.append(bundle)
        result = cls(tuple(sorted(bundles, key=lambda bundle: bundle.bundle_digest)))
        result.load_modules()
        return result


def bundles_for_objects(*objects: object) -> tuple[StageExtensionBundle, ...]:
    """Find code needed by Stage groups, adapters and same-module callbacks."""
    found: dict[str, StageExtensionBundle] = {}
    visited: dict[int, object] = {}

    def visit(value: object) -> None:
        if (
            id(value) in visited
            or value is None
            or isinstance(value, (str, bytes, int, float, bool, Path))
        ):
            return
        visited[id(value)] = value
        module_name = getattr(value, "__module__", type(value).__module__)
        module = sys.modules.get(module_name)
        bundle = None if module is None else vars(module).get("__stage_extension_bundle__")
        if isinstance(bundle, StageExtensionBundle):
            found[bundle.bundle_digest] = bundle
        if isinstance(value, Mapping):
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for child in value:
                visit(child)
        elif isinstance(value, FunctionType):
            for cell in value.__closure__ or ():
                try:
                    visit(cell.cell_contents)
                except ValueError:
                    continue
            visit(value.__defaults__)
            visit(value.__kwdefaults__)
            for key in value.__code__.co_names:
                candidate = value.__globals__.get(key)
                visit(candidate)
        elif isinstance(value, MethodType):
            visit(value.__self__)
            visit(value.__func__)
        elif isinstance(value, partial):
            visit(value.func)
            visit(value.args)
            visit(value.keywords)
        elif isinstance(value, (ModuleType, type, logging.Logger)):
            # Loggers are serialized by name; their Driver handlers are not Worker state.
            return
        else:
            getstate = getattr(type(value), "__getstate__", None)
            if getstate is not None and getstate is not _DEFAULT_GETSTATE:
                # Driver-only resources omitted by serialization never reach the Worker.
                visit(getstate(value))
                return
            visit(getattr(value, "__dict__", None))
            for base in type(value).__mro__:
                slots = vars(base).get("__slots__", ())
                for key in (slots,) if isinstance(slots, str) else slots:
                    if key not in {"__dict__", "__weakref__"}:
                        visit(getattr(value, key, None))

    for value in objects:
        visit(value)
    return tuple(found[key] for key in sorted(found))
