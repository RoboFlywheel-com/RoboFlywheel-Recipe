"""Explicit component registry used by Recipe binding."""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeVar, cast

from recipe.common.core.dataset_outputs import (
    DatasetOutputDescriptor,
    canonical_dataset_output_descriptors,
)
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.stage_runtime import (
    ModelAssetsPolicy,
    StageRuntimeBinding,
    StageRuntimeSpec,
)

ComponentFactory = Callable[..., object]
DatasetOutputResolver = Callable[[Mapping[str, Any]], tuple[DatasetOutputDescriptor, ...]]
ConfigurationValidator = Callable[..., object]
if TYPE_CHECKING:
    from recipe.common.core.stage import StageDescription

StageDescriptionResolver = Callable[..., tuple["StageDescription", ...]]
_DECLARATION_ATTRIBUTE = "__component_declaration__"
T = TypeVar("T")


class ComponentKind(str, Enum):
    """Stable component categories sharing one global name namespace."""

    READER = "reader"
    OPERATOR = "operator"
    WRITER = "writer"
    VALIDATOR = "validator"
    STAGE = "stage"
    AGGREGATE = "aggregate"
    CONVERGE_OP = "converge_op"


@dataclass(frozen=True, slots=True)
class ComponentDeclaration:
    name: str
    kind: ComponentKind
    inject: tuple[str, ...] = ()
    dataset_output_resolver: DatasetOutputResolver | None = None
    stage_description: StageDescriptionResolver | None = None
    configuration_validator: ConfigurationValidator | None = None
    runtime: StageRuntimeSpec | None = None


def component(
    *,
    name: str,
    kind: ComponentKind,
    inject: tuple[str, ...] = (),
    dataset_output_resolver: DatasetOutputResolver | None = None,
    stage_description: StageDescriptionResolver | None = None,
    configuration_validator: ConfigurationValidator | None = None,
    runtime: StageRuntimeSpec | None = None,
) -> Callable[[T], T]:
    """Declare a component without registering, wrapping or constructing it."""
    declaration = ComponentDeclaration(
        _validate_name(name),
        kind,
        tuple(inject),
        dataset_output_resolver,
        stage_description,
        configuration_validator,
        runtime,
    )
    if not isinstance(kind, ComponentKind):
        raise TypeError("kind must be a ComponentKind")
    if len(set(inject)) != len(inject) or any(not key.isidentifier() for key in inject):
        raise ConfigurationError("inject must contain unique constructor parameter names")

    def declare(factory: T) -> T:
        if runtime is not None:
            from recipe.common.core.stage import CompositeStage, Stage

            if (
                not isinstance(runtime, StageRuntimeSpec)
                or not isinstance(factory, type)
                or not issubclass(factory, Stage)
                or issubclass(factory, CompositeStage)
                or kind is not ComponentKind.OPERATOR
            ):
                raise ConfigurationError("v1 model runtime supports concrete Operator classes only")
        if not callable(factory):
            raise TypeError("component must be callable")
        signature = inspect.signature(factory)
        for key in inject:
            parameter = signature.parameters.get(key)
            if parameter is None or parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                raise ConfigurationError(f"component {name!r} has no injectable parameter {key!r}")
        setattr(factory, _DECLARATION_ATTRIBUTE, declaration)
        return factory

    return declare


def discover_components(packages: tuple[str | ModuleType, ...]) -> tuple[ComponentFactory, ...]:
    """Collect direct declarations from explicitly trusted modules/packages."""
    modules: dict[str, ModuleType] = {}
    for package in packages:
        module = _import_component_module(package) if isinstance(package, str) else package
        modules[module.__name__] = module
    pending = sorted(modules)
    visited: set[str] = set()
    while pending:
        name = pending.pop(0)
        if name in visited:
            continue
        visited.add(name)
        if name not in modules:
            module = _import_component_module(name)
            modules[name] = module
        else:
            module = modules[name]
        paths = getattr(module, "__path__", None)
        if paths is not None:
            # Private helpers and worker scripts are not discovery entry points.
            for item in pkgutil.iter_modules(paths, module.__name__ + "."):
                short = item.name.rsplit(".", 1)[-1]
                if short.startswith("_") or short.endswith("_worker"):
                    continue
                pending.append(item.name)
            pending.sort()
    found: list[ComponentFactory] = []
    seen: set[int] = set()
    for name in sorted(modules):
        for value in vars(modules[name]).values():
            if not callable(value) or getattr(value, "__module__", None) != name:
                continue
            declaration = getattr(value, "__dict__", {}).get(_DECLARATION_ATTRIBUTE)
            if isinstance(declaration, ComponentDeclaration) and id(value) not in seen:
                found.append(value)
                seen.add(id(value))
    return tuple(found)


def _import_component_module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except Exception as error:
        raise ConfigurationError(f"failed to import component module {name!r}: {error}") from error


def _unwrap_partial(
    factory: ComponentFactory,
) -> tuple[ComponentFactory, tuple[Any, ...], dict[str, Any]]:
    args: tuple[Any, ...] = ()
    keywords: dict[str, Any] = {}
    while isinstance(factory, partial):
        args = factory.args + args
        keywords = {**factory.keywords, **keywords}
        factory = factory.func
    return factory, args, keywords


@dataclass(frozen=True, slots=True)
class ComponentRegistration:
    """One immutable registry entry."""

    name: str
    kind: ComponentKind
    factory: ComponentFactory
    dataset_outputs: tuple[DatasetOutputDescriptor, ...] = ()
    dataset_output_resolver: DatasetOutputResolver | None = None
    component: ComponentFactory | None = None
    injected_parameters: frozenset[str] = frozenset()
    stage_description: StageDescriptionResolver | None = None
    configuration_validator: ConfigurationValidator | None = None
    runtime: StageRuntimeSpec | None = None
    work_scope_factories: tuple[Any, ...] = ()

    def bind_parameters(self, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve constructor defaults and explicit partial bindings without calling them."""
        original, args, keywords = _unwrap_partial(self.factory)
        signature = inspect.signature(original)
        bound = signature.bind(*args, **{**keywords, **parameters})
        bound.apply_defaults()
        effective = dict(bound.arguments)
        for name, parameter in signature.parameters.items():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                effective.update(effective.pop(name))
        return effective


class ComponentRegistry:
    """An explicit registry with one collision domain for all component kinds.

    Registry instances are passed into Recipe binding. The framework does not
    hide registration state in module globals, and Recipe files can only refer
    to registered names rather than arbitrary Python import paths.
    """

    def __init__(self, *, model_assets: ModelAssetsPolicy | None = None) -> None:
        self._model_assets = model_assets
        self._registrations: dict[str, ComponentRegistration] = {}

    def register(
        self,
        *,
        name: str,
        kind: ComponentKind,
        factory: ComponentFactory,
        dataset_outputs: tuple[DatasetOutputDescriptor, ...]
        | list[DatasetOutputDescriptor]
        | None = None,
        dataset_output_resolver: DatasetOutputResolver | None = None,
        dependencies: Mapping[str, object] | None = None,
        stage_description: StageDescriptionResolver | None = None,
        configuration_validator: ConfigurationValidator | None = None,
    ) -> None:
        normalized_name = _validate_name(name)
        if normalized_name in self._registrations:
            previous = self._registrations[normalized_name]
            raise ConfigurationError(
                f"component name {normalized_name!r} is already registered as "
                f"{previous.kind.value!r}"
            )
        if not callable(factory):
            raise TypeError("factory must be callable")
        original, args, keywords = _unwrap_partial(factory)
        declaration = getattr(original, "__dict__", {}).get(_DECLARATION_ATTRIBUTE)
        injected_parameters: frozenset[str] = frozenset()
        bindings: dict[str, object] = {}
        effective_dependencies: dict[str, object] = {}
        if isinstance(declaration, ComponentDeclaration):
            if declaration.kind is not kind:
                raise ConfigurationError(f"component {name!r} declaration kind differs")
            try:
                positional_arguments = inspect.signature(original).bind_partial(*args).arguments
                positional_parameters = set(positional_arguments)
            except TypeError as error:
                raise ConfigurationError(
                    f"invalid partial binding for component {name!r}: {error}"
                ) from error
            bound_parameters = positional_parameters | keywords.keys()
            missing = set(declaration.inject) - bound_parameters - set(dependencies or {})
            if missing:
                raise ConfigurationError(
                    f"component {name!r} lacks dependencies: {', '.join(sorted(missing))}"
                )
            bindings = {
                key: dependencies[key]
                for key in declaration.inject
                if dependencies is not None
                and key in dependencies
                and key not in positional_parameters
            }
            if bindings:
                factory = partial(factory, **bindings)
            effective_arguments = {**positional_arguments, **keywords, **bindings}
            effective_dependencies = {key: effective_arguments[key] for key in declaration.inject}
            injected_parameters = frozenset(declaration.inject)
            if dataset_output_resolver is None:
                dataset_output_resolver = declaration.dataset_output_resolver
            if stage_description is None:
                stage_description = declaration.stage_description
            if configuration_validator is None:
                configuration_validator = declaration.configuration_validator
        if stage_description is None:
            stage_description = getattr(original, "describe", None)
        if configuration_validator is None:
            configuration_validator = getattr(original, "validate_configuration", None)
        if configuration_validator is not None:
            constructor_parameters = inspect.signature(original).parameters
            for key, parameter in inspect.signature(configuration_validator).parameters.items():
                if key not in constructor_parameters or parameter.kind not in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    raise ConfigurationError(
                        f"component {name!r} configuration validator must accept constructor "
                        f"parameters by name: {key!r}"
                    )
        declared = dataset_outputs
        if declared is None:
            declared = getattr(original, "DATASET_OUTPUTS", ())
        try:
            normalized_outputs = canonical_dataset_output_descriptors(declared)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid dataset_outputs for component {normalized_name!r}: {error}"
            ) from error
        if normalized_outputs and kind is not ComponentKind.OPERATOR:
            raise ConfigurationError("only operator components may declare Dataset outputs")
        if dataset_output_resolver is not None and (
            normalized_outputs or kind is not ComponentKind.OPERATOR
        ):
            raise ConfigurationError("output resolver requires an operator without static outputs")
        self._registrations[normalized_name] = ComponentRegistration(
            name=normalized_name,
            kind=kind,
            factory=factory,
            dataset_outputs=normalized_outputs,
            dataset_output_resolver=dataset_output_resolver,
            component=original,
            injected_parameters=injected_parameters,
            stage_description=stage_description,
            configuration_validator=configuration_validator,
            runtime=declaration.runtime if isinstance(declaration, ComponentDeclaration) else None,
            work_scope_factories=tuple(
                scope
                for dependency in effective_dependencies.values()
                if (
                    scope := getattr(
                        getattr(dependency, "__self__", dependency), "work_scope", None
                    )
                )
                is not None
            ),
        )

    def register_declared(
        self, factory: ComponentFactory, *, dependencies: Mapping[str, object]
    ) -> None:
        declaration = getattr(factory, "__dict__", {}).get(_DECLARATION_ATTRIBUTE)
        if not isinstance(declaration, ComponentDeclaration):
            raise ConfigurationError("component has no direct declaration")
        self.register(
            name=declaration.name, kind=declaration.kind, factory=factory, dependencies=dependencies
        )

    def resolve(self, name: str, *, kind: ComponentKind) -> ComponentRegistration:
        """Resolve a registered name and verify its expected component kind."""

        normalized_name = _validate_name(name)
        try:
            registration = self._registrations[normalized_name]
        except KeyError as error:
            raise ConfigurationError(
                f"unknown {kind.value} component {normalized_name!r}"
            ) from error
        if registration.kind is not kind:
            raise ConfigurationError(
                f"component {normalized_name!r} is registered as "
                f"{registration.kind.value!r}, not {kind.value!r}"
            )
        return registration

    def create(
        self,
        name: str,
        *,
        kind: ComponentKind,
        parameters: Mapping[str, Any] | None = None,
    ) -> object:
        """Validate constructor shape and instantiate a registered component."""

        kwargs = self.prepare_configuration(name, kind=kind, parameters=parameters or {})
        registration = self._validate_arguments(name, kind=kind, parameters=kwargs)
        try:
            instance = registration.factory(**kwargs)
            from recipe.common.core.stage import Stage

            if isinstance(instance, Stage):
                instance.work_scope_factories = registration.work_scope_factories
            if registration.runtime is not None:
                if self._model_assets is None:
                    raise ConfigurationError(
                        "declared model runtime requires a Deployment model cache binding"
                    )
                if not isinstance(instance, Stage):
                    raise ConfigurationError("model runtime requires Stage")
                identity = registration.runtime.identity(type(instance))
                instance.bind_runtime(
                    StageRuntimeBinding(
                        name,
                        registration.runtime,
                        json.dumps(identity, sort_keys=True),
                        self._model_assets,
                    )
                )
            return instance
        except ConfigurationError:
            raise
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid parameters for {kind.value} component {name!r}: {error}"
            ) from error

    def _validate_arguments(
        self, name: str, *, kind: ComponentKind, parameters: Mapping[str, Any] | None
    ) -> ComponentRegistration:
        registration = self.resolve(name, kind=kind)
        kwargs = dict(parameters or {})
        forbidden = registration.injected_parameters.intersection(kwargs)
        if forbidden:
            raise ConfigurationError(
                f"component {name!r} cannot override injected parameters: "
                + ", ".join(sorted(forbidden))
            )
        try:
            inspect.signature(registration.factory).bind(**kwargs)
        except TypeError as error:
            raise ConfigurationError(
                f"invalid parameters for {kind.value} component {name!r}: {error}"
            ) from error
        return registration

    def validate_parameters(
        self,
        name: str,
        *,
        kind: ComponentKind,
        parameters: Mapping[str, Any] | None = None,
        require_runtime_bindings: bool = True,
    ) -> ComponentRegistration:
        """Validate constructor arguments without constructing the component."""
        kwargs = self.prepare_configuration(name, kind=kind, parameters=parameters or {})
        registration = self._validate_arguments(name, kind=kind, parameters=kwargs)
        try:
            validators = [registration.configuration_validator]
            if require_runtime_bindings:
                validators.append(
                    getattr(registration.component, "validate_runtime_bindings", None)
                )
            for validator in validators:
                if validator is None:
                    continue
                bound = registration.bind_parameters(kwargs)
                validator(
                    **{
                        key: bound[key]
                        for key in inspect.signature(validator).parameters
                        if key in bound
                    }
                )
        except ConfigurationError:
            raise
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid parameters for {kind.value} component {name!r}: {error}"
            ) from error
        return registration

    def prepare_configuration(
        self,
        name: str,
        *,
        kind: ComponentKind,
        parameters: Mapping[str, Any],
        base: Path | None = None,
    ) -> dict[str, Any]:
        """Freeze optional Stage-owned external parameters before pure validation."""
        registration = self._validate_arguments(name, kind=kind, parameters=parameters)
        prepare = getattr(registration.component, "prepare_configuration", None)
        if prepare is None:
            return dict(parameters)
        try:
            resolved = prepare(registration.bind_parameters(parameters), base=base)
            if not isinstance(resolved, Mapping) or any(
                not isinstance(key, str) for key in resolved
            ):
                raise ValueError("prepared configuration must be a string-keyed mapping")
            result = json.loads(json.dumps(dict(resolved), allow_nan=False))
            self._validate_arguments(name, kind=kind, parameters=result)
            return cast(dict[str, Any], result)
        except ConfigurationError:
            raise
        except (TypeError, ValueError, OSError) as error:
            raise ConfigurationError(f"invalid configuration for {name!r}: {error}") from error

    def registrations(self) -> tuple[ComponentRegistration, ...]:
        """Return a deterministic snapshot for diagnostics and tests."""

        return tuple(self._registrations[name] for name in sorted(self._registrations))

    def resolve_dataset_outputs(
        self, name: str, parameters: Mapping[str, Any]
    ) -> tuple[DatasetOutputDescriptor, ...]:
        """Freeze Stage-owned outputs after validating configuration, without data I/O."""
        parameters = self.prepare_configuration(
            name, kind=ComponentKind.OPERATOR, parameters=parameters
        )
        registration = self.resolve(name, kind=ComponentKind.OPERATOR)
        if registration.dataset_output_resolver is None:
            return registration.dataset_outputs
        try:
            return canonical_dataset_output_descriptors(
                registration.dataset_output_resolver(registration.bind_parameters(parameters))
            )
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid bound Dataset outputs for {name}: {error}"
            ) from error

    def resolve_field_semantics(self, name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve optional pure Stage-owned field semantics without constructing a Stage."""
        parameters = self.prepare_configuration(
            name, kind=ComponentKind.OPERATOR, parameters=parameters
        )
        registration = self.validate_parameters(
            name, kind=ComponentKind.OPERATOR, parameters=parameters, require_runtime_bindings=False
        )
        resolver = getattr(registration.component, "describe_field_semantics", None)
        if resolver is None:
            return {}
        try:
            value = resolver(registration.bind_parameters(parameters))
            if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
                raise ValueError("field semantics must be a string-keyed mapping")
            return json.loads(json.dumps(dict(value), allow_nan=False))  # type: ignore[no-any-return]
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"invalid bound field semantics for {name}: {error}"
            ) from error


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("component name must be a non-empty string")
    if name != name.strip():
        raise ValueError("component name must not contain surrounding whitespace")
    return name
