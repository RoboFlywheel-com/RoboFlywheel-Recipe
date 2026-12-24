import pytest

from recipe.common.core import ComponentKind, ComponentRegistry, ConfigurationError


class Reader:
    def __init__(self, *, path: str) -> None:
        self.path = path


def test_registry_resolves_and_constructs_by_explicit_kind() -> None:
    registry = ComponentRegistry()
    registry.register(name="reader", kind=ComponentKind.READER, factory=Reader)

    reader = registry.create("reader", kind=ComponentKind.READER, parameters={"path": "/dataset"})

    assert isinstance(reader, Reader)
    assert reader.path == "/dataset"


def test_registry_has_one_name_collision_domain() -> None:
    registry = ComponentRegistry()
    registry.register(name="shared", kind=ComponentKind.READER, factory=Reader)

    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register(name="shared", kind=ComponentKind.WRITER, factory=Reader)


def test_registry_rejects_unknown_names_kinds_and_constructor_shape() -> None:
    registry = ComponentRegistry()
    registry.register(name="reader", kind=ComponentKind.READER, factory=Reader)

    with pytest.raises(ConfigurationError, match="unknown writer"):
        registry.resolve("missing", kind=ComponentKind.WRITER)
    with pytest.raises(ConfigurationError, match="not 'writer'"):
        registry.resolve("reader", kind=ComponentKind.WRITER)
    with pytest.raises(ConfigurationError, match="invalid parameters"):
        registry.create("reader", kind=ComponentKind.READER, parameters={})


def test_declarations_bind_dependencies_without_wrapping_or_shared_state():
    from recipe.common.core.registry import component

    calls = []

    @component(name="injected", kind=ComponentKind.OPERATOR, inject=("resource",))
    class Injected:
        def __init__(self, *, resource, value=1):
            calls.append(resource)
            self.resource, self.value = resource, value

    first, second = ComponentRegistry(), ComponentRegistry()
    left, right = object(), object()
    first.register_declared(Injected, dependencies={"resource": left})
    second.register_declared(Injected, dependencies={"resource": right})
    assert calls == []
    assert first.resolve("injected", kind=ComponentKind.OPERATOR).component is Injected
    with pytest.raises(ConfigurationError, match="lacks dependencies"):
        ComponentRegistry().register_declared(Injected, dependencies={})
    for value in (None, object()):
        with pytest.raises(ConfigurationError, match="cannot override injected"):
            first.create("injected", kind=ComponentKind.OPERATOR, parameters={"resource": value})
    assert calls == []
    assert first.create("injected", kind=ComponentKind.OPERATOR).resource is left
    assert second.create("injected", kind=ComponentKind.OPERATOR).resource is right
    with pytest.raises(ConfigurationError, match="already registered"):
        first.register(name="injected", kind=ComponentKind.WRITER, factory=Reader)


def test_partial_preserves_original_dataset_outputs():
    from functools import partial

    from tests.stage_fixtures.example_dataset import ExampleDatasetOutputOperator

    from recipe.common.core.dataset_outputs import canonical_dataset_output_descriptors

    registry = ComponentRegistry()
    registry.register(
        name="output",
        kind=ComponentKind.OPERATOR,
        factory=partial(ExampleDatasetOutputOperator, stage_added_scale=2),
    )
    assert registry.resolve_dataset_outputs("output", {}) == canonical_dataset_output_descriptors(
        ExampleDatasetOutputOperator.DATASET_OUTPUTS
    )
    registry.validate_parameters("output", kind=ComponentKind.OPERATOR)
    assert (
        registry.create(
            "output", kind=ComponentKind.OPERATOR, parameters={"stage_added_scale": 3}
        ).stage_added_scale
        == 3
    )


def test_discovery_is_explicit_deterministic_and_does_not_inherit_declarations(
    tmp_path, monkeypatch
):
    from recipe.common.core.registry import discover_components

    package = tmp_path / "trusted_components"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "one.py").write_text("""
from recipe.common.core.registry import component, ComponentKind
@component(name="one", kind=ComponentKind.READER)
class One:
    def __init__(self):
        raise AssertionError("discovery constructed a component")
class UndeclaredChild(One):
    pass
""")
    (package / "two.py").write_text("from .one import One\n")
    (package / "_worker.py").write_text("raise AssertionError('private worker imported')\n")
    (package / "model_worker.py").write_text("raise AssertionError('model worker imported')\n")
    nested = package / "nested"
    nested.mkdir()
    (nested / "__init__.py").write_text("")
    (nested / "leaf.py").write_text("""
from recipe.common.core.registry import component, ComponentKind
@component(name="nested", kind=ComponentKind.OPERATOR)
def nested():
    raise AssertionError("discovery called a factory")
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    found = discover_components(("trusted_components",))
    assert [f.__name__ for f in found] == ["nested", "One"]
    assert discover_components(("trusted_components",)) == found
    first = ComponentRegistry()
    first.register_declared(found[0], dependencies={})
    assert [r.name for r in first.registrations()] == ["nested"]
    (package / "broken.py").write_text("raise ImportError('broken dependency')\n")
    with pytest.raises(ConfigurationError, match="trusted_components.broken.*broken dependency"):
        discover_components(("trusted_components",))


def test_declarations_share_name_conflicts_and_validate_injection_signatures():
    from recipe.common.core.registry import component

    with pytest.raises(ConfigurationError, match="no injectable parameter"):
        component(name="bad", kind=ComponentKind.READER, inject=("missing",))(Reader)

    @component(name="collision", kind=ComponentKind.READER)
    class First:
        pass

    @component(name="collision", kind=ComponentKind.WRITER)
    class Other:
        pass

    registry = ComponentRegistry()
    registry.register_declared(First, dependencies={})
    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register_declared(Other, dependencies={})


def test_create_preserves_iterator_constructor_arguments():
    from recipe.govern.stages.readers.lerobot_v21 import LeRobotReader

    registry = ComponentRegistry()
    registry.register_declared(LeRobotReader, dependencies={})
    reader = registry.create(
        "lerobot", kind=ComponentKind.READER, parameters={"paths": iter(["one", "two"])}
    )
    assert reader.paths == ("one", "two")


def test_field_semantics_hook_uses_bound_defaults_without_construction():
    from functools import partial

    class Producer:
        def __init__(self, *, unit="m"):
            pytest.fail("field semantics must not construct a component")

        @staticmethod
        def describe_field_semantics(parameters):
            return {"delivered": {"components": [{"name": "x", "unit": parameters["unit"]}]}}

    registry = ComponentRegistry()
    registry.register(
        name="producer", kind=ComponentKind.OPERATOR, factory=partial(Producer, unit="rad")
    )
    assert registry.resolve_field_semantics("producer", {}) == {
        "delivered": {"components": [{"name": "x", "unit": "rad"}]}
    }


def test_field_semantics_hook_rejects_non_json_values():
    class Producer:
        @staticmethod
        def describe_field_semantics(parameters):
            return {"delivered": {"transform_digest": float("nan")}}

    registry = ComponentRegistry()
    registry.register(name="invalid_semantics", kind=ComponentKind.OPERATOR, factory=Producer)
    with pytest.raises(ConfigurationError, match="invalid bound field semantics"):
        registry.resolve_field_semantics("invalid_semantics", {})


@pytest.mark.parametrize("prepared", [[], {1: "invalid-key"}, {"option": float("nan")}])
def test_configuration_preparation_rejects_invalid_business_mappings(prepared):
    class Configurable:
        def __init__(self, *, option=None):
            pytest.fail("configuration preparation constructed a component")

        @staticmethod
        def prepare_configuration(parameters, *, base=None):
            return prepared

    registry = ComponentRegistry()
    registry.register(name="configurable", kind=ComponentKind.OPERATOR, factory=Configurable)
    with pytest.raises(ConfigurationError, match="prepared configuration|Out of range"):
        registry.prepare_configuration("configurable", kind=ComponentKind.OPERATOR, parameters={})


def test_positional_partial_satisfies_declared_injection_without_constructor_calls():
    from functools import partial

    from recipe.common.core.registry import component

    calls = []

    @component(name="positional", kind=ComponentKind.OPERATOR, inject=("resource",))
    class Injected:
        def __init__(self, resource, *, value=1):
            calls.append(resource)
            self.resource = resource
            self.value = value

    resource = object()
    registry = ComponentRegistry()
    registry.register(
        name="positional", kind=ComponentKind.OPERATOR, factory=partial(Injected, resource)
    )
    registry.validate_parameters("positional", kind=ComponentKind.OPERATOR)
    assert calls == []
    for value in (None, object()):
        with pytest.raises(ConfigurationError, match="cannot override injected"):
            registry.create(
                "positional", kind=ComponentKind.OPERATOR, parameters={"resource": value}
            )
    actual = registry.create("positional", kind=ComponentKind.OPERATOR, parameters={"value": 2})
    assert actual.resource is resource
    assert actual.value == 2
    assert calls == [resource]


@pytest.mark.parametrize("use_partial", [False, True])
def test_explicit_registration_accepts_slotted_callable_without_metadata(use_partial):
    from functools import partial

    calls = []

    class SlottedFactory:
        __slots__ = ()

        def __call__(self, *, path):
            calls.append(path)
            return Reader(path=path)

    original = SlottedFactory()
    factory = partial(original) if use_partial else original
    registry = ComponentRegistry()
    registry.register(name="slotted", kind=ComponentKind.READER, factory=factory)
    registration = registry.validate_parameters(
        "slotted", kind=ComponentKind.READER, parameters={"path": "dataset"}
    )
    assert registration.bind_parameters({"path": "dataset"}) == {"path": "dataset"}
    assert calls == []
    actual = registry.create("slotted", kind=ComponentKind.READER, parameters={"path": "dataset"})
    assert actual.path == "dataset"
    assert calls == ["dataset"]
