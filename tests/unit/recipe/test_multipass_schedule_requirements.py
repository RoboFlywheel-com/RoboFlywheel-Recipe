"""Parameter-only scheduling declarations fail before component or data preparation."""

from dataclasses import replace
from functools import partial

import pytest
import yaml  # type: ignore[import-untyped]
from tests.deployment_fixtures import deployment_document
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe import run
from recipe.common.core.errors import ConfigurationError
from recipe.common.core.registry import ComponentKind
from recipe.deployment import DeploymentProfile
from recipe.execution_bootstrap import compile_execution_bootstrap
from recipe.govern.execution import RunRequest, prepare_govern
from recipe.govern.pipeline.multipass.runtime import MultiPassRuntime
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.registry import create_builtin_registry
from recipe.govern.runtime import compile_runtime_plan
from recipe.govern.spec import ComponentSpec, GovernSpec
from recipe.schema import Recipe

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def leaf():
    return GovernSpec.from_dict(
        {
            "name": "scheduling",
            "reader": {"type": "lerobot", "paths": ["/nonexistent/dataset"]},
            "pipeline": [{"example_tag": {"tag": "barrier"}}],
            "writer": {"type": "governance_sidecar"},
        }
    )


def full_document():
    module = leaf().to_dict()
    module.pop("name")
    return {
        "recipe": {"name": "scheduling", "schema_version": "1.0"},
        "govern": {"one": module},
    }


def install_requirement(monkeypatch):
    monkeypatch.setattr(
        ExampleTagOperator,
        "required_multipass_schedule",
        staticmethod(lambda parameters: "all_pass1" if parameters["tag"] == "barrier" else None),
        raising=False,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("scheduling rejection must precede component/data/model preparation")

    monkeypatch.setattr(GovernSpec, "with_component_defaults", forbidden)
    monkeypatch.setattr(GovernSpec, "bind", forbidden)


@pytest.mark.parametrize("runtime_class", [Runtime, MultiPassRuntime])
def test_public_runtime_rejects_before_binding_or_preparation(tmp_path, monkeypatch, runtime_class):
    install_requirement(monkeypatch)
    runtime = runtime_class(
        runtime_plan=compile_runtime_plan({}, default_root=tmp_path),
    )
    with pytest.raises(
        ConfigurationError,
        match=r"pipeline\.0\.example_tag requires runtime\.multipass_schedule='all_pass1'",
    ):
        runtime.run(leaf(), run_id="reject")
    assert not (tmp_path / "runs" / "reject").exists()


def test_public_recipe_run_checks_before_external_configuration(tmp_path, monkeypatch):
    install_requirement(monkeypatch)
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(full_document()))
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment_document(tmp_path / "work")))
    with pytest.raises(
        ConfigurationError,
        match=r"govern\.one/pipeline\.0\.example_tag requires .*='all_pass1'",
    ):
        run(recipe_path, deployment_path, execution_id="reject")


def test_direct_full_bootstrap_checks_before_store_preparation(tmp_path, monkeypatch):
    install_requirement(monkeypatch)
    value = Recipe.from_dict(full_document())
    with pytest.raises(ConfigurationError, match="govern.one/pipeline.0.example_tag requires"):
        compile_execution_bootstrap(
            value, DeploymentProfile.from_dict(deployment_document(tmp_path)), environment={}
        )


@pytest.mark.parametrize("schedule", ["dataset", "all_pass1"])
def test_govern_preparation_uses_effective_runtime_plan(tmp_path, monkeypatch, schedule):
    install_requirement(monkeypatch)
    plan = replace(compile_runtime_plan({}, default_root=tmp_path), multipass_schedule=schedule)
    request = RunRequest(leaf(), None, run_id="reject", runtime_plan=plan)
    if schedule == "dataset":
        with pytest.raises(ConfigurationError, match="requires runtime.multipass_schedule"):
            prepare_govern(request, environment={})
    else:
        # The required schedule passes and reaches normal configuration preparation.
        def reached(*args, **kwargs):
            raise RuntimeError("configuration preparation reached")

        monkeypatch.setattr(GovernSpec, "with_component_defaults", reached)
        with pytest.raises(RuntimeError, match="configuration preparation reached"):
            prepare_govern(request, environment={})


class ParameterRequirement:
    def __init__(self, *, require_barrier=True, **kwargs):
        pytest.fail("pure scheduling validation constructed a component")

    @staticmethod
    def required_multipass_schedule(parameters):
        return "all_pass1" if parameters["require_barrier"] else None


@pytest.mark.parametrize(
    "location,kind,address",
    [
        ("reader", ComponentKind.READER, "reader"),
        ("writer", ComponentKind.WRITER, "writer"),
        ("dataset", ComponentKind.STAGE, "reader.dataset_pipeline.0.parameter_requirement"),
        ("validator", ComponentKind.VALIDATOR, "reader.validators.0.parameter_requirement"),
        ("operator", ComponentKind.OPERATOR, "pipeline.0.parameter_requirement"),
        ("converge", ComponentKind.CONVERGE_OP, "pipeline.0.parameter_requirement"),
        ("aggregate", ComponentKind.AGGREGATE, "aggregate.0.parameter_requirement"),
    ],
)
def test_all_registered_component_categories_can_declare_schedule(location, kind, address):
    registry = create_builtin_registry()
    registry.register(name="parameter_requirement", kind=kind, factory=ParameterRequirement)
    document = leaf().to_dict()
    if location in {"reader", "writer"}:
        document[location]["type"] = "parameter_requirement"
    elif location == "dataset":
        document["reader"]["dataset_pipeline"] = [{"parameter_requirement": {}}]
    elif location == "validator":
        document["reader"]["validators"] = ["parameter_requirement"]
    elif location == "aggregate":
        document["aggregate"] = [{"parameter_requirement": {}}]
    elif location == "converge":
        document["pipeline"] = [
            {
                "converge": {
                    "op": "parameter_requirement",
                    "provider": {"type": "inline_evidence", "fields": {"score": "score"}},
                }
            }
        ]
    else:
        document["pipeline"] = [{"parameter_requirement": {}}]
    value = GovernSpec.from_dict(document)
    with pytest.raises(ConfigurationError) as raised:
        value.validate_multipass_schedule(registry, "dataset")
    assert str(raised.value).startswith(
        f"{address} requires runtime.multipass_schedule='all_pass1'"
    )
    value.validate_multipass_schedule(registry, "all_pass1")


@pytest.mark.parametrize("require_barrier", [True, False])
def test_requirement_receives_constructor_and_partial_defaults(require_barrier):
    registry = create_builtin_registry()
    registry.register(
        name="parameter_requirement",
        kind=ComponentKind.OPERATOR,
        factory=partial(ParameterRequirement, require_barrier=require_barrier),
    )
    value = replace(leaf(), pipeline=(ComponentSpec("parameter_requirement", {}),))
    value.validate_multipass_schedule(registry, "all_pass1")
    if require_barrier:
        with pytest.raises(ConfigurationError, match="requires .*='all_pass1'"):
            value.validate_multipass_schedule(registry, "dataset")
    else:
        value.validate_multipass_schedule(registry, "dataset")


@pytest.mark.parametrize("invalid", [True, 1, "unknown", [], {}])
def test_invalid_requirement_is_configuration_error(monkeypatch, invalid):
    monkeypatch.setattr(
        ParameterRequirement,
        "required_multipass_schedule",
        staticmethod(lambda parameters: invalid),
    )
    registry = create_builtin_registry()
    registry.register(
        name="parameter_requirement", kind=ComponentKind.OPERATOR, factory=ParameterRequirement
    )
    value = replace(leaf(), pipeline=(ComponentSpec("parameter_requirement", {}),))
    with pytest.raises(
        ConfigurationError, match="pipeline.0.parameter_requirement: invalid required_multipass"
    ):
        value.validate_multipass_schedule(registry, "dataset")
