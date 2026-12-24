from __future__ import annotations

import pytest

import recipe
from recipe.cli.run import main
from recipe.execution_coordinator import RecipeExecutionResult

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def test_cli_and_python_facade_share_complete_recipe_service(monkeypatch, capsys):
    calls = []
    result = RecipeExecutionResult("ex", "executed", {"mix.base": "reused"}, {"mix.base": "digest"})

    def run(recipe, deployment, *, result_consumer=None, **kwargs):
        calls.append((recipe, deployment, {**kwargs, "result_consumer": result_consumer}))
        return result

    monkeypatch.setattr("recipe.cli.run.run_recipe", run)
    monkeypatch.setattr("recipe.execution.run_recipe", run)
    assert (
        recipe.run("recipe.yaml", "deployment.yaml", execution_id="ex", modules=["mix.base"])
        is result
    )
    assert (
        main(
            [
                "--config",
                "recipe.yaml",
                "--deployment",
                "deployment.yaml",
                "--execution-id",
                "ex",
                "--modules",
                "mix.base",
            ]
        )
        == 0
    )
    left, right = calls
    assert left[:2] == right[:2]
    assert left[2] == {k: v for k, v in right[2].items() if k != "overrides"}
    assert right[2]["overrides"] == ()
    assert capsys.readouterr().out.splitlines() == [
        "execution_id=ex",
        "status=executed",
        "module=mix.base,reused",
        "receipt=mix.base,digest",
    ]


def test_cli_forwards_existing_field_overrides(monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return RecipeExecutionResult("ex", "executed", {}, {})

    monkeypatch.setattr("recipe.cli.run.run_recipe", run)
    override = "govern.a.pipeline.0.example_tag.tag=updated"
    assert (
        main(["--config", "recipe.yaml", "--deployment", "deployment.yaml", "--set", override]) == 0
    )
    assert calls[0]["overrides"] == (override,)


def test_cli_and_api_forward_url_timeout(monkeypatch):
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return RecipeExecutionResult("url", "executed", {}, {})

    monkeypatch.setattr("recipe.cli.run.run_recipe", run)
    monkeypatch.setattr("recipe.execution.run_recipe", run)
    recipe.run("https://example/recipe", "https://example/deployment", configuration_timeout=120)
    assert (
        main(
            [
                "--config",
                "https://example/recipe",
                "--deployment",
                "https://example/deployment",
                "--configuration-timeout",
                "120",
            ]
        )
        == 0
    )
    assert [options["configuration_timeout"] for _, options in calls] == [120, 120]
    assert calls[0][0] == calls[1][0]


def test_cli_returns_failure_for_failed_execution(monkeypatch, capsys):
    monkeypatch.setattr(
        "recipe.cli.run.run_recipe",
        lambda *a, **k: RecipeExecutionResult("ex", "failed", {"mix.base": "failed"}, {}),
    )
    assert main(["--config", "recipe.yaml", "--deployment", "deployment.yaml"]) == 1
    assert "module=mix.base,failed" in capsys.readouterr().out


def test_cli_reports_configuration_error_before_execution(capsys, tmp_path):
    import yaml
    from tests.deployment_fixtures import deployment_document

    deployment = tmp_path / "deployment.yaml"
    deployment.write_text(yaml.safe_dump(deployment_document(tmp_path / "workspace")))
    assert (
        main(
            [
                "--config",
                "tests/fixtures/recipes/minimal_lerobot.yaml",
                "--deployment",
                str(deployment),
            ]
        )
        == 1
    )
    assert "public Recipe schema_version must be '1.0'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flag", ["--run-id", "--cache-mode", "--publication-root", "--credentials-file"]
)
def test_cli_rejects_retired_leaf_options(flag):
    with pytest.raises(SystemExit) as error:
        main(["--config", "recipe.yaml", "--deployment", "deployment.yaml", flag, "value"])
    assert error.value.code == 2


def test_public_package_has_no_legacy_leaf_alias():
    assert not hasattr(recipe, "run_single_pass")


def test_cli_serializes_training_result(monkeypatch, capsys):
    result = RecipeExecutionResult(
        "ex",
        "executed",
        {"training.evo": "reused"},
        {},
        training={"training.evo": {"location": {"uri": "file:///delivery.json"}}},
    )
    monkeypatch.setattr("recipe.cli.run.run_recipe", lambda *a, **k: result)
    assert (
        main(
            ["--config", "recipe.yaml", "--deployment", "deployment.yaml", "--modules", "training"]
        )
        == 0
    )
    output = capsys.readouterr().out.splitlines()
    assert 'training={"training.evo": {"location": {"uri": "file:///delivery.json"}}}' in output
    assert not any(line.startswith("export=") for line in output)
