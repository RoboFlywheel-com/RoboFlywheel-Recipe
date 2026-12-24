from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import pytest
from tests.contract.support.operator_contracts import make_episode_task
from tests.stage_fixtures.example_derivation import ExampleDerivationOperator

from recipe.common.core import (
    ConfigurationError,
    ContractError,
    GovernanceOutcome,
)
from recipe.common.core.conditional import StageCondition, StageExecutionRule
from recipe.common.core.errors import FailurePolicy
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.executor import StageAdapter
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class Probe(Operator):
    def __init__(self, name="B", *, custom=False):
        super().__init__(name=name, properties=OperatorProperties(True, True, False, True))
        self.calls = []
        self.notifications = []
        self.custom = custom

    def process(self, task):
        if not self.custom:
            return super().process(task)
        for episode in task.episodes:
            self.process_episode(episode)
            episode.record_passed(self.name)
        return task

    def process_episode(self, episode):
        self.calls.append(episode.episode_uid)

    def on_episode_skipped(self, episode):
        self.notifications.append(episode.episode_uid)


def scored_task(values):
    task = make_episode_task(len(values))
    for episode, value in zip(task.episodes, values, strict=True):
        if value is not None:
            episode.record_score("ratio", value, stage_name="A")
        episode.record_passed("A")
    return task


def condition(**kwargs):
    return StageCondition("A", "score", "ratio", 0.2, 1.0, **kwargs)


@pytest.mark.parametrize("custom", [False, True])
def test_local_skip_preserves_other_episodes_and_independent_branch(custom):
    task = scored_task([0.05, 0.2, 1.0, None])
    b = Probe(custom=custom)
    b.execution_rule = StageExecutionRule(("A",), condition(), "skip_stage")
    result = StageAdapter(b).process_batch((task,))
    task = result.outputs[0]
    c = Probe("C")
    c.execution_rule = StageExecutionRule(("B",))
    c.process_task(task)
    d = Probe("D")
    d.execution_rule = StageExecutionRule()
    d.process_task(task)
    assert len(b.calls) == len(c.calls) == 3
    assert len(d.calls) == 4
    assert all(e.is_active for e in task.episodes)
    assert json.loads(task.episodes[0].governance[2].message)["reason_code"] == "upstream_skipped"
    assert (
        json.loads(task.episodes[3].governance[1].message)["reason_code"]
        == "condition_input_missing"
    )
    assert len(b.notifications) == 1


def test_remaining_skip_has_distinct_terminal_and_retains_task_coverage():
    task = scored_task([0.05, 0.5])
    b = Probe()
    b.execution_rule = StageExecutionRule(("A",), condition())
    original_id = task.task_id
    task = b.process_batch((task,))[0]
    d = Probe("D")
    d.execution_rule = StageExecutionRule()
    task = d.process_task(task)
    assert task.task_id == original_id
    assert len(task.episodes) == 2
    assert task.episodes[0].terminal_outcome is GovernanceOutcome.SKIPPED
    assert not task.episodes[0].is_active
    assert len(b.calls) == len(d.calls) == 1
    assert json.loads(task.episodes[0].governance[-1].message)["reason_code"] == "remaining_skipped"


def test_dependency_skip_does_not_activate_unevaluated_skip_remaining():
    task = scored_task([None])
    task.episodes[0].governance.clear()
    task.episodes[0].record_skipped("A", "test")
    b = Probe()
    b.execution_rule = StageExecutionRule(("A",), condition())
    b.process_task(task)
    assert task.episodes[0].is_active
    assert not b.calls


@pytest.mark.parametrize("terminal", ["filtered", "failed"])
def test_original_inactive_reason_is_not_overwritten(terminal):
    task = scored_task([0.05])
    getattr(task.episodes[0], f"mark_{terminal}")("filter", "original")
    b = Probe()
    b.execution_rule = StageExecutionRule(("A",), condition())
    b.process_task(task)
    assert task.episodes[0].terminal_outcome.value == terminal
    assert task.episodes[0].skip_remaining_stage is None


def raw_recipe():
    return {
        "name": "conditional",
        "reader": {"type": "lerobot", "paths": ["/dataset"]},
        "pipeline": [
            {
                "example_tag": {"tag": "source", "stress_100_columns": True},
                "outputs": {"scores": [{"key": "stress_score_00", "name": "ratio"}]},
            },
            {
                "example_tag": {"tag": "conditional"},
                "when": {
                    "field": {
                        "stage": "pipeline.0.example_tag",
                        "kind": "score",
                        "key": "stress_score_00",
                    },
                    "range": {"min": 0.2, "max": 1.0},
                },
            },
        ],
        "writer": {"type": "governance_sidecar"},
    }


def test_default_actions_have_identical_identity_and_same_named_stages_are_distinct():
    raw = raw_recipe()
    explicit = deepcopy(raw)
    explicit["pipeline"][1].update(on_false="skip_remaining", on_missing="run")
    registry = create_builtin_registry()
    implicit_spec, explicit_spec = (GovernSpec.from_dict(r) for r in (raw, explicit))
    assert implicit_spec.to_dict() == explicit_spec.to_dict()
    assert (
        implicit_spec.compile_plan(registry).fingerprint
        == explicit_spec.compile_plan(registry).fingerprint
    )
    a, b = implicit_spec.bind(registry).operators
    assert a.name != b.name
    task = make_episode_task()
    a.process_task(task)
    b.process_task(task)
    assert task.episodes[0].terminal_outcome is GovernanceOutcome.SKIPPED


@pytest.mark.parametrize(
    "change,match",
    [
        (
            lambda r: r["pipeline"][1]["when"]["field"].update(stage="pipeline.1.example_tag"),
            "preceding",
        ),
        (lambda r: r["pipeline"][1]["when"]["field"].update(stage="unknown"), "unknown"),
        (lambda r: r["pipeline"][1]["when"]["range"].update(min=True), "finite"),
        (
            lambda r: r["pipeline"][1]["when"]["range"].update(min=1, max=1, include_min=False),
            "empty",
        ),
        (lambda r: r["pipeline"][1].update(on_missing="skip"), "on_missing"),
        (lambda r: r["pipeline"][0].update(on_false="skip_remaining"), "require when"),
    ],
)
def test_configuration_errors_are_rejected(change, match):
    raw = raw_recipe()
    change(raw)
    with pytest.raises(ConfigurationError, match=match):
        GovernSpec.from_dict(raw)


@pytest.mark.parametrize("field", ["kind", "on_false"])
def test_invalid_yaml_action_and_kind_types_are_configuration_errors(field):
    raw = raw_recipe()
    if field == "kind":
        raw["pipeline"][1]["when"]["field"]["kind"] = []
    else:
        raw["pipeline"][1]["on_false"] = []
    with pytest.raises(ConfigurationError):
        GovernSpec.from_dict(raw)


@pytest.mark.parametrize("route", ["direct", "dependency", "remaining"])
def test_required_dataset_outputs_rejected_before_component_construction(route):
    raw = raw_recipe()
    trigger = raw["pipeline"][1]
    trigger["on_false"] = "skip_stage" if route != "remaining" else "skip_remaining"
    if route == "direct":
        trigger.pop("example_tag")
        trigger["example_dataset_output"] = {}
    else:
        output = {"example_dataset_output": {}}
        if route == "dependency":
            output["requires"] = ["pipeline.1.example_tag"]
        raw["pipeline"].append(output)
    spec = GovernSpec.from_dict(raw)
    with pytest.raises(ConfigurationError, match="output_key=.*path="):
        spec.bind(create_builtin_registry())


def test_bad_value_is_not_missing_and_missing_dependency_is_contract_error():
    task = scored_task([0.5])
    object.__setattr__(task.episodes[0].scores[0], "value", float("nan"))
    b = Probe()
    b.execution_rule = StageExecutionRule(("A",), condition())
    with pytest.raises(ContractError, match="finite"):
        b.process_task(task)
    with pytest.raises(ContractError, match="successful outcome"):
        b.process_task(make_episode_task())


def test_derivation_results_survive_later_partial_skip_and_all_skipped_tasks():
    task = scored_task([0.05, 0.5])
    for episode in task.episodes:
        episode.ref = replace(episode.ref, frame_count=3)
    producer = ExampleDerivationOperator(label_en="before")
    original = producer.process_task(task)
    b = ExampleDerivationOperator(label_en="after")
    b.name = "B"
    b.producer = replace(b.producer, name="B")
    b.execution_rule = StageExecutionRule(("A",), condition(), "skip_stage")
    result = b.process_task(original)
    assert result.task_id == original.task_id
    assert len(result.derivations) == 3
    assert result.derivations[:2] == original.derivations
    c = Probe("C")
    c.execution_rule = StageExecutionRule(("B",))
    c.process_task(result)
    assert len(c.calls) == 1
    all_skipped = scored_task([0.05, 0.1])
    b.execution_rule = StageExecutionRule(("A",), condition())
    assert b.process_task(all_skipped).task_id == all_skipped.task_id


def test_exclusive_boundary_and_upstream_skip_are_episode_scoped():
    task = scored_task([0.2, 0.5, 1.0])
    b = Probe()
    b.execution_rule = StageExecutionRule(
        ("A",), condition(include_min=False, include_max=False), "skip_stage"
    )
    b.process_task(task)
    assert b.calls == [task.episodes[1].episode_uid]


def test_multi_pass_accepts_rules_and_full_stage_scope_cannot_cross_govern():
    raw = raw_recipe()
    raw["pipeline"].append(
        {
            "converge": {
                "op": "dedup",
                "provider": {"type": "inline_evidence", "fields": {"score": "score"}},
            }
        }
    )
    assert GovernSpec.from_dict(raw).has_conditional_execution
    raw = raw_recipe()
    raw["pipeline"][1]["when"]["field"]["stage"] = "govern.other/pipeline.0.example_tag"
    spec = GovernSpec.from_dict(raw)
    with pytest.raises(ConfigurationError, match="current Govern"):
        replace(spec, module_address="govern.current")


def test_adapter_exposes_distinct_skip_outcomes_without_losing_coverage():
    task = scored_task([0.05, 0.5])
    b = Probe()
    b.execution_rule = StageExecutionRule(("A",), condition(), "skip_stage")
    result = StageAdapter(b).process_batch((task,))
    assert result.metrics.input_count == result.metrics.output_count == 2
    assert result.metrics.skipped_count == 1
    assert dict(result.metrics.outcome_counts) == {"condition_not_met": 1, "success": 1}
    c = Probe("C")
    c.execution_rule = StageExecutionRule(("B",))
    result = StageAdapter(c).process_batch(result.outputs)
    assert dict(result.metrics.outcome_counts) == {"upstream_skipped": 1, "success": 1}


def test_retry_starts_from_clean_input_including_conditional_decisions():
    class RetryProbe(Probe):
        def process_episode(self, episode):
            super().process_episode(episode)
            if len(self.calls) == 1:
                raise TimeoutError("first attempt")

    task = scored_task([0.05, 0.5])
    b = RetryProbe()
    b.execution_rule = StageExecutionRule(("A",), condition(), "skip_stage")
    result = StageAdapter(
        b, failure_policy=FailurePolicy(max_attempts=2), sleep=lambda _: None
    ).process_batch((task,))
    assert not result.failures
    assert len(b.calls) == 2
    assert all(len(e.governance) == 1 for e in task.episodes)
    assert all(len(e.governance) == 2 for e in result.outputs[0].episodes)
