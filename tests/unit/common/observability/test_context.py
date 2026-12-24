from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from recipe.common.core.errors import FailureAction, FailureCategory
from recipe.common.observability.common.context import CorrelationContext, FailureIdentity


def test_correlation_context_round_trip_with_all_fields() -> None:
    context = CorrelationContext(
        run_id="run-1",
        stage_name="quality",
        segment_name="pass-1",
        task_id="task-7",
        attempt=2,
        flow_generation=0,
        node_id="node-a",
        worker_id="worker-a",
        actor_id="actor-a",
    )

    assert CorrelationContext.from_dict(context.to_dict()) == context


def test_correlation_context_allows_run_only_context() -> None:
    context = CorrelationContext(run_id="run-1")

    assert CorrelationContext.from_dict(context.to_dict()) == context


@pytest.mark.parametrize("run_id", ["", " "])
def test_correlation_context_rejects_empty_run_id(run_id: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        CorrelationContext(run_id=run_id)


@pytest.mark.parametrize("attempt", [0, -1])
def test_correlation_context_rejects_non_positive_attempt(attempt: int) -> None:
    with pytest.raises(ValueError, match="attempt"):
        CorrelationContext(run_id="run-1", attempt=attempt)


def test_correlation_context_rejects_boolean_attempt() -> None:
    with pytest.raises(TypeError, match="attempt"):
        CorrelationContext(run_id="run-1", attempt=True)


@pytest.mark.parametrize("flow_generation", [-1, True])
def test_correlation_context_rejects_invalid_flow_generation(
    flow_generation: int,
) -> None:
    expected = TypeError if isinstance(flow_generation, bool) else ValueError
    with pytest.raises(expected, match="flow_generation"):
        CorrelationContext(run_id="run-1", flow_generation=flow_generation)


def test_correlation_context_from_dict_rejects_unknown_and_invalid_fields() -> None:
    with pytest.raises(ValueError, match="unknown fields: extra"):
        CorrelationContext.from_dict({"run_id": "run-1", "extra": "value"})
    with pytest.raises(TypeError, match="stage_name"):
        CorrelationContext.from_dict({"run_id": "run-1", "stage_name": 1})


def test_failure_identity_round_trip_uses_core_failure_enums() -> None:
    identity = FailureIdentity(
        failure_category=FailureCategory.TRANSIENT_IO,
        error_type="TimeoutError",
        failure_signature="transient_io:quality:timeout",
        failure_action=FailureAction.RETRY,
    )

    assert identity.to_dict() == {
        "failure_category": "transient_io",
        "error_type": "TimeoutError",
        "failure_signature": "transient_io:quality:timeout",
        "failure_action": "retry",
    }
    assert FailureIdentity.from_dict(identity.to_dict()) == identity


@pytest.mark.parametrize("field_name", ["error_type", "failure_signature"])
def test_failure_identity_rejects_empty_strings(field_name: str) -> None:
    values = {
        "failure_category": FailureCategory.UNKNOWN,
        "error_type": "RuntimeError",
        "failure_signature": "unknown:runtime-error",
        "failure_action": FailureAction.TERMINATE,
    }
    values[field_name] = " "

    with pytest.raises(ValueError, match=field_name):
        FailureIdentity(**values)


def test_failure_identity_from_dict_rejects_unknown_enum_values() -> None:
    values = {
        "failure_category": "not-a-category",
        "error_type": "RuntimeError",
        "failure_signature": "unknown:runtime-error",
        "failure_action": "terminate",
    }

    with pytest.raises(ValueError, match="failure_category"):
        FailureIdentity.from_dict(values)

    values["failure_category"] = "unknown"
    values["failure_action"] = "ignore"
    with pytest.raises(ValueError, match="failure_action"):
        FailureIdentity.from_dict(values)


def test_diagnostic_identity_contracts_are_immutable() -> None:
    context = CorrelationContext(run_id="run-1")
    identity = FailureIdentity(
        failure_category=FailureCategory.UNKNOWN,
        error_type="RuntimeError",
        failure_signature="unknown:runtime-error",
        failure_action=FailureAction.TERMINATE,
    )

    with pytest.raises(FrozenInstanceError):
        context.run_id = "run-2"
    with pytest.raises(FrozenInstanceError):
        identity.error_type = "ValueError"
