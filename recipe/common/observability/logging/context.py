"""Process-local binding of operational logging identities."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from recipe.common.observability.common.context import CorrelationContext, FailureIdentity

_CORRELATION_CONTEXT: ContextVar[CorrelationContext | None] = ContextVar(
    "recipe_correlation_context",
    default=None,
)
_FAILURE_IDENTITY: ContextVar[FailureIdentity | None] = ContextVar(
    "recipe_failure_identity",
    default=None,
)


class OperationalContextFilter(logging.Filter):
    """Attach currently bound identities without overwriting explicit extras."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_context"):
            record.correlation_context = _CORRELATION_CONTEXT.get()
        if not hasattr(record, "failure_identity"):
            record.failure_identity = _FAILURE_IDENTITY.get()
        return True


@contextmanager
def bind_log_context(
    correlation: CorrelationContext,
    *,
    failure: FailureIdentity | None = None,
) -> Iterator[None]:
    """Bind full logging identities for one explicit execution scope."""

    if not isinstance(correlation, CorrelationContext):
        raise TypeError("correlation must be a CorrelationContext")
    if failure is not None and not isinstance(failure, FailureIdentity):
        raise TypeError("failure must be a FailureIdentity or null")
    correlation_token = _CORRELATION_CONTEXT.set(correlation)
    failure_token = _FAILURE_IDENTITY.set(failure)
    try:
        yield
    finally:
        _FAILURE_IDENTITY.reset(failure_token)
        _CORRELATION_CONTEXT.reset(correlation_token)


def current_correlation_context() -> CorrelationContext | None:
    """Return the identity bound to the current context without side effects."""

    return _CORRELATION_CONTEXT.get()


def current_failure_identity() -> FailureIdentity | None:
    """Return the failure identity bound to the current context."""

    return _FAILURE_IDENTITY.get()
