"""Attempt-local dynamic input and immutable per-Task backend context."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from recipe.common.core.errors import ContractError
from recipe.common.core.stage import Stage


@dataclass(frozen=True, slots=True)
class SourceAdmissionWindow:
    """A current execution-capacity and shared-byte snapshot, never a Task history."""

    revision: int
    task_credits: int
    byte_credits: int
    active_tasks: int = 0
    pending_tasks: int = 0
    resident_actors: int = 0

    def __post_init__(self) -> None:
        values = (
            self.revision,
            self.task_credits,
            self.byte_credits,
            self.active_tasks,
            self.pending_tasks,
            self.resident_actors,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values
        ):
            raise ContractError("source admission facts must be nonnegative integers")

    @property
    def has_actor_residency(self) -> bool:
        return self.resident_actors > 0


class PreparedStageView(Protocol):
    """A small immutable preparation view, independent of the shared Stage instance."""

    @property
    def stage_name(self) -> str: ...

    def bind(self, stage: Stage[Any, Any]) -> Stage[Any, Any]: ...


@dataclass(frozen=True, slots=True)
class BackendTaskContext:
    dataset_id: str
    binding_digest: str
    generation: str
    lease_id: str
    stage_views: tuple[PreparedStageView, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (self.dataset_id, self.binding_digest, self.generation, self.lease_id)
        ):
            raise ContractError("dynamic Task context requires non-empty identity strings")
        if len(self.binding_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.binding_digest
        ):
            raise ContractError("dynamic Task binding digest is invalid")
        if not isinstance(self.stage_views, tuple):
            raise ContractError("dynamic Task Stage views must be an immutable tuple")
        names = tuple(view.stage_name for view in self.stage_views)
        if any(not isinstance(name, str) or not name for name in names) or len(names) != len(
            set(names)
        ):
            raise ContractError("dynamic Task Stage view identities are invalid or duplicated")


@dataclass(frozen=True, slots=True)
class BackendTaskEnvelope:
    item: object
    context: BackendTaskContext

    def __post_init__(self) -> None:
        if not isinstance(self.context, BackendTaskContext) or isinstance(
            self.item, BackendTaskEnvelope
        ):
            raise ContractError("invalid dynamic Task backend envelope")


@dataclass(frozen=True, slots=True)
class DynamicDatasetSealed:
    dataset_id: str
    binding_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id:
            raise ContractError("dynamic Dataset seal requires a Dataset identity")
        if (
            not isinstance(self.binding_digest, str)
            or len(self.binding_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.binding_digest)
        ):
            raise ContractError("dynamic Dataset seal binding digest is invalid")


class DynamicWait:
    """No immediately available input; future input remains possible."""


class GenerationSealed:
    """No more input in this physical generation; independent producers may remain."""


WAIT = DynamicWait()
GENERATION_SEALED = GenerationSealed()


@dataclass(frozen=True, slots=True)
class DeferredTaskPayload:
    """One unsubmitted lookahead remains in Driver scratch across graph generations."""

    task_id: str
    context: BackendTaskContext
    rows: int
    payload_bytes: int
    _load: Callable[[], BackendTaskEnvelope]
    _cleanup: Callable[[], None]

    def load(self) -> BackendTaskEnvelope:
        envelope = self._load()
        if envelope.context != self.context:
            raise ContractError("deferred Task context differs from its scratch reference")
        return envelope

    def close(self) -> None:
        self._cleanup()


class DynamicTaskSource(Protocol):
    def poll(
        self,
    ) -> BackendTaskEnvelope | DynamicDatasetSealed | DynamicWait | GenerationSealed: ...

    def poll_control(self) -> DynamicDatasetSealed | DynamicWait | GenerationSealed: ...

    def defer_unsubmitted(self, payload: DeferredTaskPayload) -> None: ...

    def set_waker(self, callback: Callable[[], None] | None) -> None: ...
