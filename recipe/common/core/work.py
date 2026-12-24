"""Explicit dependency-owned lifetimes for one physical invocation."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WorkContext:
    run_id: str
    work_id: str
    submit_cleanup: Callable[[Any, int], str]

    def __post_init__(self) -> None:
        for value in (self.run_id, self.work_id):
            if not value or value in {".", ".."} or any(c in value for c in "/\\\x00"):
                raise ValueError("Work identity must be a safe path component")


@contextmanager
def stage_work_scope(
    stages: Iterable[Any], *, run_id: str | None, submit_cleanup: Callable[[Any, int], str]
) -> Iterator[None]:
    context = WorkContext(run_id or "untracked", uuid.uuid4().hex, submit_cleanup)
    seen: set[int] = set()
    with ExitStack() as stack:
        for stage in stages:
            for factory in getattr(stage, "work_scope_factories", ()):
                owner = getattr(factory, "__self__", factory)
                if id(owner) not in seen:
                    seen.add(id(owner))
                    stack.enter_context(factory(context))
        yield
