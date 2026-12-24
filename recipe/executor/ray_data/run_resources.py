"""Temporary, serial Run-wide resource admission for normal and helper calls.

The ledger supplements Ray scheduling. It accounts for authorizations that Ray
has not seen yet, and never treats cancellation of a submitted call as proof of
resource release. It is deliberately not a durable Task or Episode ledger.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from itertools import islice
from time import monotonic, time
from typing import Any
from uuid import uuid4

from recipe.common.core.errors import ConfigurationError

ResourceVector = dict[str, float]
ScopeKey = tuple[str, str, str]
GroupKey = tuple[str, str]
_NORMAL_KINDS = frozenset({"task", "actor_call", "drain", "resident"})
_KINDS = _NORMAL_KINDS | {"helper"}
_EPSILON = 1e-8
# Ray's Actor wire field is int32. This removes its default 1000 suspended-
# coroutine ceiling; it is not a scheduling quota. Real watches remain bounded
# by active resource/Driver-budget scopes, with one underlying Future per graph.
_ASYNC_ACTOR_WIRE_CONCURRENCY = (1 << 31) - 1


@dataclass(frozen=True, slots=True)
class RunResourceScope:
    """Backend-only identity; the Actor handle is not sent back to its owner."""

    broker: Any
    phase: str
    generation: str
    group: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"phase": self.phase, "generation": self.generation, "group": self.group}

    def for_group(self, group: str) -> RunResourceScope:
        return replace(self, group=group)

    def for_generation(self, generation: str) -> RunResourceScope:
        return replace(self, generation=generation)

    def with_phase(self, phase: str, generation: str = "0") -> RunResourceScope:
        return replace(self, phase=phase, generation=generation, group="")


def normalize_resources(resources: Mapping[str, Any]) -> ResourceVector:
    """Accept resolved Ray remote kwargs or a canonical resource vector.

    An empty vector really means zero resources (Actor calls). Callers must
    resolve Ray's implicit default CPU before registering normal tasks.
    """

    if any(key in resources for key in ("num_cpus", "num_gpus", "resources")):
        values = dict(resources.get("resources", {}))
        for source, target in (("num_cpus", "CPU"), ("num_gpus", "GPU"), ("memory", "memory")):
            if source in resources:
                if target in values:
                    raise ConfigurationError(f"duplicate resource {target}")
                values[target] = resources[source]
    else:
        values = dict(resources)
    result: ResourceVector = {}
    for name, amount in values.items():
        if (
            not isinstance(name, str)
            or not name
            or isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ConfigurationError(f"invalid resource {name!r}: {amount!r}")
        if amount:
            result[name] = float(amount)
    return result


@dataclass(frozen=True)
class _Group:
    cap: int
    resources: ResourceVector
    actor_min: int
    actor_max: int
    role: str


@dataclass(frozen=True)
class _RuntimeGroup:
    group: _Group
    flow_generation: int


@dataclass(frozen=True)
class _Request:
    scope: ScopeKey
    work_key: str
    kind: str
    resources: ResourceVector
    node_hint: str | None
    slot_units: int
    minimum: bool = field(default=False, compare=False)
    cohort: str | None = field(default=None, compare=False)


@dataclass
class _Grant:
    token: str
    request: _Request
    node_id: str
    state: str = "granted"

    def as_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "node_id": self.node_id,
            "kind": self.request.kind,
            "resources": dict(self.request.resources),
            "state": self.state,
            "phase": self.request.scope[0],
            "generation": self.request.scope[1],
            "group": self.request.scope[2],
            "slot_units": self.request.slot_units,
            "work_key": self.request.work_key,
            "minimum": self.request.minimum,
        }


@dataclass
class _ProgressWatch:
    future: asyncio.Future[None]
    clients: int = 0


class RunResourceBroker:
    """Pure serial core, also hosted by the zero-CPU temporary Ray Actor."""

    def __init__(
        self,
        capacities: Mapping[str, Mapping[str, Any]],
        available_provider: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None,
        *,
        max_inflight: int | None = None,
        history_limit: int = 256,
        max_active_generations: int | None = None,
    ) -> None:
        if not capacities:
            raise ConfigurationError("Run admission requires at least one live resource node")
        if (max_inflight is not None and max_inflight <= 0) or history_limit <= 0:
            raise ConfigurationError("Run resource ledger limits must be positive")
        if max_active_generations is not None and max_active_generations <= 0:
            raise ConfigurationError("max_active_generations must be positive")
        self.capacities = {node: normalize_resources(values) for node, values in capacities.items()}
        self._available_provider = available_provider or (lambda: self.capacities)
        self._max_inflight = max_inflight
        self._history_limit = history_limit
        self._max_active_generations = max_active_generations
        self._ledger_waits = 0
        self._generation_waits = 0
        self._groups: dict[GroupKey, _Group] = {}
        self._runtime: dict[ScopeKey, _RuntimeGroup] = {}
        self._runtime_latest: dict[GroupKey, _RuntimeGroup] = {}
        self._grants: dict[str, _Grant] = {}
        self._work: dict[tuple[ScopeKey, str], str] = {}
        self._pending: dict[tuple[ScopeKey, str], _Request] = {}
        self._history: OrderedDict[str, str] = OrderedDict()
        self._pressure: dict[str, dict[str, Any]] = {}
        self._retired_phases: set[str] = set()
        self._active_scopes: set[tuple[str, str]] = set()
        self._watermarks: dict[str, int] = {}
        self._scope_groups: dict[tuple[str, str], set[str]] = {}
        self._activity: dict[ScopeKey, dict[str, Any]] = {}
        self._helper_preparation: set[ScopeKey] = set()
        self._progress_revision = 0
        self._scope_revisions: dict[tuple[str, str], int] = {}
        self._progress_waiters: dict[tuple[str, str], _ProgressWatch] = {}
        self._counters = dict.fromkeys(
            (
                "grants_issued",
                "grants_started",
                "grants_confirmed",
                "grants_revoked",
                "grants_revoking",
                "helper_grants_issued",
                "helper_grants_started",
                "peak_active_grants",
                "peak_pending_requests",
                "resource_waits",
                "helper_waits",
                "helper_preparations",
                "minimum_rotations",
            ),
            0,
        )
        self._issued_by_phase_kind: dict[str, int] = {}
        self._helper_placement_cursor = 0
        self._placement_cursor = 0

    def progress(self, scope: Mapping[str, str]) -> dict[str, int | bool]:
        """Read a small control revision without consulting resources or payloads."""

        key = _scope_key(scope, allow_empty_group=True)[:2]
        return {
            "revision": self._scope_revisions.get(key, self._progress_revision),
            "closed": key not in self._active_scopes,
        }

    async def wait_progress(
        self, scope: Mapping[str, str], observed_revision: int
    ) -> dict[str, int | bool]:
        """Atomically arm one graph watch on the serial async Actor event loop."""

        if type(observed_revision) is not int or observed_revision < 0:
            raise ConfigurationError("observed progress revision must be a nonnegative integer")
        key = _scope_key(scope, allow_empty_group=True)[:2]
        current = self.progress(scope)
        if observed_revision > current["revision"]:
            raise ConfigurationError("observed progress revision is ahead of the broker")
        if current["closed"] or current["revision"] != observed_revision:
            return current
        watch = self._progress_waiters.get(key)
        if watch is None or watch.future.done():
            watch = _ProgressWatch(asyncio.get_running_loop().create_future())
            self._progress_waiters[key] = watch
        watch.clients += 1
        try:
            # No await separates the initial check, registration and recheck.
            # The second check also covers progress observed before RPC arrival.
            current = self.progress(scope)
            if current["closed"] or current["revision"] != observed_revision:
                return current
            # Candidate-to-active control can briefly share a graph watch. A
            # cancelled old RPC must not cancel its successor's notification.
            await asyncio.shield(watch.future)
            return self.progress(scope)
        finally:
            watch.clients -= 1
            if watch.clients == 0 and self._progress_waiters.get(key) is watch:
                del self._progress_waiters[key]
                if not watch.future.done():
                    watch.future.cancel()

    def notify_progress(self, scope: Mapping[str, str]) -> int:
        """Notify one graph after its caller changes Ready, queue, credit or control state."""

        key = _scope_key(scope, allow_empty_group=True)[:2]
        if key not in self._active_scopes:
            return self._progress_revision
        self._advance_progress((key,))
        return self._scope_revisions[key]

    def _advance_progress(self, keys: tuple[tuple[str, str], ...] | None = None) -> None:
        self._progress_revision += 1
        selected = tuple(self._active_scopes) if keys is None else keys
        for key in selected:
            if key in self._active_scopes:
                self._scope_revisions[key] = self._progress_revision
            watch = self._progress_waiters.get(key)
            if watch is not None and not watch.future.done():
                watch.future.set_result(None)

    def register_group(
        self,
        scope: Mapping[str, str],
        cap: int,
        resources: Mapping[str, Any],
        actor_min: int = 0,
        actor_max: int = 0,
        role: str = "normal",
    ) -> bool:
        key = _scope_key(scope)
        if key[0] in self._retired_phases:
            raise ConfigurationError("retired resource phase cannot reopen")
        if cap <= 0 or actor_min < 0 or actor_max < actor_min or role not in {"normal", "drain"}:
            raise ConfigurationError("invalid Run resource group limits or role")
        group = _Group(cap, normalize_resources(resources), actor_min, actor_max, role)
        previous = self._groups.get(_group_key(key))
        if previous is not None and previous != group:
            raise ConfigurationError(f"Run resource group changed across generations: {key[::2]}")
        new_scope = key[:2] not in self._active_scopes
        if new_scope:
            generation = _generation_number(key)
            if generation <= self._watermarks.get(key[0], -1):
                raise ConfigurationError("closed or stale resource generation cannot reopen")
            self._groups[_group_key(key)] = group
            if len(self._active_scopes) >= self._generation_limit():
                self._generation_waits += 1
                if previous is None:
                    self._advance_progress()
                return False
            self._active_scopes.add(key[:2])
            self._scope_revisions[key[:2]] = self._progress_revision
            self._watermarks[key[0]] = generation
        self._groups[_group_key(key)] = group
        if role == "normal":
            self._scope_groups.setdefault(key[:2], set()).add(key[2])
        if new_scope or previous is None:
            self._advance_progress()
        return True

    def preflight(self) -> None:
        """Prove all Actor minima can coexist with each required drain/task step."""

        if self._resident_placement((), static=True) is None:
            raise ConfigurationError(
                "Run Actor minimum cohorts and normal/drain resources cannot be proven to coexist "
                "per node; "
                "long-lived Stage2 admission is unsafe for this deployment"
            )

    def validate_groups(self, declarations: tuple[dict[str, Any], ...]) -> None:
        """Check an independently scheduled pipeline without reserving future minima."""

        candidate = RunResourceBroker(self.capacities)
        for declaration in declarations:
            candidate.register_group(**declaration)
        candidate.preflight()

    def retire_phase(self, phase: str) -> None:
        """Fence a completed phase only after every resource owner confirmed release."""

        pressure = self._pressure.get(phase, {})
        if not pressure.get("producer_done") or pressure.get("normal_demand", 0):
            raise ConfigurationError("resource phase producer is not finished")
        if any(grant.request.scope[0] == phase for grant in self._grants.values()) or any(
            request.scope[0] == phase for request in self._pending.values()
        ):
            raise ConfigurationError("resource phase still has unconfirmed grants or pending work")
        self._retired_phases.add(phase)
        for active_phase, generation in tuple(self._active_scopes):
            if active_phase == phase:
                self.close_scope({"phase": phase, "generation": generation, "group": ""})
        self._advance_progress()

    def update_group_runtime(
        self,
        scope: Mapping[str, str],
        cap: int,
        actor_min: int,
        actor_max: int,
        flow_generation: int,
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Apply adaptive limits without changing the immutable declaration.

        OOM epochs belong to the logical group, not to a physical graph. A new
        graph cannot reset a safer epoch or receive its old concurrency again.
        """

        key = _scope_key(scope)
        baseline = self._get_group(key, baseline=True)
        if self._is_closed(key):
            return None
        if (
            cap <= 0
            or cap > baseline.cap
            or actor_min < 0
            or actor_max < actor_min
            or actor_max > baseline.actor_max
            or flow_generation < 0
        ):
            raise ConfigurationError("invalid adaptive Run resource group limits")
        resolved = normalize_resources(baseline.resources if resources is None else resources)
        actual = _Group(cap, resolved, actor_min, actor_max, baseline.role)
        prior_runtime = self._runtime.get(key)
        previous = self._runtime_latest.get(_group_key(key))
        if previous is None or flow_generation >= previous.flow_generation:
            if previous is not None:
                actual_latest = replace(
                    actual,
                    cap=min(cap, previous.group.cap),
                    actor_min=min(actor_min, previous.group.actor_min),
                    actor_max=min(actor_max, previous.group.actor_max),
                )
            else:
                actual_latest = actual
            self._runtime_latest[_group_key(key)] = _RuntimeGroup(actual_latest, flow_generation)
        self._runtime[key] = _RuntimeGroup(actual, flow_generation)
        if self._resident_placement((), static=True, effective_static=True) is None:
            raise ConfigurationError(
                "adaptive Actor minima and normal/drain resources cannot be proven to coexist"
            )
        # A lowered minimum changes labels, never the life of an Actor/call.
        for identity in {
            grant.request.scope
            for grant in self._grants.values()
            if _group_key(grant.request.scope) == _group_key(key)
        }:
            minimums = [
                grant
                for grant in self._grants.values()
                if grant.request.scope == identity and grant.request.minimum
            ]
            limit = self._get_group(identity).actor_min
            for grant in minimums[limit:]:
                grant.request = replace(grant.request, minimum=False)
        effective = self._get_group(key)
        latest = self._runtime_latest[_group_key(key)]
        if prior_runtime != self._runtime[key] or previous != latest:
            self._advance_progress()
        return {
            "cap": effective.cap,
            "actor_min": effective.actor_min,
            "actor_max": effective.actor_max,
            "flow_generation": latest.flow_generation,
            "resources": dict(
                latest.group.resources
                if flow_generation < latest.flow_generation
                else effective.resources
            ),
        }

    def request(
        self,
        scope: Mapping[str, str],
        work_key: str,
        kind: str,
        resources: Mapping[str, Any] | None = None,
        node_hint: str | None = None,
        slot_units: int = 1,
    ) -> dict[str, Any] | None:
        request = self._make_request(scope, work_key, kind, resources, node_hint, slot_units)
        if self._is_closed(request.scope):
            return None
        existing = self._existing(request)
        if existing is not None:
            return existing.as_dict() if existing.state != "revoking" else None
        resident_count = self._scope_minimums(request.scope)
        if kind == "resident" and resident_count + 1 < self._get_group(request.scope).actor_min:
            raise ConfigurationError("minimum Actors must be admitted with request_actor_cohort")
        if kind == "resident":
            self.preflight()
        if kind in _NORMAL_KINDS:
            self._revoke_unstarted_helpers()
        if not self._remember_pending(request):
            return None
        node = self._eligible_node(request)
        if node is None:
            self._counters["resource_waits"] += 1
            if kind == "helper":
                self._counters["helper_waits"] += 1
            return None
        return self._issue(request, node).as_dict()

    def retarget_request(
        self,
        scope: Mapping[str, str],
        work_key: str,
        kind: str,
        resources: Mapping[str, Any] | None = None,
        node_hint: str | None = None,
        slot_units: int = 1,
    ) -> dict[str, Any] | None:
        """Rebind ungranted work without withdrawing its queue position."""

        request = self._make_request(scope, work_key, kind, resources, node_hint, slot_units)
        if kind not in {"task", "actor_call", "drain"}:
            raise ConfigurationError("only pending Task or Actor calls can be retargeted")
        if self._is_closed(request.scope):
            return None
        identity = request.scope, request.work_key
        previous = self._pending.get(identity)
        if previous is not None and previous != request:
            if replace(previous, node_hint=request.node_hint) != request:
                raise ConfigurationError("retargeting changed pending resource requirements")
            was_eligible = self._eligible_node(previous) is not None
            self._pending[identity] = request
            # Pure rebinding under resource pressure cannot wake other graphs
            # into another rebinding loop. A fitting old request may have been
            # blocking them; a newly granted request notifies from _issue.
            if was_eligible:
                self._advance_progress()
        return self.request(scope, work_key, kind, resources, node_hint, slot_units)

    def request_actor_cohort(
        self,
        scope: Mapping[str, str],
        work_key: str,
        count: int | None = None,
        node_hint: str | None = None,
    ) -> list[dict[str, Any]] | None:
        key = _scope_key(scope)
        group = self._get_group(key)
        if self._is_closed(key):
            return None
        count = group.actor_min if count is None else count
        if count <= 0 or count + self._scope_minimums(key) < group.actor_min:
            raise ConfigurationError("Actor cohort must contain the complete minimum pool")
        self.preflight()
        deficit = max(0, group.actor_min - self._scope_minimums(key))
        requests = [
            replace(
                self._make_request(scope, f"{work_key}/{index}", "resident", None, node_hint, 0),
                minimum=index < deficit,
                cohort=work_key,
            )
            for index in range(count)
        ]
        existing = [self._existing(request) for request in requests]
        if all(grant is not None for grant in existing):
            return [grant.as_dict() for grant in existing if grant is not None]
        if any(grant is not None for grant in existing):
            raise ConfigurationError("partially released Actor cohort cannot be reacquired")
        self._revoke_unstarted_helpers()
        missing = sum(
            (request.scope, request.work_key) not in self._pending for request in requests
        )
        if len(self._pending) + len(self._grants) + missing > self._inflight_limit():
            self._ledger_waits += 1
            return None
        for request in requests:
            self._remember_pending(request)
        if self._higher_priority_pending(requests[0]):
            self._counters["resource_waits"] += 1
            return None
        used_residents = sum(
            grant.request.kind == "resident" and _group_key(grant.request.scope) == _group_key(key)
            for grant in self._grants.values()
        )
        if used_residents + count > group.actor_max:
            self._counters["resource_waits"] += 1
            return None
        free = self._free_resources()
        placements = self._place_requests(
            requests,
            free,
            accept=lambda candidate: (
                self._resident_placement(candidate) is not None
                and self._resident_placement(candidate, minimum_only=True) is not None
            ),
        )
        if placements is None:
            self._counters["resource_waits"] += 1
            return None
        return [self._issue(request, node).as_dict() for request, node in placements]

    def submitted(self, token: str) -> bool:
        grant = self._grants.get(token)
        if grant is None or grant.state == "revoking":
            return False
        if grant.state == "granted":
            grant.state = "submitted"
            self._advance_progress()
        return True

    def started(self, token: str) -> bool:
        grant = self._grants.get(token)
        if grant is None or grant.state == "revoking":
            return False
        if grant.state != "started":
            self._counters["grants_started"] += 1
            if grant.request.kind == "helper":
                self._counters["helper_grants_started"] += 1
            grant.state = "started"
            self._advance_progress()
        return True

    def release(self, token: str, confirmed: bool = False) -> bool:
        grant = self._grants.get(token)
        if grant is None:
            return True
        if grant.state != "granted" and not confirmed:
            return False
        if confirmed:
            self._counters["grants_confirmed"] += 1
        self._remove(grant, "terminal")
        return True

    def confirm_terminal(self, token: str) -> bool:
        """Caller has observed ObjectRef terminal or Actor DEAD, not just cancel()."""

        return self.release(token, confirmed=True)

    def cancel_unstarted(self, token: str) -> bool:
        grant = self._grants.get(token)
        if grant is None:
            return True
        if grant.state == "granted":
            self._counters["grants_revoked"] += 1
            self._remove(grant, "revoked")
            return True
        if grant.state == "submitted":
            self._counters["grants_revoking"] += 1
            grant.state = "revoking"
            self._advance_progress()
        return False

    def grant_state(self, token: str) -> str | None:
        grant = self._grants.get(token)
        return grant.state if grant is not None else self._history.get(token)

    def cancel_request(self, scope: Mapping[str, str], work_key: str) -> None:
        key = _scope_key(scope)
        identity = (key, work_key)
        removed = self._pending.pop(identity, None) is not None
        for member, request in list(self._pending.items()):
            if request.scope == key and request.cohort == work_key:
                del self._pending[member]
                removed = True
        if removed:
            self._advance_progress()
        token = self._work.get(identity)
        if token is not None:
            self.cancel_unstarted(token)

    def close_scope(self, scope: Mapping[str, str]) -> dict[str, Any]:
        key = _scope_key(scope, allow_empty_group=True)
        was_active = key[:2] in self._active_scopes
        prior_watermark = self._watermarks.get(key[0], -1)
        self._active_scopes.discard(key[:2])
        self._watermarks[key[0]] = max(self._watermarks.get(key[0], -1), _generation_number(key))
        if was_active or self._watermarks[key[0]] != prior_watermark:
            self._advance_progress((*self._active_scopes, key[:2]))
        self._scope_revisions.pop(key[:2], None)
        watch = self._progress_waiters.pop(key[:2], None)
        if watch is not None and not watch.future.done():
            watch.future.set_result(None)
        self._scope_groups.pop(key[:2], None)
        self._runtime = {
            item: value for item, value in self._runtime.items() if item[:2] != key[:2]
        }
        self._helper_preparation = {
            item for item in self._helper_preparation if item[:2] != key[:2]
        }
        for activity_key in list(self._activity):
            if activity_key[:2] == key[:2]:
                del self._activity[activity_key]
        for identity in list(self._pending):
            if identity[0][:2] == key[:2]:
                del self._pending[identity]
        for token, grant in list(self._grants.items()):
            if grant.request.scope[:2] == key[:2]:
                self.cancel_unstarted(token)
        return self.scope_status(scope)

    def report_group_activity(
        self,
        scope: Mapping[str, str],
        partial: bool,
        active: int,
        observer_sequence: int | None = None,
    ) -> None:
        """Backend observer heartbeat; plain bounded graph state, never payloads."""

        key = _scope_key(scope)
        self._get_group(key)
        if self._is_closed(key):
            return
        if not isinstance(partial, bool) or isinstance(active, bool) or active < 0:
            raise ConfigurationError("invalid graph activity observation")
        previous = self._activity.get(key)
        sequence = previous["sequence"] + 1 if previous else 1
        if observer_sequence is not None:
            if previous is not None and observer_sequence <= previous["sequence"]:
                return
            sequence = observer_sequence
        self._activity[key] = {
            "partial": partial,
            "active": active,
            "sequence": sequence,
            "observed_at": monotonic(),
        }
        if previous is None or previous["partial"] != partial or previous["active"] != active:
            self._advance_progress((key[:2],))

    def graph_activity(self, scope: Mapping[str, str]) -> dict[str, Any]:
        key = _scope_key(scope, allow_empty_group=True)
        expected = self._scope_groups.get(key[:2], set())
        observations = {
            group: self._activity[(key[0], key[1], group)]
            for group in expected
            if (key[0], key[1], group) in self._activity
        }
        observed_at = min((item["observed_at"] for item in observations.values()), default=None)
        return {
            "partial": any(item["partial"] for item in observations.values()),
            "active": sum(item["active"] for item in observations.values()),
            "progress_revision": self.progress(scope)["revision"],
            "complete": bool(expected) and len(observations) == len(expected),
            "observed_at": observed_at,
            "age_seconds": monotonic() - observed_at if observed_at is not None else None,
            "sequence": sum(item["sequence"] for item in observations.values()),
            "groups": {group: dict(item) for group, item in observations.items()},
        }

    def set_phase_pressure(
        self,
        phase: str,
        backlog: bool | None = None,
        storage_pressure: bool | None = None,
        normal_demand: int | None = None,
        producer_done: bool | None = None,
    ) -> None:
        if phase not in {"stage1", "stage2"}:
            raise ConfigurationError("Run resource phase must be stage1 or stage2")
        if normal_demand is not None and normal_demand < 0:
            raise ConfigurationError("normal_demand cannot be negative")
        if phase in self._retired_phases and (normal_demand or backlog or storage_pressure):
            raise ConfigurationError("retired resource phase cannot accept new demand")
        state = self._pressure.setdefault(
            phase,
            {
                "backlog": False,
                "storage_pressure": False,
                "normal_demand": 0,
                "producer_done": False,
            },
        )
        previous_state = dict(state)
        for name, value in (("backlog", backlog), ("storage_pressure", storage_pressure)):
            if value is not None:
                state[name] = value
        if normal_demand is not None:
            state["normal_demand"] = normal_demand
        state["producer_done"] = state["producer_done"] or producer_done is True
        if normal_demand:
            self._revoke_unstarted_helpers()
        if previous_state != state:
            self._advance_progress()

    def helper_spare(self, scope: Mapping[str, str]) -> bool:
        request = self._make_request(scope, "probe", "helper", None, None, 1)
        return not self._is_closed(request.scope) and self._eligible_node(request) is not None

    def prepare_helper(self, scope: Mapping[str, str]) -> bool:
        """A real tail candidate may release idle extras before asking for a grant."""

        request = self._make_request(scope, "helper-preparation", "helper", None, None, 1)
        group = self._get_group(request.scope)
        used = sum(
            grant.request.slot_units
            for grant in self._grants.values()
            if _group_key(grant.request.scope) == _group_key(request.scope)
        )
        if (
            self._is_closed(request.scope)
            or not self._helper_allowed(request)
            or used >= group.cap
            or self._scope_minimums(request.scope) < group.actor_min
        ):
            if request.scope in self._helper_preparation:
                self._helper_preparation.remove(request.scope)
                self._advance_progress()
            return False
        if request.scope not in self._helper_preparation:
            self._counters["helper_preparations"] += 1
            self._helper_preparation.add(request.scope)
            self._advance_progress()
        return self.helper_spare(scope)

    def clear_helper_preparation(self, scope: Mapping[str, str]) -> None:
        key = _scope_key(scope, allow_empty_group=True)
        previous = len(self._helper_preparation)
        self._helper_preparation = {
            item
            for item in self._helper_preparation
            if item[:2] != key[:2] or (key[2] and item[2] != key[2])
        }
        if len(self._helper_preparation) != previous:
            self._advance_progress()

    def rotate_minimum(
        self, scope: Mapping[str, str], old_min_token: str, new_extra_token: str
    ) -> bool:
        """Swap residency roles; backend separately proves which Actor is idle."""

        key = _scope_key(scope)
        old, new = self._grants.get(old_min_token), self._grants.get(new_extra_token)
        if (
            self._is_closed(key)
            or old is None
            or new is None
            or old is new
            or old.request.scope != key
            or new.request.scope != key
            or old.request.kind != "resident"
            or new.request.kind != "resident"
            or not old.request.minimum
            or new.request.minimum
            or old.request.resources != new.request.resources
        ):
            return False
        old.request = replace(old.request, minimum=False)
        new.request = replace(new.request, minimum=True)
        if self._resident_placement((), minimum_only=True) is None:
            old.request = replace(old.request, minimum=True)
            new.request = replace(new.request, minimum=False)
            return False
        self._counters["minimum_rotations"] += 1
        self._advance_progress()
        return True

    def can_admit(
        self,
        scope: Mapping[str, str],
        resources: Mapping[str, Any],
        node_hint: str | None = None,
    ) -> bool:
        request = self._make_request(scope, "probe", "task", resources, node_hint, 1)
        return not self._is_closed(request.scope) and self._eligible_node(request) is not None

    def can_start_generation(self, scope: Mapping[str, str]) -> bool:
        """Probe ledger/topology room for a lightweight scheduling frontier."""

        key = _scope_key(scope, allow_empty_group=True)
        if key[:2] not in self._active_scopes and (
            _generation_number(key) <= self._watermarks.get(key[0], -1)
            or len(self._active_scopes) >= self._generation_limit()
        ):
            return False
        self.preflight()
        actors: list[_Request] = []
        phase_groups = [
            (name, self._get_group((phase, key[1], name)))
            for phase, name in self._groups
            if phase == key[0]
        ]
        if not phase_groups:
            raise ConfigurationError(f"no resource groups registered for phase {key[0]!r}")
        for name, group in phase_groups:
            group_key = (key[0], name)
            held = [
                grant
                for grant in self._grants.values()
                if _group_key(grant.request.scope) == group_key
            ]
            resident_count = sum(grant.request.kind == "resident" for grant in held)
            if resident_count + group.actor_min > group.actor_max and group.actor_min:
                return False
            for index in range(group.actor_min):
                actors.append(
                    _Request(
                        (key[0], key[1], name),
                        str(index),
                        "resident",
                        group.resources,
                        None,
                        0,
                        minimum=True,
                    )
                )
        if not actors:
            # TaskPool graphs need no resident compute. They join actual normal
            # admission queues even while the other phase occupies all CPUs.
            return True
        # Actual cohort grants still require Ray's available-resource snapshot.
        # A lagging snapshot must not strand a candidate outside that scheduler
        # after its last held grant has already been confirmed terminal.
        quota = {node: dict(values) for node, values in self.capacities.items()}
        for grant in self._grants.values():
            _subtract(quota[grant.node_id], grant.request.resources)
        return (
            self._place_requests(
                actors,
                quota,
                accept=lambda candidate: (
                    self._resident_placement(candidate) is not None
                    and self._resident_placement(candidate, minimum_only=True) is not None
                ),
            )
            is not None
        )

    def scope_status(self, scope: Mapping[str, str]) -> dict[str, Any]:
        key = _scope_key(scope, allow_empty_group=True)
        active = [grant for grant in self._grants.values() if grant.request.scope[:2] == key[:2]]
        # A Stage2 graph may relinquish residency, but never kill started calls.
        stage1_waiting = bool(self._pressure.get("stage1", {}).get("normal_demand")) or any(
            request.scope[0] == "stage1" and request.kind in _NORMAL_KINDS
            for request in self._pending.values()
        )
        residency = any(grant.request.kind == "resident" for grant in active)
        other_phase = "stage1" if key[0] == "stage2" else "stage2"
        other_waiting = self._phase_waiting(other_phase)
        scope_groups = [
            name
            for phase, name in self._groups
            if phase == key[0] and (not key[2] or name == key[2])
        ]
        minimum_residents = sum(
            self._scope_minimums((key[0], key[1], name)) for name in scope_groups
        )
        minimum_deficit = sum(
            max(
                0,
                self._get_group((key[0], key[1], name)).actor_min
                - self._scope_minimums((key[0], key[1], name)),
            )
            for name in scope_groups
        )
        extras = [
            grant
            for grant in active
            if grant.request.kind == "resident"
            and not grant.request.minimum
            and (not key[2] or grant.request.scope[2] == key[2])
        ]
        preparing = any(
            item[:2] == key[:2] and (not key[2] or item[2] == key[2])
            for item in self._helper_preparation
        )
        needs_helper_space = preparing and any(
            not self.helper_spare({"phase": item[0], "generation": item[1], "group": item[2]})
            for item in self._helper_preparation
            if item[:2] == key[:2] and (not key[2] or item[2] == key[2])
        )
        retire = other_waiting or minimum_deficit > 0 or needs_helper_space
        over_limit = any(
            sum(
                grant.request.kind == "resident"
                and _group_key(grant.request.scope) == (key[0], name)
                for grant in self._grants.values()
            )
            > self._get_group((key[0], key[1], name)).actor_max
            for name in scope_groups
        )
        retire = retire or over_limit
        return {
            "yield_requested": key[0] == "stage2" and residency and stage1_waiting,
            "normal_pending": sum(
                request.scope[:2] == key[:2] and request.kind in _NORMAL_KINDS
                for request in self._pending.values()
            ),
            "active": len(active),
            "closed": self._is_closed(key),
            "scale_up_allowed": not other_waiting and not preparing and not over_limit,
            "prepare_helper": preparing,
            "retire_idle_residents": len(extras) if retire else 0,
            "retire_idle_tokens": [grant.token for grant in islice(extras, 256)] if retire else [],
            "minimum_residents": minimum_residents,
            "minimum_deficit": minimum_deficit,
            "runtime": None
            if not key[2]
            else {
                "cap": self._get_group(key).cap,
                "actor_min": self._get_group(key).actor_min,
                "actor_max": self._get_group(key).actor_max,
                "flow_generation": (
                    0
                    if _group_key(key) not in self._runtime_latest
                    else self._runtime_latest[_group_key(key)].flow_generation
                ),
            },
            "resident_roles": {
                grant.token: grant.request.minimum
                for grant in active
                if grant.request.kind == "resident"
                and (not key[2] or grant.request.scope[2] == key[2])
            },
        }

    def _phase_waiting(self, phase: str) -> bool:
        pressure = self._pressure.get(phase, {})
        return bool(pressure.get("normal_demand") or pressure.get("backlog")) or any(
            request.scope[0] == phase and request.kind in _NORMAL_KINDS
            for request in self._pending.values()
        )

    def _phase_active(self, phase: str) -> bool:
        if self._phase_waiting(phase):
            return True
        return any(
            grant.request.scope[0] == phase
            and grant.request.kind in _NORMAL_KINDS
            and (
                grant.request.kind != "resident"
                or not self._pressure.get(phase, {}).get("producer_done")
            )
            for grant in self._grants.values()
        )

    def snapshot(self, limit: int = 256) -> dict[str, Any]:
        if not 1 <= limit <= 1024:
            raise ConfigurationError("resource diagnostic limit must be between 1 and 1024")
        free, quota, available, unstarted = self._resource_balances()
        used: dict[str, ResourceVector] = {node: {} for node in self.capacities}
        slots: dict[str, int] = {}
        helpers_by_node: dict[str, int] = dict.fromkeys(self.capacities, 0)
        for grant in self._grants.values():
            _add(used[grant.node_id], grant.request.resources)
            if grant.request.kind == "helper":
                helpers_by_node[grant.node_id] += 1
            group = f"{grant.request.scope[0]}/{grant.request.scope[2]}"
            slots[group] = slots.get(group, 0) + grant.request.slot_units
        pending_reasons = Counter(
            self._pending_reason(request, free, quota, available, unstarted, slots)
            for request in self._pending.values()
        )
        return {
            "grants": [grant.as_dict() for grant in islice(self._grants.values(), limit)],
            "grant_count": len(self._grants),
            "pending_count": len(self._pending),
            "pending_reasons": dict(pending_reasons),
            "truncated": len(self._grants) > limit or len(self._pending) > limit,
            "used": used,
            "slots_by_group": slots,
            "pending": [
                {
                    "phase": request.scope[0],
                    "generation": request.scope[1],
                    "group": request.scope[2],
                    "kind": request.kind,
                    "work_key": request.work_key,
                    "wait_reason": self._pending_reason(
                        request, free, quota, available, unstarted, slots
                    ),
                }
                for request in islice(self._pending.values(), limit)
            ],
            "phase_pressure": {phase: dict(state) for phase, state in self._pressure.items()},
            "retired_phases": sorted(self._retired_phases),
            "capacities": {node: dict(values) for node, values in self.capacities.items()},
            "free": free,
            "resources_observed_at": time(),
            "ray_available": available,
            "quota_remaining": quota,
            "unstarted": unstarted,
            "helpers_by_node": helpers_by_node,
            "slots_remaining_by_group": {
                f"{phase}/{name}": max(
                    0,
                    self._get_group((phase, "", name)).cap - slots.get(f"{phase}/{name}", 0),
                )
                for phase, name in self._groups
            },
            "history_size": len(self._history),
            "active_generations": len(self._active_scopes),
            "phase_watermarks": dict(self._watermarks),
            "ledger_limit": self._inflight_limit(),
            "ledger_waits": self._ledger_waits,
            "generation_limit": self._generation_limit(),
            "generation_waits": self._generation_waits,
            "counters": dict(self._counters),
            "issued_by_phase_kind": dict(self._issued_by_phase_kind),
            "helper_preparing_groups": len(self._helper_preparation),
            "progress": {
                "revision": self._progress_revision,
                "active_scopes": len(self._scope_revisions),
                "pending_watchers": sum(
                    not watch.future.done() for watch in self._progress_waiters.values()
                ),
            },
        }

    def _pending_reason(
        self,
        request: _Request,
        free: dict[str, ResourceVector],
        quota: dict[str, ResourceVector],
        available: dict[str, ResourceVector],
        unstarted: dict[str, ResourceVector],
        slots: dict[str, int],
    ) -> str:
        if request.kind == "helper" and not self._helper_allowed(request):
            return "normal_or_preferred_helper_demand"
        phase, group = _group_key(request.scope)
        used = slots.get(f"{phase}/{group}", 0)
        if used + request.slot_units > self._get_group(request.scope).cap:
            return "group_cap"
        if request.kind == "resident":
            return "actor_cohort_or_coexistence"
        if request.kind in _NORMAL_KINDS and self._higher_priority_pending(request):
            return "ready_drain_or_older_normal"
        if not any(
            _fits(values, request.resources)
            for node, values in free.items()
            if request.node_hint is None or node == request.node_hint
        ):
            nodes = [
                node for node in free if request.node_hint is None or node == request.node_hint
            ]
            if not any(_fits(quota[node], request.resources) for node in nodes):
                return "run_resources"
            physical = {node: dict(available[node]) for node in nodes}
            for node in nodes:
                _subtract(physical[node], unstarted[node])
            if not any(_fits(physical[node], request.resources) for node in nodes):
                return "ray_resources"
            return "node_resources"
        if request.kind == "helper" and not any(
            _fits(values, request.resources)
            and self._drain_fits_after(free, node, request.resources)
            for node, values in free.items()
            if request.node_hint is None or node == request.node_hint
        ):
            return "drain_headroom"
        return "awaiting_caller_retry"

    def _make_request(
        self,
        scope: Mapping[str, str],
        work_key: str,
        kind: str,
        resources: Mapping[str, Any] | None,
        node_hint: str | None,
        slot_units: int,
    ) -> _Request:
        key = _scope_key(scope)
        group = self._get_group(key)
        if kind not in _KINDS or not work_key or slot_units < 0:
            raise ConfigurationError("invalid resource request kind, work key or slots")
        if node_hint is not None and node_hint not in self.capacities:
            raise ConfigurationError(f"unknown resource node {node_hint!r}")
        resolved = normalize_resources(group.resources if resources is None else resources)
        if kind == "actor_call":
            if resolved and resources is not None:
                raise ConfigurationError("Actor call resources are held by its resident grant")
            resolved = {}
        if kind == "resident":
            slot_units = 0
        request = _Request(
            key,
            work_key,
            kind,
            resolved,
            node_hint,
            slot_units,
            minimum=kind == "resident" and self._scope_minimums(key) < group.actor_min,
        )
        if not any(
            _fits(values, resolved)
            for node, values in self.capacities.items()
            if node_hint is None or node == node_hint
        ):
            raise ConfigurationError(f"resource request cannot fit any node: {resolved}")
        return request

    def _get_group(self, key: ScopeKey, *, baseline: bool = False) -> _Group:
        group = self._groups.get(_group_key(key))
        if group is None:
            raise ConfigurationError(f"unregistered Run resource group: {_group_key(key)!r}")
        if baseline:
            return group
        latest = self._runtime_latest.get(_group_key(key))
        runtime = self._runtime.get(key, latest)
        if runtime is None:
            return group
        active = [
            value.group
            for identity, value in self._runtime.items()
            if _group_key(identity) == _group_key(key)
        ]
        limits = [runtime.group, *(active or []), *([latest.group] if latest else [])]
        cap = min(item.cap for item in limits)
        maximum = min(item.actor_max for item in limits)
        minimum = min(
            runtime.group.actor_min,
            maximum,
            latest.group.actor_min if latest else runtime.group.actor_min,
        )
        return replace(runtime.group, cap=cap, actor_min=minimum, actor_max=maximum)

    def _scope_residents(self, key: ScopeKey) -> int:
        return sum(
            grant.request.kind == "resident" and grant.request.scope == key
            for grant in self._grants.values()
        )

    def _scope_minimums(self, key: ScopeKey) -> int:
        return sum(
            grant.request.kind == "resident"
            and grant.request.scope == key
            and grant.request.minimum
            for grant in self._grants.values()
        )

    def _existing(self, request: _Request) -> _Grant | None:
        token = self._work.get((request.scope, request.work_key))
        grant = self._grants.get(token) if token is not None else None
        if grant is not None and grant.request != request:
            raise ConfigurationError("resource request identity reused with changed requirements")
        return grant

    def _inflight_limit(self) -> int:
        if self._max_inflight is not None:
            return self._max_inflight
        # Active slots/residency plus one actual bundle frontier per graph/group.
        return sum(group.cap + group.actor_max for group in self._groups.values()) + sum(
            len(groups) for groups in self._scope_groups.values()
        )

    def _generation_limit(self) -> int:
        if self._max_active_generations is not None:
            return self._max_active_generations
        return sum(group.cap + group.actor_max for group in self._groups.values()) + 2

    def _remember_pending(self, request: _Request) -> bool:
        identity = (request.scope, request.work_key)
        previous = self._pending.get(identity)
        if previous is not None and previous != request:
            raise ConfigurationError("pending resource request changed requirements")
        if (
            identity not in self._pending
            and len(self._pending) + len(self._grants) >= self._inflight_limit()
        ):
            if request.kind in _NORMAL_KINDS:
                helper = next(
                    (key for key, value in self._pending.items() if value.kind == "helper"), None
                )
                if helper is not None:
                    del self._pending[helper]
                else:
                    self._ledger_waits += 1
                    return False
            else:
                self._ledger_waits += 1
                return False
        self._pending[identity] = request
        if previous is None:
            self._advance_progress()
        self._counters["peak_pending_requests"] = max(
            self._counters["peak_pending_requests"], len(self._pending)
        )
        return True

    def _issue(self, request: _Request, node: str) -> _Grant:
        grant = _Grant(uuid4().hex, request, node)
        self._grants[grant.token] = grant
        self._work[(request.scope, request.work_key)] = grant.token
        self._pending.pop((request.scope, request.work_key), None)
        self._counters["grants_issued"] += 1
        if request.kind == "helper":
            self._counters["helper_grants_issued"] += 1
            self._helper_placement_cursor = (list(self.capacities).index(node) + 1) % len(
                self.capacities
            )
        if self._balanced_cpu(request):
            self._placement_cursor = (list(self.capacities).index(node) + 1) % len(self.capacities)
        phase_kind = f"{request.scope[0]}/{request.kind}"
        self._issued_by_phase_kind[phase_kind] = self._issued_by_phase_kind.get(phase_kind, 0) + 1
        self._counters["peak_active_grants"] = max(
            self._counters["peak_active_grants"], len(self._grants)
        )
        self._advance_progress()
        return grant

    def _remove(self, grant: _Grant, state: str) -> None:
        del self._grants[grant.token]
        self._work.pop((grant.request.scope, grant.request.work_key), None)
        self._history[grant.token] = state
        while len(self._history) > self._history_limit:
            self._history.popitem(last=False)
        self._advance_progress()

    def _is_closed(self, key: ScopeKey) -> bool:
        return key[:2] not in self._active_scopes

    def _revoke_unstarted_helpers(self) -> None:
        if self._helper_preparation:
            self._helper_preparation.clear()
            self._advance_progress()
        for token, grant in list(self._grants.items()):
            if grant.request.kind == "helper":
                self.cancel_unstarted(token)

    def _helper_allowed(self, request: _Request) -> bool:
        if any(state.get("normal_demand", 0) for state in self._pressure.values()):
            return False
        if any(item.kind in _NORMAL_KINDS for item in self._pending.values()):
            return False
        downstream = self._pressure.get("stage2", {})
        preferred = (
            "stage2"
            if downstream.get("backlog") or downstream.get("storage_pressure")
            else "stage1"
        )
        return request.scope[0] == preferred or not any(
            item.kind == "helper" and item.scope[0] == preferred for item in self._pending.values()
        )

    def _eligible_node(self, request: _Request, *, check_priority: bool = True) -> str | None:
        if request.kind == "helper" and not self._helper_allowed(request):
            return None
        group_key = _group_key(request.scope)
        group = self._get_group(request.scope)
        used = sum(
            grant.request.slot_units
            for grant in self._grants.values()
            if _group_key(grant.request.scope) == group_key
        )
        if used + request.slot_units > group.cap:
            return None
        if request.kind == "resident":
            resident_count = sum(
                grant.request.kind == "resident" and _group_key(grant.request.scope) == group_key
                for grant in self._grants.values()
            )
            if resident_count >= group.actor_max:
                return None
        normal_cpu = request.kind in {"task", "drain"} and self._balanced_cpu(request)
        physical = None
        if normal_cpu:
            # Ray may queue normal CPU work within held Run quota. Prefer a
            # runnable node before balancing reservations on queued nodes.
            available = self._available_provider()
            free = {}
            physical = {}
            for node, capacity in self.capacities.items():
                if node not in available:
                    continue
                quota = dict(capacity)
                physical[node] = normalize_resources(available[node])
                for grant in self._grants.values():
                    if grant.node_id == node:
                        _subtract(quota, grant.request.resources)
                        if grant.state != "started":
                            _subtract(physical[node], grant.request.resources)
                free[node] = quota
        else:
            free = self._free_resources()
        for node in self._placement_nodes(request, free, physical=physical):
            if request.kind == "helper" and not self._drain_fits_after(
                free, node, request.resources
            ):
                continue
            if request.kind == "resident" and (
                self._resident_placement(((request, node),)) is None
                or self._resident_placement(((request, node),), minimum_only=True) is None
            ):
                continue
            if (
                check_priority
                and request.kind in _NORMAL_KINDS
                and self._higher_priority_pending(request)
            ):
                return None
            return node
        return None

    def _drain_fits_after(
        self, free: dict[str, ResourceVector], node: str, resources: ResourceVector
    ) -> bool:
        values = free[node]
        _subtract(values, resources)
        try:
            return all(
                any(_fits(candidate, declaration.resources) for candidate in free.values())
                for (phase, _), declaration in self._groups.items()
                if phase not in self._retired_phases and declaration.role == "drain"
            )
        finally:
            _add(values, resources)

    @staticmethod
    def _balanced_cpu(request: _Request) -> bool:
        return request.resources.get("CPU", 0) > 0 and not request.resources.get("GPU", 0)

    def _placement_nodes(
        self,
        request: _Request,
        remaining: dict[str, ResourceVector],
        additional: list[tuple[_Request, str]] | None = None,
        *,
        physical: dict[str, ResourceVector] | None = None,
        balanced: bool = True,
    ) -> list[str]:
        """Pure ordering over existing reservations and a tentative cohort path."""

        nodes = [
            node
            for node, values in remaining.items()
            if (request.node_hint is None or request.node_hint == node)
            and _fits(values, request.resources)
        ]
        if not balanced or request.node_hint is not None or len(nodes) < 2:
            return nodes
        if request.kind != "helper" and not self._balanced_cpu(request):
            return nodes
        all_nodes = list(self.capacities)
        cursor = (
            self._helper_placement_cursor if request.kind == "helper" else self._placement_cursor
        )

        def remaining_ratio(node: str) -> float:
            if not request.resources:
                return 1.0
            slots = min(
                self.capacities[node].get(name, 0.0) / amount
                for name, amount in request.resources.items()
            )
            free_slots = min(
                remaining[node].get(name, 0.0) / amount
                for name, amount in request.resources.items()
            )
            return free_slots / slots if slots else 0.0

        def rotation(node: str) -> int:
            return (all_nodes.index(node) - cursor) % len(all_nodes)

        # Helpers retain their executable-fraction fairness across CPU, GPU,
        # memory and custom resources, including unsubmitted reservations.
        if request.kind == "helper":
            return sorted(nodes, key=lambda node: (-remaining_ratio(node), rotation(node)))
        used: dict[str, ResourceVector] = {node: {} for node in nodes}
        group_used: dict[str, ResourceVector] = {node: {} for node in nodes}
        residents = dict.fromkeys(nodes, 0)
        held = [(grant.request, grant.node_id) for grant in self._grants.values()]
        for owner, node in [*held, *(additional or [])]:
            if node not in used:
                continue
            _add(used[node], owner.resources)
            if _group_key(owner.scope) == _group_key(request.scope):
                _add(group_used[node], owner.resources)
                residents[node] += owner.kind == "resident"

        def density(node: str, values: ResourceVector) -> tuple[float, float]:
            capacity = self.capacities[node]

            def ratio(name: str) -> float:
                total = capacity.get(name, 0.0)
                return values.get(name, 0.0) / total if total else math.inf

            return (
                ratio("CPU"),
                max(ratio(name) for name in request.resources),
            )

        def rank(node: str) -> tuple[Any, ...]:
            resident_density = 0.0
            if request.kind == "resident":
                slots = min(
                    math.floor((self.capacities[node].get(name, 0.0) + _EPSILON) / amount)
                    for name, amount in request.resources.items()
                )
                resident_density = residents[node] / slots if slots else math.inf
            return (
                physical is not None and not _fits(physical[node], request.resources),
                resident_density,
                density(node, group_used[node]) if request.kind != "resident" else (0.0, 0.0),
                density(node, used[node]),
                -remaining_ratio(node),
                rotation(node),
            )

        return sorted(nodes, key=rank)

    def _pending_units(self) -> list[list[_Request]]:
        units: dict[tuple[ScopeKey, bool, str], list[_Request]] = {}
        for request in self._pending.values():
            key = (request.scope, request.cohort is not None, request.cohort or request.work_key)
            units.setdefault(key, []).append(request)
        return list(units.values())

    def _higher_priority_pending(self, request: _Request) -> bool:
        """FIFO among fitting normal units; an actual fitting drain goes first."""

        priority = self._request_priority(request)
        own = (request.scope, request.cohort is not None, request.cohort or request.work_key)
        older = True
        for unit in self._pending_units():
            first = unit[0]
            identity = (first.scope, first.cohort is not None, first.cohort or first.work_key)
            if identity == own:
                older = False
                continue
            candidate_priority = self._request_priority(first)
            if candidate_priority > priority or (candidate_priority == priority and not older):
                continue
            if candidate_priority >= 2:
                continue
            if self._unit_fits(unit):
                return True
        return False

    def _request_priority(self, request: _Request) -> int:
        if request.kind == "helper":
            return 2
        return 0 if request.kind == "drain" or self._get_group(request.scope).role == "drain" else 1

    def _unit_fits(self, unit: list[_Request]) -> bool:
        first = unit[0]
        if first.cohort is None:
            return self._eligible_node(first, check_priority=False) is not None
        group = self._get_group(first.scope)
        if len(unit) + self._scope_minimums(first.scope) < group.actor_min:
            return False
        held = sum(
            grant.request.kind == "resident"
            and _group_key(grant.request.scope) == _group_key(first.scope)
            for grant in self._grants.values()
        )
        if held + len(unit) > group.actor_max:
            return False
        return (
            self._place_requests(
                unit,
                self._free_resources(),
                accept=lambda candidate: (
                    self._resident_placement(candidate) is not None
                    and self._resident_placement(candidate, minimum_only=True) is not None
                ),
            )
            is not None
        )

    def _free_resources(self) -> dict[str, ResourceVector]:
        return self._resource_balances()[0]

    def _resource_balances(
        self,
    ) -> tuple[
        dict[str, ResourceVector],
        dict[str, ResourceVector],
        dict[str, ResourceVector],
        dict[str, ResourceVector],
    ]:
        available = self._available_provider()
        result: dict[str, ResourceVector] = {}
        quota: dict[str, ResourceVector] = {}
        ray_available: dict[str, ResourceVector] = {}
        unstarted: dict[str, ResourceVector] = {}
        for node, capacity in self.capacities.items():
            own = dict(capacity)
            ray_free = normalize_resources(available.get(node, {}))
            ray_available[node] = dict(ray_free)
            unstarted[node] = {}
            for grant in self._grants.values():
                if grant.node_id == node:
                    _subtract(own, grant.request.resources)
                    if grant.state != "started":
                        _subtract(ray_free, grant.request.resources)
                        _add(unstarted[node], grant.request.resources)
            quota[node] = own
            result[node] = {
                name: max(0.0, min(amount, ray_free.get(name, 0.0))) for name, amount in own.items()
            }
        return result, quota, ray_available, unstarted

    def _resident_placement(
        self,
        additional: tuple[tuple[_Request, str], ...] | list[tuple[_Request, str]],
        *,
        static: bool = False,
        minimum_only: bool = False,
        effective_static: bool = False,
    ) -> list[tuple[_Request, str]] | None:
        remaining = {node: dict(values) for node, values in self.capacities.items()}
        counts: dict[GroupKey, int] = {}
        for grant in () if static else self._grants.values():
            if grant.request.kind == "resident" and (not minimum_only or grant.request.minimum):
                _subtract(remaining[grant.node_id], grant.request.resources)
                key = _group_key(grant.request.scope)
                if grant.request.minimum:
                    counts[key] = counts.get(key, 0) + 1
        for request, node in additional:
            if minimum_only and not request.minimum:
                continue
            if not _fits(remaining[node], request.resources):
                return None
            _subtract(remaining[node], request.resources)
            key = _group_key(request.scope)
            if request.minimum:
                counts[key] = counts.get(key, 0) + 1
        missing: list[_Request] = []
        requirements: list[ResourceVector] = []
        requested_phases = {request.scope[0] for request, _ in additional}
        for phase, name in self._groups:
            if phase in self._retired_phases:
                continue
            group = (
                self._groups[(phase, name)]
                if static and not effective_static
                else self._get_group((phase, "0", name))
            )
            future = minimum_only and (
                not self._pressure.get(phase, {}).get("producer_done") or self._phase_active(phase)
            )
            active = static or future or phase in requested_phases or self._phase_active(phase)
            if not active and group.role != "drain":
                continue
            for index in range(max(0, group.actor_min - counts.get((phase, name), 0))):
                missing.append(
                    _Request(
                        (phase, "preflight", name),
                        str(index),
                        "resident",
                        group.resources,
                        None,
                        0,
                        minimum=True,
                    )
                )
            if not group.actor_min:
                requirements.append(group.resources)
        return self._place_requests(missing, remaining, requirements)

    def _place_requests(
        self,
        requests: list[_Request],
        remaining: dict[str, ResourceVector],
        drain_requirements: list[ResourceVector] | None = None,
        accept: Callable[[list[tuple[_Request, str]]], bool] | None = None,
    ) -> list[tuple[_Request, str]] | None:
        """Bounded backtracking; failure to prove placement is a safe refusal."""

        ordered = sorted(requests, key=lambda request: -sum(request.resources.values()))

        def acceptable(free: dict[str, ResourceVector], path: list[tuple[_Request, str]]) -> bool:
            return all(
                any(_fits(values, required) for values in free.values())
                for required in drain_requirements or []
            ) and (accept is None or accept(path))

        if not ordered:
            return [] if acceptable(remaining, []) else None

        # During cohort admission accept() checks the full placement, including future
        # residents. Keep a runnable drain from losing its last node in the greedy pass.
        required_steps = drain_requirements
        if required_steps is None:
            required_steps = [
                group.resources
                for (phase, _), group in self._groups.items()
                if phase not in self._retired_phases
                and group.role == "drain"
                and not group.actor_min
            ]
        runnable_steps = [
            shape
            for shape in required_steps
            if shape and any(_fits(values, shape) for values in remaining.values())
        ]

        def leaves_room(node: str, request: _Request, free: dict[str, ResourceVector]) -> bool:
            after = dict(free[node])
            _subtract(after, request.resources)
            return all(
                _fits(after, shape)
                or any(other != node and _fits(values, shape) for other, values in free.items())
                for shape in runnable_steps
            )

        # Only reserve extra drain space if the ordinary balanced layout actually
        # fails its proof. An already admitted drain may already own that space.
        for balanced, preserve_drain in ((True, False), (True, True), (False, False)):
            if preserve_drain and not runnable_steps:
                continue
            free = {node: dict(values) for node, values in remaining.items()}
            greedy: list[tuple[_Request, str]] = []
            for request in ordered:
                nodes = self._placement_nodes(request, free, greedy, balanced=balanced)
                if not nodes:
                    break
                node = nodes[0]
                if preserve_drain and self._balanced_cpu(request) and len(nodes) > 1:
                    node = next((n for n in nodes if leaves_room(n, request, free)), node)
                _subtract(free[node], request.resources)
                greedy.append((request, node))
            else:
                if acceptable(free, greedy):
                    return greedy
        # Large ordinary deployments use the nonrecursive proof above. A hard
        # placement problem is refused rather than overflowing Python's stack.
        if len(ordered) > 256:
            return None
        budget = [10000]

        def place(
            index: int, path: list[tuple[_Request, str]]
        ) -> list[tuple[_Request, str]] | None:
            budget[0] -= 1
            if budget[0] < 0:
                return None
            if index == len(ordered):
                return path if acceptable(remaining, path) else None
            request = ordered[index]
            seen: set[tuple[tuple[str, float], ...]] = set()
            for node, values in remaining.items():
                if request.node_hint not in (None, node):
                    continue
                signature = tuple(sorted(values.items()))
                if signature in seen or not _fits(values, request.resources):
                    continue
                seen.add(signature)
                _subtract(values, request.resources)
                tail = place(index + 1, [*path, (request, node)])
                _add(values, request.resources)
                if tail is not None:
                    return tail
            return None

        return place(0, [])


def _scope_key(scope: Mapping[str, str], *, allow_empty_group: bool = False) -> ScopeKey:
    result = (scope.get("phase", ""), scope.get("generation", ""), scope.get("group", ""))
    if any(not isinstance(value, str) or not value for value in result[:2]) or (
        not allow_empty_group and not result[2]
    ):
        raise ConfigurationError("resource scope requires phase, generation and group")
    if result[0] not in {"stage1", "stage2", "aggregate"}:
        raise ConfigurationError("Run resource scope uses an unknown phase")
    _generation_number(result)
    return result


def _generation_number(scope: ScopeKey) -> int:
    if scope[0] == "stage1" and scope[1] == "stage1":
        return 0
    if not scope[1].isascii() or not scope[1].isdecimal():
        raise ConfigurationError("resource generation must be a monotonic nonnegative integer")
    return int(scope[1])


def _group_key(scope: ScopeKey) -> GroupKey:
    return scope[0], scope[2]


def _fits(available: ResourceVector, required: ResourceVector) -> bool:
    return all(available.get(name, 0.0) + _EPSILON >= amount for name, amount in required.items())


def _subtract(target: ResourceVector, values: ResourceVector) -> None:
    for name, amount in values.items():
        target[name] = target.get(name, 0.0) - amount


def _add(target: ResourceVector, values: ResourceVector) -> None:
    for name, amount in values.items():
        target[name] = target.get(name, 0.0) + amount


class _RayRunResourceBroker(RunResourceBroker):
    def __init__(self, capacities: Mapping[str, Mapping[str, Any]]) -> None:
        from ray._private.state import available_resources_per_node

        super().__init__(capacities, available_resources_per_node)


def create_run_resource_scope(run_id: str) -> RunResourceScope:
    """Create a non-detached Run-owned control Actor on an existing Ray cluster."""

    import ray

    if not ray.is_initialized():
        raise ConfigurationError("Run resource broker requires an initialized Ray cluster")
    capacities = {
        node["NodeID"]: node.get("Resources", {}) for node in ray.nodes() if node["Alive"]
    }
    actor = ray.remote(
        num_cpus=0,
        max_restarts=0,
        max_task_retries=0,
        max_concurrency=_ASYNC_ACTOR_WIRE_CONCURRENCY,
    )(_RayRunResourceBroker)
    broker = actor.options(name=f"recipe-run-resources-{run_id}-{uuid4().hex}").remote(capacities)
    return RunResourceScope(broker, "stage1", "stage1")


def close_run_resource_scope(scope: RunResourceScope) -> None:
    """Called after all compute/Actor termination and Run service shutdown."""

    import ray

    ray.kill(scope.broker, no_restart=True)
