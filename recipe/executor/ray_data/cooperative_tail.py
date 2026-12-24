"""Attempt-local Episode assistance inside an unchanged Ray Data Task boundary."""

from __future__ import annotations

import logging
import math
import os
import socket
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields, replace
from typing import Any

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from recipe.common.core.errors import ContractError, WorkerExecutionError
from recipe.common.core.models import Episode
from recipe.common.core.operator import Operator
from recipe.common.core.stage import Stage, initialize_stage
from recipe.common.core.tasks import EpisodeTask
from recipe.common.observability import (
    CorrelationContext,
    bind_log_context,
    current_correlation_context,
)
from recipe.executor.memory_pressure import (
    MemoryPressureGate,
    default_result_processing_budget_bytes,
    read_memory_headroom,
)
from recipe.executor.ray_data.diagnostics import find_ray_worker_failure
from recipe.executor.ray_data.extension_transport import ExtensionBlueprint, load_stage_blueprint
from recipe.executor.ray_data.run_resources import RunResourceScope

_LOGGER = logging.getLogger(__name__)
_HELPER_START_TIMEOUT_S = 10.0


@dataclass(frozen=True, slots=True)
class NotStartedRevoked:
    token: str
    reason: str = "revoked"


def slice_task(task: EpisodeTask, indices: tuple[int, ...]) -> EpisodeTask:
    """Retain the parent execution identity and only the selected Episode state."""
    episodes = tuple(task.episodes[i] for i in indices)
    uids = {episode.episode_uid for episode in episodes}
    changes: dict[str, Any] = {
        "episodes": episodes,
        "publication_results": tuple(
            result for result in task.publication_results if result.episode_uid in uids
        ),
    }
    if hasattr(task, "derivations"):
        changes["derivations"] = tuple(
            result for result in task.derivations if result.parent_episode_uid in uids
        )
    subset = replace(task, **changes)
    subset.task_id = task.task_id
    return subset


def merge_fragments(
    original: EpisodeTask,
    local: EpisodeTask,
    fragments: list[tuple[tuple[int, ...], EpisodeTask]],
) -> EpisodeTask:
    """Assemble the original Task; never publish partial Tasks or drop carried fields."""
    expected = tuple(ep.episode_uid for ep in original.episodes)
    if tuple(ep.episode_uid for ep in local.episodes) != expected:
        raise ContractError("local cooperative result changed parent Episode coverage")
    episodes = list(local.episodes)
    claimed: set[int] = set()
    publications = {result.episode_uid: result for result in local.publication_results}
    result_type = type(local)
    derivations = list(getattr(local, "derivations", ()))
    original_derivations = tuple(getattr(original, "derivations", ()))
    for indices, result in fragments:
        if not isinstance(result, EpisodeTask) or len(indices) != len(result.episodes):
            raise ContractError("cooperative result does not cover its assigned Episodes")
        if claimed.intersection(indices) or any(i < 0 or i >= len(expected) for i in indices):
            raise ContractError("cooperative result has duplicate or out-of-range ownership")
        claimed.update(indices)
        for index, episode in zip(indices, result.episodes, strict=True):
            if episode.ref != original.episodes[index].ref:
                raise ContractError("cooperative result changed Episode identity")
            episodes[index] = episode
        if not issubclass(result_type, type(result)):
            if not issubclass(type(result), result_type):
                raise ContractError("cooperative results have incompatible Task types")
            result_type = type(result)
        for publication in result.publication_results:
            if publication.episode_uid not in {expected[i] for i in indices}:
                raise ContractError("cooperative publication belongs to another Episode")
            publications[publication.episode_uid] = publication
        derivations.extend(getattr(result, "derivations", ()))
    unique: dict[tuple[str, str], Any] = {}
    for item in derivations:
        key = item.parent_episode_uid, item.producer.name
        if key in unique and unique[key] != item:
            raise ContractError("cooperative derivations disagree for the same parent/producer")
        unique[key] = item
    carried_keys = {(item.parent_episode_uid, item.producer.name) for item in original_derivations}
    position = {uid: i for i, uid in enumerate(expected)}
    if any(uid not in position for uid, _ in unique):
        raise ContractError("cooperative derivation belongs to another parent Task")
    added = [item for key, item in unique.items() if key not in carried_keys]
    added.sort(key=lambda item: (position[item.parent_episode_uid], item.producer.name))
    values = {f.name: getattr(local, f.name) for f in fields(local) if f.init}
    values["episodes"] = tuple(episodes)
    values["publication_results"] = tuple(
        publications[uid] for uid in expected if uid in publications
    )
    if "derivations" in {f.name for f in fields(result_type)}:
        values["derivations"] = (*original_derivations, *added)
    result = result_type(**values)
    if result.task_id != original.task_id:
        raise ContractError("cooperative assembly changed frozen Task identity")
    return result


class TailCoordinator:
    """Serialize bounded work grants; durable completion stays in the existing checkpoint."""

    def __init__(
        self,
        *,
        expected_tasks: int | None,
        source: Any = None,
        workspace_budget_bytes: int | None = None,
        resource_scope: RunResourceScope | None = None,
    ) -> None:
        self.expected_tasks = expected_tasks
        self.source = source
        self.resource_scope = resource_scope
        self.candidates: dict[str, dict[str, Any]] = {}
        self._helper_requests: dict[str, tuple[RunResourceScope, str]] = {}
        self.workspace_budget_bytes = (
            default_result_processing_budget_bytes()
            if workspace_budget_bytes is None
            else workspace_budget_bytes
        )
        self.groups: dict[str, dict[str, Any]] = {}
        self.calls: dict[str, str] = {}
        self.leases: dict[str, dict[str, Any]] = {}
        self.parents: dict[str, dict[str, Any]] = {}
        self.work: dict[str, dict[str, Any]] = {}
        self.redistributed_helpers = 0
        self.redistributed_episodes = 0
        self.max_split_depth = 0
        self.closed = False
        self.granted_helpers = 0
        self.started_helpers = 0
        self.revoked_unstarted_helpers = 0
        self.completed_helpers = 0
        self.completed_episodes = 0
        self.peak_helpers = 0
        self.peak_retained_results = 0
        self.peak_reserved_bytes = 0
        self.tail_started_at: float | None = None
        self.last_progress_at: float | None = None
        self.transferred_input_bytes = 0
        self.transferred_output_bytes = 0
        self.rejections: dict[str, int] = {}

    def _reject(self, reason: str) -> None:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1

    def _used_slots(self, group: str) -> int:
        return sum(
            lease["group"] == group and not lease["received"] for lease in self.leases.values()
        )

    def _reap_cancelled(self) -> None:
        for token, lease in list(self.leases.items()):
            if not lease["cancelled"]:
                continue
            ref = lease["reference"]
            if self.resource_scope is not None and ref is None:
                continue
            if ref is None or ray.wait([ref], timeout=0)[0]:
                if self.resource_scope is not None:
                    ray.get(self.resource_scope.broker.confirm_terminal.remote(token))
                del self.leases[token]

    def begin(self, group: str, rows: int, cap: int, resources: dict[str, Any]) -> str:
        if self.closed:
            raise ContractError("cooperative attempt is closed")
        state = self.groups.setdefault(
            group,
            {"seen": 0, "active": {}, "cap": cap, "resources": resources},
        )
        token = uuid.uuid4().hex
        state["seen"] += rows
        state["active"][token] = True
        self.calls[token] = group
        return token

    def end(self, token: str) -> None:
        group = self.calls.pop(token, None)
        if group is not None:
            self.groups[group]["active"].pop(token, None)

    def _tail(self, group: str) -> bool:
        if self.expected_tasks is None and self.source is not None:
            closed, count = ray.get(self.source.execution_progress.remote())
            if closed:
                self.expected_tasks = count
        state = self.groups[group]
        return (
            not self.closed
            and self.expected_tasks is not None
            and self.expected_tasks > 0
            and state["seen"] == self.expected_tasks
        )

    def capacity(
        self,
        call: str,
        parent: str,
        task_id: str,
        stage: str,
        done: int,
        expected: int | None = None,
        delegated: int = 0,
    ) -> int:
        group = self.calls.get(call)
        if group is None or not self._tail(group):
            self._reject("source_not_sealed")
            return 0
        state = self.groups[group]
        self.parents.setdefault(parent, {}).update(
            {
                "task_id": task_id,
                "stage": stage,
                "local_completed": done,
                "expected_episodes": expected,
                "delegated_episodes": delegated,
                "observed_at": time.time(),
            }
        )
        self._reap_cancelled()
        used = self._used_slots(group)
        slots = max(0, state["cap"] - len(state["active"]) - used)
        if not slots:
            self._reject("group_cap")
        if slots and self.tail_started_at is None:
            self.tail_started_at = time.time()
        return int(slots)

    def reserve(self, call: str, parent: str, amount: int) -> tuple[str, Any] | None:
        group = self.calls.get(call)
        if group is None or not self._tail(group):
            self._reject("source_not_sealed")
            return None
        state = self.groups[group]
        self._reap_cancelled()
        used = self._used_slots(group)
        if len(state["active"]) + used >= state["cap"]:
            self._reject("group_cap")
            return None
        memory = read_memory_headroom()
        reserved = sum(lease["bytes"] for lease in self.leases.values())
        if (
            memory.pressured
            or reserved + amount > self.workspace_budget_bytes
            or reserved + amount > memory.available_bytes - memory.margin_bytes
        ):
            self._reject(
                "memory_pressure"
                if memory.pressured
                else (
                    "workspace_budget"
                    if reserved + amount > self.workspace_budget_bytes
                    else "memory_headroom"
                )
            )
            return None
        if self.resource_scope is None:
            raise ContractError("cooperative grants require the Run resource owner")
        scope = self.resource_scope.for_group(group.rsplit("/", 1)[0])
        request_scope, key = self._helper_requests.setdefault(
            parent, (scope, f"helper:{uuid.uuid4().hex}")
        )
        resources = dict(state["resources"])
        resources.setdefault("num_cpus", 1)
        grant = ray.get(
            request_scope.broker.request.remote(
                request_scope.as_dict(), key, "helper", resources, None, 1
            )
        )
        if grant is None:
            self._reject("resource_admission")
            return None
        token, node_id = grant["token"], grant["node_id"]
        self._helper_requests.pop(parent)
        if not ray.get(request_scope.broker.submitted.remote(token)):
            self._reject("authorization_revoked")
            return None
        self.leases[token] = {
            "group": group,
            "node_id": node_id,
            "granted_at": time.monotonic(),
            "parent": parent,
            "bytes": amount,
            "reference": None,
            "started": False,
            "received": False,
            "cancelled": False,
            "resource_released": False,
        }
        self.granted_helpers += 1
        self.peak_helpers = max(
            self.peak_helpers, sum(not item["received"] for item in self.leases.values())
        )
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, reserved + amount)
        return token, node_id

    def remember(self, token: str, references: list[Any]) -> None:
        if token not in self.leases or self.closed:
            ray.cancel(references[0], force=True, recursive=True)
            raise ContractError("cooperative lease expired before submission")
        self.leases[token]["reference"] = references[0]
        if self.leases[token]["cancelled"]:
            ray.cancel(references[0], force=True, recursive=True)

    def register_work(
        self,
        call: str,
        parent: str,
        task_id: str,
        stage: str,
        indices: tuple[int, ...],
        running: int | None = None,
    ) -> bool:
        """Expose only this active Stage's remaining members, not a Run-wide UID index."""
        group = self.calls.get(call)
        if group is None:
            return False
        if not self._tail(group):
            self._reject("source_not_sealed")
            self.candidates[parent] = {
                "group": group,
                "remaining": len(indices) - int(running is not None),
            }
            return False
        self.candidates.pop(parent, None)
        if parent in self.work or len(indices) != len(set(indices)):
            raise ContractError("cooperative work has duplicate ownership")
        if running is not None and running not in indices:
            raise ContractError("running Episode is outside cooperative coverage")
        self.work[parent] = {
            "call": call,
            "cancelled": False,
            "holders": {
                parent: {
                    "pending": set(indices) - {running},
                    "running": running,
                    "done": [],
                    "depth": 0,
                }
            },
        }
        self.parents[parent] = {
            "task_id": task_id,
            "stage": stage,
            "expected_episodes": len(indices),
            "phase": "computing" if running is not None else "waiting",
            "observed_at": time.time(),
        }
        return True

    def parent_phase(self, parent: str, phase: str) -> None:
        if phase not in {"computing", "waiting", "reclaiming", "merging"}:
            raise ContractError("invalid cooperative parent phase")
        if parent in self.parents:
            self.parents[parent].update(phase=phase, observed_at=time.time())

    def _work(self, parent: str) -> dict[str, Any]:
        state = self.work.get(parent)
        if self.closed or state is None or state["cancelled"]:
            raise ContractError("cooperative parent attempt was cancelled")
        return state

    def claim(self, parent: str, token: str, index: int) -> bool:
        state = self._work(parent)
        if token not in (parent, "reclaimed") and not self.valid(token):
            raise ContractError("cooperative member lost ownership before execution")
        holder = state["holders"][token]
        if holder["running"] is not None:
            raise ContractError("cooperative executor already has a running Episode")
        if index not in holder["pending"]:
            return False
        holder["pending"].remove(index)
        holder["running"] = index
        if token == parent or token == "reclaimed":
            self.parent_phase(parent, "reclaiming" if token == "reclaimed" else "computing")
        return True

    def finish(self, parent: str, token: str, index: int) -> None:
        holder = self._work(parent)["holders"][token]
        if holder["running"] != index:
            raise ContractError("cooperative completion differs from running ownership")
        holder["running"] = None
        holder["done"].append(index)

    def work_plan(self, parent: str) -> list[tuple[str, tuple[int, ...], int]]:
        state = self._work(parent)
        donors = []
        for token, holder in state["holders"].items():
            local = token in (parent, "reclaimed")
            if not local:
                lease = self.leases.get(token)
                if lease is None or not lease["started"] or lease["cancelled"]:
                    continue
            pending = tuple(sorted(holder["pending"]))
            retain = int(not local and holder["running"] is None and not holder["done"])
            if len(pending) > retain:
                donors.append((token, pending, retain))
        return sorted(donors, key=lambda item: len(item[1]), reverse=True)

    def assign(
        self, parent: str, donor: str, indices: tuple[int, ...], amount: int
    ) -> tuple[str, Any] | None:
        state = self._work(parent)
        holder = state["holders"][donor]
        if not indices or len(indices) != len(set(indices)):
            raise ContractError("cooperative assignment has invalid coverage")
        if not set(indices) <= holder["pending"]:
            return None  # The original executor won the start/transfer race.
        local = donor in (parent, "reclaimed")
        if not local and not self.valid(donor):
            return None
        if (
            not local
            and holder["running"] is None
            and not holder["done"]
            and len(indices) == len(holder["pending"])
        ):
            return None
        grant = self.reserve(state["call"], parent, amount)
        if grant is None:
            return None
        token, _ = grant
        depth = holder["depth"] + 1
        state["holders"][token] = {
            "pending": set(indices),
            "running": None,
            "done": [],
            "depth": depth,
        }
        holder["pending"].difference_update(indices)
        if donor != parent:
            self.redistributed_helpers += 1
            self.redistributed_episodes += len(indices)
        self.max_split_depth = max(self.max_split_depth, depth)
        return grant

    def return_unstarted(self, parent: str, tokens: list[str]) -> None:
        state = self._work(parent)
        for token in tokens:
            lease = self.leases.get(token)
            if lease is not None and (lease["started"] or not lease["cancelled"]):
                raise ContractError("cannot return work before fencing its unstarted lease")
            holder = state["holders"].pop(token)
            if holder["running"] is not None or holder["done"]:
                raise ContractError("cannot return an already executed Episode")
            # Fencing has proved these members unstarted; local claim and transfer race here.
            local = state["holders"].setdefault(
                "reclaimed",
                {"pending": set(), "running": None, "done": [], "depth": 0, "reclaimed": True},
            )
            local["pending"].update(holder["pending"])

    def completed_work(self, parent: str, token: str) -> tuple[int, ...]:
        holder = self._work(parent)["holders"][token]
        if holder["running"] is not None or holder["pending"]:
            raise ContractError("cooperative result still has unfinished owned Episodes")
        return tuple(holder["done"])

    def reclaimed_work(self, parent: str) -> tuple[int, ...]:
        holder = self._work(parent)["holders"].get("reclaimed")
        return () if holder is None else tuple(sorted(holder["pending"]))

    def valid(self, token: str) -> bool:
        lease = self.leases.get(token)
        return not self.closed and lease is not None and not lease["cancelled"]

    def started(self, token: str, input_bytes: int) -> bool | None:
        if not self.valid(token):
            if self.resource_scope is not None:
                return False
            raise ContractError("cooperative attempt lost ownership before execution")
        if self.resource_scope is not None and not ray.get(
            self.resource_scope.broker.started.remote(token)
        ):
            self.leases[token]["cancelled"] = True
            self.revoked_unstarted_helpers += 1
            return False
        if self.leases[token]["started"]:
            raise ContractError("cooperative attempt was started twice")
        self.leases[token]["started"] = True
        self.started_helpers += 1
        self.transferred_input_bytes += input_bytes
        return True if self.resource_scope is not None else None

    def output(self, token: str, output_bytes: int) -> None:
        if not self.valid(token):
            raise ContractError("cooperative attempt lost ownership before returning results")
        lease = self.leases[token]
        reserved = sum(item["bytes"] for item in self.leases.values())
        required = max(lease["bytes"], 2 * output_bytes)
        updated = reserved - lease["bytes"] + required
        if updated > self.workspace_budget_bytes:
            raise ContractError("cooperative intermediate result exceeds workspace budget")
        lease["bytes"] = required
        self.peak_reserved_bytes = max(self.peak_reserved_bytes, updated)
        self.transferred_output_bytes += output_bytes

    def revoke_unstarted(self, tokens: list[str]) -> list[str]:
        """Fence stale grants before local execution; started helpers are never replayed."""
        revoked = []
        for token in tokens:
            lease = self.leases.get(token)
            broker_revoked = self.resource_scope is not None and ray.get(
                self.resource_scope.broker.grant_state.remote(token)
            ) in {"revoking", "revoked", "terminal"}
            if (
                lease is None
                or lease["started"]
                or lease["cancelled"]
                or not broker_revoked
                and time.monotonic() - lease["granted_at"] < _HELPER_START_TIMEOUT_S
            ):
                continue
            lease["cancelled"] = True
            if self.resource_scope is not None:
                ray.get(self.resource_scope.broker.cancel_unstarted.remote(token))
            self.revoked_unstarted_helpers += 1
            if lease["reference"] is not None:
                ray.cancel(lease["reference"], force=True, recursive=True)
            revoked.append(token)
        self._reap_cancelled()
        return revoked

    def received(self, token: str, episodes: int) -> None:
        if not self.valid(token) or self.leases[token]["received"]:
            raise ContractError("cooperative result has stale or duplicate ownership")
        self.leases[token]["received"] = True
        self.peak_retained_results = max(
            self.peak_retained_results, sum(item["received"] for item in self.leases.values())
        )
        self.completed_helpers += 1
        self.completed_episodes += episodes
        self.last_progress_at = time.time()
        if self.resource_scope is not None:
            ray.get(self.resource_scope.broker.confirm_terminal.remote(token))
            self.leases[token]["resource_released"] = True

    def release(self, token: str) -> None:
        lease = self.leases.pop(token, None)
        if lease is None:
            raise ContractError("cooperative result has stale or duplicate ownership")
        if self.resource_scope is not None and not lease["resource_released"]:
            ray.get(self.resource_scope.broker.confirm_terminal.remote(token))

    def forget_parent(self, parent: str) -> None:
        candidate = self.candidates.pop(parent, None)
        work = self.work.get(parent)
        group = (
            candidate["group"]
            if candidate is not None
            else (self.calls.get(work["call"]) if work is not None else None)
        )
        request = self._helper_requests.pop(parent, None)
        if request is not None:
            scope, key = request
            ray.get(scope.broker.cancel_request.remote(scope.as_dict(), key))
        self.parents.pop(parent, None)
        self.work.pop(parent, None)
        if (
            self.resource_scope is not None
            and group is not None
            and not any(item["group"] == group for item in self.candidates.values())
            and not any(self.calls.get(item["call"]) == group for item in self.work.values())
        ):
            scope = self.resource_scope.for_group(group.rsplit("/", 1)[0])
            ray.get(scope.broker.clear_helper_preparation.remote(scope.as_dict()))

    def helper_candidate_snapshot(self, submitted: int) -> bool:
        if self.resource_scope is None or self.closed:
            return False
        for candidate in self.candidates.values():
            group = candidate["group"]
            state = self.groups.get(group)
            if (
                state is not None
                and candidate["remaining"] > 1
                and state["seen"] == submitted
                and len(state["active"]) + self._used_slots(group) < state["cap"]
            ):
                scope = self.resource_scope.for_group(group.rsplit("/", 1)[0])
                if ray.get(scope.broker.prepare_helper.remote(scope.as_dict())):
                    return True
        return False

    def confirm_not_started(self, parent: str, token: str, reason: str = "revoked") -> None:
        lease = self.leases.get(token)
        if lease is not None and lease["started"]:
            raise ContractError("started helper cannot return an unstarted result")
        if lease is not None:
            if not lease["cancelled"]:
                self.revoked_unstarted_helpers += 1
            lease["cancelled"] = True
        if reason == "memory_pressure":
            self._reject("worker_memory_pressure")
        if self.resource_scope is not None:
            ray.get(self.resource_scope.broker.confirm_terminal.remote(token))
        self.return_unstarted(parent, [token])

    def cancel_parent(self, parent: str) -> None:
        if parent in self.work:
            self.work[parent]["cancelled"] = True
        for lease in list(self.leases.values()):
            if lease["parent"] == parent:
                lease["cancelled"] = True
                if lease["reference"] is not None and not lease["received"]:
                    ray.cancel(lease["reference"], force=True, recursive=True)
        self._reap_cancelled()
        self.forget_parent(parent)

    def snapshot(self) -> dict[str, Any]:
        self._reap_cancelled()
        for parent, state in self.work.items():
            if parent not in self.parents:
                continue
            holders = state["holders"]
            self.parents[parent].update(
                pending_episodes=sum(len(h["pending"]) for h in holders.values()),
                running_episodes=sum(h["running"] is not None for h in holders.values()),
                completed_episode_stage_work=sum(len(h["done"]) for h in holders.values()),
                local_completed=len(holders[parent]["done"]),
                local_running=int(
                    holders[parent]["running"] is not None
                    or holders.get("reclaimed", {}).get("running") is not None
                ),
                observed_at=time.time(),
            )
        return {
            "observed_at": time.time(),
            "rejections": dict(self.rejections),
            "resource_admission": (
                None
                if self.resource_scope is None
                else ray.get(self.resource_scope.broker.snapshot.remote())
            ),
            "granted_helpers": self.granted_helpers,
            "started_helpers": self.started_helpers,
            "revoked_unstarted_helpers": self.revoked_unstarted_helpers,
            "completed_helpers": self.completed_helpers,
            "completed_episodes": self.completed_episodes,
            "redistributed_helpers": self.redistributed_helpers,
            "redistributed_episodes": self.redistributed_episodes,
            "max_split_depth": self.max_split_depth,
            "active_helpers": sum(not item["received"] for item in self.leases.values()),
            "helper_states": {
                "authorized": sum(
                    item["reference"] is None
                    and not item["started"]
                    and not item["received"]
                    and not item["cancelled"]
                    for item in self.leases.values()
                ),
                "submitted_not_started": sum(
                    item["reference"] is not None
                    and not item["started"]
                    and not item["received"]
                    and not item["cancelled"]
                    for item in self.leases.values()
                ),
                "started": sum(
                    item["started"] and not item["received"] and not item["cancelled"]
                    for item in self.leases.values()
                ),
                "received": sum(item["received"] for item in self.leases.values()),
                "cancelled": sum(item["cancelled"] for item in self.leases.values()),
            },
            "running_helpers": sum(
                item["started"] and not item["received"] and not item["cancelled"]
                for item in self.leases.values()
            ),
            "retained_results": sum(item["received"] for item in self.leases.values()),
            "reserved_bytes": sum(lease["bytes"] for lease in self.leases.values()),
            "peak_helpers": self.peak_helpers,
            "peak_retained_results": self.peak_retained_results,
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "tail_started_at": self.tail_started_at,
            "last_progress_at": self.last_progress_at,
            "workspace_budget_bytes": self.workspace_budget_bytes,
            "transferred_input_bytes": self.transferred_input_bytes,
            "transferred_output_bytes": self.transferred_output_bytes,
            "active_parents": dict(self.parents),
            "groups": {
                name: {
                    "seen": state["seen"],
                    "active_calls": len(state["active"]),
                    "cap": state["cap"],
                    "unreceived_helpers": self._used_slots(name),
                    "remaining_call_slots": max(
                        0, state["cap"] - len(state["active"]) - self._used_slots(name)
                    ),
                }
                for name, state in self.groups.items()
            },
        }

    def close(self) -> dict[str, Any]:
        self.closed = True
        for parent in {lease["parent"] for lease in self.leases.values()}:
            self.cancel_parent(parent)
        self.parents.clear()
        self.work.clear()
        self.calls.clear()
        for state in self.groups.values():
            state["active"].clear()
        return self.snapshot()

    def cancelled_references(self) -> list[list[Any]]:
        return [
            [lease["reference"]]
            for lease in self.leases.values()
            if lease["cancelled"] and lease["reference"] is not None
        ]


def create_coordinator(
    *,
    expected_tasks: int | None,
    source: Any = None,
    workspace_budget_bytes: int | None = None,
    resource_scope: RunResourceScope | None = None,
) -> Any:
    if source is not None:
        ray.get(source.cooperate.remote("configure", workspace_budget_bytes, resource_scope))
        return _SourceCoordinator(source)
    actor = ray.remote(num_cpus=0, max_restarts=0, max_task_retries=0)(TailCoordinator)
    return actor.remote(
        expected_tasks=expected_tasks,
        source=source,
        workspace_budget_bytes=workspace_budget_bytes,
        resource_scope=resource_scope,
    )


class _SourceMethod:
    def __init__(self, source: Any, method: str) -> None:
        self.source, self.method = source, method

    def remote(self, *args: Any) -> Any:
        return self.source.cooperate.remote(self.method, *args)


class _SourceCoordinator:
    """Reuse the source Actor's serial control group without another worker process."""

    def __init__(self, source: Any) -> None:
        self.source = source

    def __getattr__(self, name: str) -> _SourceMethod:
        if name in {
            "begin",
            "end",
            "capacity",
            "reserve",
            "remember",
            "valid",
            "started",
            "output",
            "received",
            "revoke_unstarted",
            "release",
            "forget_parent",
            "cancel_parent",
            "snapshot",
            "close",
            "cancelled_references",
            "register_work",
            "claim",
            "finish",
            "work_plan",
            "assign",
            "return_unstarted",
            "completed_work",
            "reclaimed_work",
            "helper_candidate_snapshot",
            "confirm_not_started",
            "parent_phase",
        }:
            return _SourceMethod(self.source, name)
        raise AttributeError(name)


def shutdown_coordinator(coordinator: Any) -> dict[str, Any]:
    try:
        references = ray.get(coordinator.cancelled_references.remote())
        if references:
            refs = [item[0] for item in references]
            _, pending = ray.wait(refs, num_returns=len(refs), timeout=10)
            if pending:
                raise ContractError("cooperative children did not stop after attempt cancellation")
        return dict(ray.get(coordinator.snapshot.remote()))
    finally:
        if not isinstance(coordinator, _SourceCoordinator):
            ray.kill(coordinator)


def _run_fragment(stage: Operator, *args: Any, **kwargs: Any) -> bytes | NotStartedRevoked:
    from recipe.common.core.work import stage_work_scope
    from recipe.executor.ray_data.cache_deletion import submit_work_cleanup

    context = current_correlation_context()
    with stage_work_scope(
        (stage,),
        run_id=None if context is None else context.run_id,
        submit_cleanup=submit_work_cleanup,
    ):
        return _run_fragment_inner(stage, *args, **kwargs)


def _run_fragment_inner(
    stage: Operator,
    payload: bytes,
    token: str,
    coordinator: Any,
    parent: str,
    indices: tuple[int, ...],
    *,
    setup: bool,
    max_failed_episode_ratio: float | None = None,
) -> bytes | NotStartedRevoked:
    task = ray.cloudpickle.loads(payload)
    if not isinstance(task, EpisodeTask):
        raise ContractError("cooperative input must be a complete Episode subset")
    memory = read_memory_headroom()
    if memory.pressured:
        context = current_correlation_context()
        _LOGGER.warning(
            "cooperative helper declined before execution run_id=%s stage=%s task_id=%s "
            "helper=%s reason=memory_pressure limit_bytes=%s available_bytes=%s margin_bytes=%s "
            "pid=%s hostname=%s episode_count=%s payload_bytes=%s setup=%s",
            None if context is None else context.run_id,
            stage.name,
            task.task_id,
            token,
            memory.limit_bytes,
            memory.available_bytes,
            memory.margin_bytes,
            os.getpid(),
            socket.gethostname(),
            len(task.episodes),
            len(payload),
            setup,
        )
        return NotStartedRevoked(token, reason="memory_pressure")
    if ray.get(coordinator.started.remote(token, len(payload))) is False:
        return NotStartedRevoked(token)
    if setup:
        initialize_stage(stage)

    def owned(item: EpisodeTask) -> Iterator[Episode]:
        if item is not task:
            raise ContractError("cooperative iterator received another helper Task")
        for index, episode in zip(indices, item.episodes, strict=True):
            if not ray.get(coordinator.claim.remote(parent, token, index)):
                continue
            yield episode
            ray.get(coordinator.finish.remote(parent, token, index))

    with stage.episode_iteration(owned), stage.episode_failure_budget(max_failed_episode_ratio):
        result = stage.process(task)
    if not isinstance(result, EpisodeTask):
        raise ContractError("Episode operator must preserve its Task result")
    completed = tuple(ray.get(coordinator.completed_work.remote(parent, token)))
    position = {index: offset for offset, index in enumerate(indices)}
    result = slice_task(result, tuple(position[index] for index in completed))
    result.task_id = task.task_id
    publisher = getattr(stage, "_dataset_media_publisher", None)
    if publisher is not None:
        publisher.publish_stage_media(result, stage_name=stage.name)
    result_payload = bytes(ray.cloudpickle.dumps((completed, result)))
    ray.get(coordinator.output.remote(token, len(result_payload)))
    return result_payload


def _remote_fragment(
    blueprint: bytes | ExtensionBlueprint,
    payload: bytes,
    token: str,
    coordinator: Any,
    context: CorrelationContext | None,
    parent: str,
    indices: tuple[int, ...],
    max_failed_episode_ratio: float | None = None,
) -> bytes | NotStartedRevoked:
    stage = load_stage_blueprint(blueprint)
    with nullcontext() if context is None else bind_log_context(context):
        return _run_fragment(
            stage,
            payload,
            token,
            coordinator,
            parent,
            indices,
            setup=True,
            max_failed_episode_ratio=max_failed_episode_ratio,
        )


_FRAGMENT_TASK = ray.remote(max_retries=0, retry_exceptions=False)(_remote_fragment)


class TailRuntime:
    """One physical group call retains its parent and delegates only unstarted Episodes."""

    def __init__(
        self,
        *,
        coordinator: Any,
        group: str,
        cap: int,
        resources: Mapping[str, Any],
        blueprints: Mapping[str, bytes | ExtensionBlueprint],
        resource_scope: RunResourceScope | None = None,
    ) -> None:
        self.coordinator = coordinator
        self.group = group
        self.cap = cap
        self.resources = dict(resources)
        self.blueprints = dict(blueprints)
        self.resource_scope = resource_scope
        self.call: str | None = None
        self.pressure: MemoryPressureGate | None = None

    @contextmanager
    def batch(self, count: int) -> Iterator[None]:
        self.call = ray.get(
            self.coordinator.begin.remote(self.group, count, self.cap, self.resources)
        )
        try:
            yield
        finally:
            ray.get(self.coordinator.end.remote(self.call))
            self.call = None

    def process(self, stage: Stage[Any, Any], task: object) -> object:
        if (
            not isinstance(stage, Operator)
            or not isinstance(task, EpisodeTask)
            or self.call is None
        ):
            return stage.process(task)
        session = _EpisodeSession(self, stage, task)
        try:
            with stage.episode_iteration(session.iterate):
                result = stage.process(task)
            if not isinstance(result, EpisodeTask):
                raise ContractError("Episode operator did not preserve the parent Task")
            session.drain()
            if not session.completed:
                return result
            ray.get(self.coordinator.parent_phase.remote(session.parent, "merging"))
            merged = merge_fragments(task, result, session.completed)
            session.release()
            return merged
        except BaseException:
            session.stop()
            if session.registration_attempted:
                ray.get(self.coordinator.cancel_parent.remote(session.parent))
            raise
        finally:
            session.stop()
            if session.registration_attempted:
                ray.get(self.coordinator.forget_parent.remote(session.parent))


class _EpisodeSession:
    def __init__(self, runtime: TailRuntime, stage: Operator, task: EpisodeTask) -> None:
        self.runtime, self.stage, self.task = runtime, stage, task
        self.parent = uuid.uuid4().hex
        self.pending: dict[Any, tuple[str, tuple[int, ...]]] = {}
        self.completed: list[tuple[tuple[int, ...], EpisodeTask]] = []
        self.local_indices: list[int] = []
        self.received_tokens: list[str] = []
        self.next_probe = 0.0
        self.next_reclaim_probe = time.monotonic() + _HELPER_START_TIMEOUT_S
        self.context = current_correlation_context()
        self.ownership_lock = threading.Lock()
        self.cursor = 0
        self.running: int | None = None
        self.registered = False
        self.registration_attempted = False
        self.thread: threading.Thread | None = None
        self.stopping = threading.Event()
        self.local_finished = threading.Event()
        self.progress = threading.Event()
        self.dispatch_finished = threading.Event()
        self.error: BaseException | None = None

    def iterate(self, task: EpisodeTask) -> Iterator[Episode]:
        if task is not self.task:
            raise ContractError("cooperative iterator received another parent Task")
        owner = self.runtime.coordinator
        for index, episode in enumerate(task.episodes):
            with self.ownership_lock:
                if self.error is not None:
                    raise self.error
                self.cursor = index
                if self.registered and not ray.get(
                    owner.claim.remote(self.parent, self.parent, index)
                ):
                    continue
                self.running = index
                if self.thread is None and len(task.episodes) > 1:
                    self.thread = threading.Thread(
                        target=self._pump, name="cooperative-tail-dispatch", daemon=True
                    )
                    self.thread.start()
            yield episode
            with self.ownership_lock:
                self.local_indices.append(index)
                if self.registered:
                    ray.get(owner.finish.remote(self.parent, self.parent, index))
                self.running = None
                self.cursor = index + 1

    def activate(self, start: int) -> None:
        if len(self.task.episodes) - start < 2:
            return
        if self.runtime.pressure is None:
            self.runtime.pressure = MemoryPressureGate()
        if self.runtime.pressure.pressured():
            return
        self.registration_attempted = True
        registered = ray.get(
            self.runtime.coordinator.register_work.remote(
                self.runtime.call,
                self.parent,
                self.task.task_id,
                self.stage.name,
                tuple(range(start, len(self.task.episodes))),
                self.running,
            )
        )
        self.registered = bool(registered)
        if self.registered:
            self.next_probe = 0

    def _pump(self) -> None:
        with nullcontext() if self.context is None else bind_log_context(self.context):
            self._dispatch_until_stopped()

    def _dispatch_until_stopped(self) -> None:
        try:
            # Fast operators finish without creating helpers or serializing their input.
            while not self.stopping.wait(0.05):
                if not self.registered:
                    if time.monotonic() < self.next_probe:
                        continue
                    self.next_probe = time.monotonic() + 1
                    with self.ownership_lock:
                        if self.local_finished.is_set():
                            return
                        self.activate(self.cursor)
                    if not self.registered:
                        continue
                self.receive(timeout=0)
                self.reclaim()
                if time.monotonic() >= self.next_probe:
                    self.next_probe = time.monotonic() + 1
                    if (
                        self.local_finished.is_set()
                        and not self.pending
                        and not ray.get(self.runtime.coordinator.reclaimed_work.remote(self.parent))
                    ):
                        return
                    self.dispatch()
        except BaseException as error:
            self.error = error
            # Cancellation belongs to the parent exception path after this thread joins.
        finally:
            self.dispatch_finished.set()
            self.progress.set()

    def dispatch(self) -> None:
        runtime = self.runtime
        if runtime.pressure is not None and runtime.pressure.pressured():
            return
        slots = ray.get(
            runtime.coordinator.capacity.remote(
                runtime.call,
                self.parent,
                self.task.task_id,
                self.stage.name,
                len(self.local_indices),
                len(self.task.episodes),
                0,
            )
        )
        if not slots:
            return
        donors = ray.get(runtime.coordinator.work_plan.remote(self.parent))
        for donor, pending, retain in donors:
            eligible = tuple(
                i
                for i in pending
                if self.task.episodes[i].is_active
                or self.stage.MATERIALIZE_FILTERED
                and self.task.episodes[i].terminal_outcome.value == "filtered"
            )
            width = max(1, math.ceil(len(eligible) / (slots + 1)))
            # All dispatches use original Stage inputs; a running Episode is never copied.
            for offset in range(max(retain, width), len(eligible), width):
                if self.stopping.is_set() or not slots:
                    return
                indices = eligible[offset : offset + width]
                if not self.submit(donor, indices):
                    break
                slots -= 1
            # A donor already calculating an Episode can give away its final queued member.
            if len(eligible) == 1 and not retain and slots and self.submit(donor, eligible):
                slots -= 1

    def submit(self, donor: str, indices: tuple[int, ...]) -> bool:
        runtime = self.runtime
        # A stale plan must not serialize a member the local operator is now mutating.
        with self.ownership_lock:
            if donor in (self.parent, "reclaimed") and (
                self.running in indices or set(indices).intersection(self.local_indices)
            ):
                return False
            payload = bytes(ray.cloudpickle.dumps(slice_task(self.task, indices)))
            grant = ray.get(
                runtime.coordinator.assign.remote(self.parent, donor, indices, 4 * len(payload))
            )
        if grant is None:
            return False
        token, node_id = grant
        reference = _FRAGMENT_TASK.options(
            **runtime.resources,
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id, soft=False),
        ).remote(
            runtime.blueprints[self.stage.name],
            payload,
            token,
            runtime.coordinator,
            self.context,
            self.parent,
            indices,
            self.stage._max_failed_episode_ratio,
        )
        self.pending[reference] = token, indices
        ray.get(runtime.coordinator.remember.remote(token, [reference]))
        _LOGGER.info(
            "cooperative Episode work assigned run_group=%s stage=%s task_id=%s "
            "episodes=%s donor=%s helper=%s",
            runtime.group,
            self.stage.name,
            self.task.task_id,
            len(indices),
            donor,
            token,
        )
        return True

    def receive(self, *, timeout: float) -> None:
        if not self.pending:
            return
        ready, _ = ray.wait(list(self.pending), timeout=timeout, num_returns=1, fetch_local=False)
        for reference in ready:
            token, _ = self.pending[reference]
            try:
                payload = ray.get(reference)
            except Exception as error:
                if self.runtime.resource_scope is not None and isinstance(
                    error, ray.exceptions.TaskCancelledError
                ):
                    ray.get(self.runtime.coordinator.confirm_not_started.remote(self.parent, token))
                    del self.pending[reference]
                    self.progress.set()
                    continue
                failure = find_ray_worker_failure(error)
                if failure is None:
                    raise
                raise WorkerExecutionError(
                    str(failure),
                    backend_error_type=type(failure).__name__,
                    run_id=None if self.context is None else self.context.run_id,
                    stage_names=(self.stage.name,),
                ) from error
            if isinstance(payload, NotStartedRevoked):
                if payload.token != token:
                    raise ContractError("helper rejection belongs to another authorization")
                ray.get(
                    self.runtime.coordinator.confirm_not_started.remote(
                        self.parent, token, payload.reason
                    )
                )
                _LOGGER.info(
                    "cooperative helper returned unstarted work run_group=%s stage=%s task_id=%s "
                    "helper=%s reason=%s episodes=%s",
                    self.runtime.group,
                    self.stage.name,
                    self.task.task_id,
                    token,
                    payload.reason,
                    len(self.pending[reference][1]),
                )
                del self.pending[reference]
                self.progress.set()
                continue
            indices, result = ray.cloudpickle.loads(payload)
            owned = tuple(
                ray.get(self.runtime.coordinator.completed_work.remote(self.parent, token))
            )
            if (
                tuple(indices) != owned
                or not isinstance(result, EpisodeTask)
                or result.task_id != self.task.task_id
                or tuple(ep.ref for ep in result.episodes)
                != tuple(self.task.episodes[i].ref for i in owned)
            ):
                raise ContractError("cooperative result differs from assigned Episode coverage")
            ray.get(self.runtime.coordinator.received.remote(token, len(owned)))
            del self.pending[reference]
            self.completed.append((owned, result))
            self.received_tokens.append(token)
            self.progress.set()

    def reclaim(self) -> None:
        if not self.pending or time.monotonic() < self.next_reclaim_probe:
            return
        self.next_reclaim_probe = time.monotonic() + 1
        owner = self.runtime.coordinator
        revoked = set(
            ray.get(owner.revoke_unstarted.remote([token for token, _ in self.pending.values()]))
        )
        if not revoked:
            return
        ray.get(owner.return_unstarted.remote(self.parent, list(revoked)))
        for reference, (token, _) in list(self.pending.items()):
            if token in revoked:
                del self.pending[reference]
        self.progress.set()

    def drain(self) -> None:
        with self.ownership_lock:
            self.local_finished.set()
            if not self.registered:
                self.stopping.set()
        if self.thread is None:
            return
        if not self.registered:
            self.thread.join()
            if self.error is not None:
                raise self.error
            return
        owner = self.runtime.coordinator
        ray.get(owner.parent_phase.remote(self.parent, "waiting"))
        while True:
            self.progress.clear()
            if self.error is not None:
                raise self.error
            self.process_reclaimed()
            if self.dispatch_finished.is_set():
                break
            self.progress.wait()
        self.thread.join()
        if self.error is not None:
            raise self.error
        self.process_reclaimed()
        coverage = [*self.local_indices, *(i for indices, _ in self.completed for i in indices)]
        if sorted(coverage) != list(range(len(self.task.episodes))):
            raise ContractError("cooperative assembly does not exactly cover the original Task")

    def process_reclaimed(self) -> None:
        owner = self.runtime.coordinator
        reclaimed = tuple(ray.get(owner.reclaimed_work.remote(self.parent)))
        if reclaimed:
            subset = slice_task(self.task, reclaimed)
            completed = []

            def owned(item: EpisodeTask) -> Iterator[Episode]:
                for index, episode in zip(reclaimed, item.episodes, strict=True):
                    with self.ownership_lock:
                        if not ray.get(owner.claim.remote(self.parent, "reclaimed", index)):
                            continue
                        self.running = index
                    yield episode
                    with self.ownership_lock:
                        ray.get(owner.finish.remote(self.parent, "reclaimed", index))
                        completed.append(index)
                        self.running = None

            with self.stage.episode_iteration(owned):
                result = self.stage.process(subset)
            if not isinstance(result, EpisodeTask):
                raise ContractError("local fallback did not preserve Episode Task")
            if completed:
                positions = {index: offset for offset, index in enumerate(reclaimed)}
                result = slice_task(result, tuple(positions[index] for index in completed))
                self.completed.append((tuple(completed), result))
            ray.get(owner.parent_phase.remote(self.parent, "waiting"))

    def stop(self) -> None:
        self.stopping.set()
        if self.thread is not None:
            self.thread.join()

    def release(self) -> None:
        for token in self.received_tokens:
            ray.get(self.runtime.coordinator.release.remote(token))
