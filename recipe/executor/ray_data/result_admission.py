"""Ray 2.58 terminal Task admission before acquiring a compute slot."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Any

from ray._private.state import available_resources_per_node
from ray.util.placement_group import (
    placement_group,
    placement_group_table,
    remove_placement_group,
)

_INSTALL_LOCK = Lock()


@dataclass
class NodeOutputAdmission:
    owners: dict[str, Any]
    rows: int
    resources: dict[str, Any]
    candidates: list[str] = field(default_factory=list)
    pending: Any = None
    pending_node: str | None = None
    pending_since: float = 0.0
    granted: tuple[str, str] | None = None
    active: tuple[str, str] | None = None
    cursor: int = 0
    placements: dict[tuple[str, str], Any] = field(default_factory=dict, repr=False)
    placement_ready: Any = None

    def _requirements(self) -> dict[str, float]:
        requirements = dict(self.resources.get("resources", {}))
        for argument, resource, default in (
            ("num_cpus", "CPU", 1),
            ("num_gpus", "GPU", 0),
            ("memory", "memory", 0),
        ):
            value = self.resources.get(argument, default)
            if value:
                requirements[resource] = value
        return requirements

    def _fits(self, available: dict[str, float]) -> bool:
        return all(available.get(key, 0) >= value for key, value in self._requirements().items())

    def ready(self) -> bool:
        import ray

        if self.granted is not None:
            if self.placement_ready is None:
                return True
            ready, _ = ray.wait([self.placement_ready], timeout=0)
            if ready:
                ray.get(self.placement_ready)
                return True
            group = self.placements[self.granted]
            state = placement_group_table(group)["state"]
            if state not in {"PENDING", "PREPARED", "CREATED", "RESCHEDULING"}:
                raise RuntimeError(f"terminal placement is {state} node_id={self.granted[0]}")
            if state == "PENDING" and not self._fits(
                available_resources_per_node().get(self.granted[0], {})
            ):
                # No Task was submitted: discard a reservation overtaken by an Actor.
                self.release(self.granted)
            else:
                return False
        if not self.candidates:
            self.candidates = [
                node["NodeID"]
                for node in ray.nodes()
                if node["Alive"] and node["NodeID"] in self.owners and self._fits(node["Resources"])
            ]
            if not self.candidates:
                raise RuntimeError("no eligible terminal result node satisfies Stage resources")
        if self.pending is not None:
            ready, _ = ray.wait([self.pending], timeout=0)
            if not ready:
                if monotonic() - self.pending_since > 30:
                    raise TimeoutError(
                        f"result admission RPC timed out node_id={self.pending_node}"
                    )
                return False
            pending, self.pending = self.pending, None
            try:
                lease = ray.get(pending)
            except ValueError as error:
                assert self.pending_node is not None
                self.candidates.remove(self.pending_node)
                if not self.candidates:
                    raise ValueError(
                        f"terminal batch cannot fit any eligible result node rows={self.rows} "
                        f"last_node_id={self.pending_node}: {error}"
                    ) from error
                lease = None
            if lease is not None:
                assert self.pending_node is not None
                self.granted = (self.pending_node, lease[0])
                if not self._requirements():
                    return True
                if self._fits(available_resources_per_node().get(self.pending_node, {})):
                    try:
                        group = placement_group(
                            [self._requirements()],
                            strategy="STRICT_PACK",
                            bundle_label_selector=[{"ray.io/node-id": self.pending_node}],
                        )
                        self.placements[self.granted] = group
                        self.placement_ready = group.ready()
                    except BaseException:
                        self.release(self.granted)
                        raise
                    return False
                self.release(self.granted)
        available = available_resources_per_node()
        for _ in self.candidates:
            node = self.candidates[self.cursor % len(self.candidates)]
            self.cursor += 1
            if self._fits(available.get(node, {})):
                self.pending_node = node
                self.pending = self.owners[node].reserve_work.remote(self.rows)
                self.pending_since = monotonic()
                break
        return False

    def __call__(self) -> dict[str, Any]:
        from ray.util.scheduling_strategies import (
            NodeAffinitySchedulingStrategy,
            PlacementGroupSchedulingStrategy,
        )

        if self.active is None:
            # Ray also inspects remote args when constructing issue detectors.
            # Inspection must neither acquire credit nor choose a placement.
            return {}
        group = self.placements.get(self.active)
        strategy = (
            PlacementGroupSchedulingStrategy(group, placement_group_bundle_index=0)
            if group is not None
            else NodeAffinitySchedulingStrategy(self.active[0], soft=False)
        )
        return {"scheduling_strategy": strategy}

    def release(self, lease: tuple[str, str]) -> None:
        import ray

        try:
            ray.get(self.owners[lease[0]].release_work.remote(lease[1]), timeout=10)
        finally:
            if self.granted == lease:
                self.granted = None
                self.placement_ready = None
            group = self.placements.get(lease)
            if group is not None:
                remove_placement_group(group)
                self.placements.pop(lease, None)

    def close(self) -> None:
        import ray

        leases = dict.fromkeys(self.placements)
        if self.granted is not None:
            leases[self.granted] = None
        failures: list[tuple[str | None, Exception]] = []
        if self.pending is not None:
            # The control RPC is finite; drain it so a granted but unused lease
            # cannot outlive the operator's final input.
            try:
                lease = ray.get(self.pending, timeout=10)
                self.pending = None
                if lease is not None:
                    assert self.pending_node is not None
                    leases[(self.pending_node, lease[0])] = None
            except Exception as error:
                failures.append((self.pending_node, error))
        for reserved in leases:
            try:
                self.release(reserved)
            except Exception as error:
                failures.append((reserved[0], error))
        if failures:
            nodes = ",".join(str(node) for node, _ in failures)
            raise RuntimeError(f"terminal admission cleanup failed node_ids={nodes}") from failures[
                0
            ][1]


def install_result_admission() -> None:
    """Leave other Ray operators untouched; reservations belong to each operator."""
    import ray
    from ray.data._internal.execution.operators.task_pool_map_operator import TaskPoolMapOperator

    if ray.__version__ != "2.58.0":
        raise RuntimeError("terminal result admission requires Ray 2.58.0")
    with _INSTALL_LOCK:
        if getattr(TaskPoolMapOperator, "_recipe_result_admission", False):
            return
        original_can_add = TaskPoolMapOperator.can_add_input
        original_schedule = TaskPoolMapOperator._try_schedule_task
        original_kwargs = TaskPoolMapOperator.get_map_task_kwargs
        original_submit = TaskPoolMapOperator._submit_data_task
        original_shutdown = TaskPoolMapOperator._do_shutdown

        def admission(op: Any) -> NodeOutputAdmission | None:
            def find(fn: Any) -> NodeOutputAdmission | None:
                if isinstance(fn, NodeOutputAdmission):
                    return fn
                for value in getattr(fn, "__defaults__", None) or ():
                    if callable(value):
                        found = find(value)
                        if found is not None:
                            return found
                return None

            # Ray's ConfigureMapTaskMemoryRule wraps remote-args callbacks.
            return find(op._ray_remote_args_fn)

        def can_add(op: Any) -> bool:
            if not original_can_add(op):
                return False
            gate = admission(op)
            return gate is None or gate.ready()

        def schedule(op: Any, bundle: Any, strict: bool) -> Any:
            gate = admission(op)
            if gate is None:
                return original_schedule(op, bundle, strict)
            if gate.granted is None:
                raise RuntimeError("terminal input arrived without admission credit")
            lease = gate.granted
            gate.active, gate.granted = lease, None
            try:
                return original_schedule(op, bundle, strict)
            except BaseException:
                gate.release(lease)
                raise
            finally:
                gate.active = None

        def kwargs(op: Any) -> dict[str, Any]:
            values: dict[str, Any] = original_kwargs(op)
            gate = admission(op)
            if gate is not None:
                values["recipe_result_lease"] = gate.active
            return values

        def submit(
            op: Any, gen: Any, inputs: Any, task_done_callback: Callable[[], None] | None = None
        ) -> Any:
            gate = admission(op)
            if gate is None:
                return original_submit(op, gen, inputs, task_done_callback)
            lease = gate.active
            assert lease is not None

            def done() -> None:
                try:
                    if task_done_callback is not None:
                        task_done_callback()
                finally:
                    gate.release(lease)

            return original_submit(op, gen, inputs, done)

        def shutdown(op: Any, force: bool = False) -> Any:
            try:
                return original_shutdown(op, force)
            finally:
                gate = admission(op)
                if gate is not None:
                    gate.close()

        TaskPoolMapOperator.can_add_input = can_add
        TaskPoolMapOperator._try_schedule_task = schedule
        TaskPoolMapOperator.get_map_task_kwargs = kwargs
        TaskPoolMapOperator._submit_data_task = submit
        TaskPoolMapOperator._do_shutdown = shutdown
        TaskPoolMapOperator._recipe_result_admission = True
