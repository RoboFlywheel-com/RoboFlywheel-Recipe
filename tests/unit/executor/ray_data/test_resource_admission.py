from __future__ import annotations

import logging
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import ray

from recipe.common.core.errors import ConfigurationError
from recipe.executor.ray_data.resource_admission import (
    RunMapAdmission,
    install_run_resource_admission,
)
from recipe.executor.ray_data.result_admission import NodeOutputAdmission
from recipe.executor.ray_data.run_resources import RunResourceBroker, RunResourceScope

NODE = "a" * 56


@pytest.mark.parametrize("actor", [False, True])
def test_output_placement_reservation_is_used_by_task_not_actor_setup(actor):
    output = NodeOutputAdmission({}, 1, {"num_cpus": 1})
    output.active = NODE, "lease"
    placement = SimpleNamespace()
    output.placements[output.active] = placement
    gate = RunMapAdmission(
        RunResourceScope(None, "stage2", "1", "writer"), {}, output=output, actor=actor
    )
    assert gate() == {}
    gate.active = gate.resident_active = {"node_id": NODE}
    strategy = gate()["scheduling_strategy"]
    if actor:
        assert strategy.node_id == NODE
    else:
        assert strategy.placement_group is placement
        assert strategy.placement_group_bundle_index == 0


class Ref(Future):
    def future(self):
        return self


class Remote:
    def __init__(self, core):
        self.core = core
        self.watchers = []
        if not isinstance(core, RunResourceBroker):
            return
        advance = core._advance_progress

        def changed(*args, **kwargs):
            result = advance(*args, **kwargs)
            waiting, self.watchers = self.watchers, []
            for scope, revision, future in waiting:
                if future.done():
                    continue
                current = core.progress(scope)
                if current["closed"] or current["revision"] != revision:
                    future.set_result(current)
                else:
                    self.watchers.append((scope, revision, future))
            return result

        core._advance_progress = changed

    def __getattr__(self, name):
        def call(*args, **kwargs):
            future = Ref()
            try:
                if name == "wait_progress":
                    scope, revision = args
                    assert revision >= 0
                    current = self.core.progress(scope)
                    if current["closed"] or current["revision"] != revision:
                        future.set_result(current)
                    else:
                        self.watchers.append((scope, revision, future))
                else:
                    future.set_result(getattr(self.core, name)(*args, **kwargs))
            except BaseException as error:
                future.set_exception(error)
            return future

        return SimpleNamespace(remote=call)


@pytest.fixture
def rpc(monkeypatch):
    monkeypatch.setattr(
        ray, "get", lambda value, **kwargs: value.result() if isinstance(value, Future) else value
    )
    monkeypatch.setattr(
        ray,
        "wait",
        lambda refs, **kwargs: (
            [ref for ref in refs if not isinstance(ref, Future) or ref.done()],
            [],
        ),
    )
    monkeypatch.setattr(ray, "cancel", lambda ref, **kwargs: ref.cancel())
    core = RunResourceBroker({NODE: {"CPU": 4, "GPU": 1}})
    return core, Remote(core)


def scope_group(remote, generation="1", group="work"):
    return RunResourceScope(remote, "stage2", generation, group)


@pytest.mark.parametrize(
    ("free_cpu", "reason"), [(1, "drain_headroom"), (2, "awaiting_caller_retry")]
)
def test_helper_wait_reason_distinguishes_drain_reservation_from_ready_retry(free_cpu, reason):
    available = {NODE: {"CPU": 1}}
    core = RunResourceBroker({NODE: {"CPU": 4}}, lambda: available)
    scope = {"phase": "stage1", "generation": "stage1", "group": "work"}
    core.register_group(scope, 4, {"CPU": 1})
    core.register_group({**scope, "group": "drain"}, 1, {"CPU": 1}, role="drain")
    assert core.request(scope, "helper", "helper") is None
    available[NODE]["CPU"] = free_cpu
    assert core.snapshot()["pending_reasons"] == {reason: 1}
    assert core.helper_spare(scope) == (free_cpu == 2)
    assert (core.request(scope, "helper", "helper") is not None) == (free_cpu == 2)


def test_map_gate_uses_real_work_and_shares_slots_across_generations(rpc):
    core, remote = rpc
    first = scope_group(remote)
    core.register_group(first.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
    other = first.for_generation("2")
    core.register_group(other.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
    a = RunMapAdmission(first, {"num_cpus": 1, "num_gpus": 0.5})
    b = RunMapAdmission(other, {"num_cpus": 1, "num_gpus": 0.5})
    assert a() == {}
    assert core.snapshot()["grant_count"] == 0
    assert not a.ready("actual-bundle")
    assert a.ready("actual-bundle")
    granted = a.activate()
    assert core.started(granted["token"])
    assert not b.ready("next-bundle")
    assert not b.ready("next-bundle")
    a.finish(granted)
    a.finish(granted)  # Completion and Ray's callback may race; release is once.
    assert not b.ready("next-bundle")
    assert b.ready("next-bundle")
    b.finish(b.activate())
    a.close()
    b.close()
    assert core.snapshot()["grant_count"] == 0


def test_map_gate_releases_unused_output_credit_when_compute_cannot_fit(rpc):
    core, remote = rpc
    scope = scope_group(remote)
    busy = RunResourceScope(remote, "stage1", "stage1", "busy")
    core.register_group(busy.as_dict(), 1, {"num_cpus": 1, "num_gpus": 1})
    core.register_group(scope.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
    held = core.request(busy.as_dict(), "busy", "task")
    core.submitted(held["token"])
    core.started(held["token"])
    released = []

    class Output:
        granted = None
        active = None

        def __call__(self):
            from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

            return {
                "scheduling_strategy": NodeAffinitySchedulingStrategy(self.active[0], soft=False)
            }

        def ready(self):
            self.granted = NODE, "memory"
            return True

        def release(self, value):
            released.append(value)

        def close(self):
            pass

    output = Output()
    gate = RunMapAdmission(scope, {"num_cpus": 1, "num_gpus": 0.5}, output=output)
    assert not gate.ready("bundle")
    assert not gate.ready("bundle")
    assert released == [(NODE, "memory")] and output.granted is None
    core.confirm_terminal(held["token"])
    assert not gate.ready("bundle")
    assert gate.ready("bundle")
    grant = gate.activate()
    assert gate()["scheduling_strategy"].node_id == NODE
    gate.finish(grant, output.active)
    gate.finish(grant, output.active)
    assert released == [(NODE, "memory"), (NODE, "memory")]
    gate.close()


def test_denied_map_request_can_retarget_after_releasing_output_credit(rpc):
    other_node = "b" * 56
    core = RunResourceBroker({NODE: {"CPU": 4, "GPU": 1}, other_node: {"CPU": 4, "GPU": 1}})
    remote = Remote(core)
    scope = scope_group(remote)
    busy = RunResourceScope(remote, "stage1", "stage1", "busy")
    core.register_group(busy.as_dict(), 1, {"num_cpus": 1, "num_gpus": 1})
    core.register_group(scope.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
    held = core.request(busy.as_dict(), "busy", "task", node_hint=NODE)
    core.submitted(held["token"])
    core.started(held["token"])

    class Output:
        granted = None
        active = None

        def __init__(self):
            self.nodes = iter((NODE, other_node))
            self.released = []

        def ready(self):
            if self.granted is None:
                self.granted = next(self.nodes), "memory"
            return True

        def release(self, value):
            self.released.append(value)

        def close(self):
            pass

    output = Output()
    gate = RunMapAdmission(scope, {"num_cpus": 1, "num_gpus": 0.5}, output=output)
    assert not gate.ready("bundle")
    assert not gate.ready("bundle")
    assert output.released == [(NODE, "memory")]
    assert not gate.ready("bundle")
    assert gate.ready("bundle")
    grant = gate.activate()
    assert grant["node_id"] == other_node
    assert core.grant_state(held["token"]) == "started"
    gate.finish(grant, output.active)
    core.confirm_terminal(held["token"])
    gate.close()
    assert core.snapshot()["pending_count"] == 0
    assert core.snapshot()["grant_count"] == 0


@pytest.mark.parametrize("health_check_retry", [False, True])
def test_retarget_denial_waits_for_capacity_or_sdk_health_check(rpc, health_check_retry):
    other_node = "b" * 56
    core = RunResourceBroker({NODE: {"CPU": 4, "GPU": 1}, other_node: {"CPU": 4, "GPU": 1}})
    remote = Remote(core)
    scope = scope_group(remote)
    busy = RunResourceScope(remote, "stage1", "stage1", "busy")
    core.register_group(busy.as_dict(), 2, {"num_cpus": 1, "num_gpus": 1})
    core.register_group(scope.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
    held = []
    for node in (NODE, other_node):
        grant = core.request(busy.as_dict(), node, "task", node_hint=node)
        core.submitted(grant["token"])
        core.started(grant["token"])
        held.append(grant)

    class Output:
        granted = None
        active = None

        def __init__(self):
            self.acquisitions = 0
            self.released = []

        def ready(self):
            if self.granted is None:
                self.granted = (NODE, other_node)[self.acquisitions % 2], "memory"
                self.acquisitions += 1
            return True

        def release(self, value):
            self.released.append(value)

        def close(self):
            pass

    class Progress:
        health_checks = 0

        def __init__(self):
            self.observe()

        def observe(self):
            self.observed_revision = core.progress(scope.as_dict())["revision"]

        @property
        def resource_revision(self):
            return self.observed_revision, self.health_checks

    output, progress = Output(), Progress()
    gate = RunMapAdmission(
        scope, {"num_cpus": 1, "num_gpus": 0.5}, output=output, sdk_progress=progress
    )
    for _ in range(2):
        assert not gate.ready("bundle")
    progress.observe()
    for _ in range(2):
        assert not gate.ready("bundle")
    assert output.acquisitions == 2
    assert output.released == [(NODE, "memory"), (other_node, "memory")]
    before = core.progress(scope.as_dict())["revision"]
    for _ in range(20):
        assert not gate.ready("bundle")
    progress.observe()
    for _ in range(20):
        assert not gate.ready("bundle")
    assert core.progress(scope.as_dict())["revision"] == before
    assert output.acquisitions == 2
    assert core.snapshot()["pending_count"] == 1
    released_index = 0
    if health_check_retry:
        progress.health_checks += 1
        for _ in range(2):
            assert not gate.ready("bundle")
        assert output.acquisitions == 3
        progress.observe()
        for _ in range(20):
            assert not gate.ready("bundle")
        assert output.acquisitions == 3
        released_index = 1
    core.confirm_terminal(held[released_index]["token"])
    progress.observe()
    assert not gate.ready("bundle")
    assert gate.ready("bundle")
    grant = gate.activate()
    assert grant["node_id"] == (NODE, other_node)[released_index]
    gate.finish(grant, output.active)
    core.confirm_terminal(held[1 - released_index]["token"])
    gate.close()
    assert core.snapshot()["pending_count"] == 0
    assert core.snapshot()["grant_count"] == 0


def test_competing_graph_retargets_do_not_wake_each_other_without_capacity_progress(rpc):
    other_node = "b" * 56
    core = RunResourceBroker({NODE: {"CPU": 4, "GPU": 1}, other_node: {"CPU": 4, "GPU": 1}})
    remote = Remote(core)
    busy = RunResourceScope(remote, "stage1", "stage1", "busy")
    core.register_group(busy.as_dict(), 2, {"num_cpus": 1, "num_gpus": 1})
    held = [
        core.request(busy.as_dict(), node, "task", node_hint=node) for node in (NODE, other_node)
    ]
    for grant in held:
        core.submitted(grant["token"])
        core.started(grant["token"])

    class Output:
        granted = None
        active = None

        def __init__(self):
            self.acquisitions = 0

        def ready(self):
            if self.granted is None:
                self.granted = (NODE, other_node)[self.acquisitions % 2], "memory"
                self.acquisitions += 1
            return True

        def release(self, value):
            pass

        def close(self):
            pass

    gates = []
    for generation in ("1", "2"):
        scope = scope_group(remote, generation)
        core.register_group(scope.as_dict(), 1, {"num_cpus": 1, "num_gpus": 0.5})
        gates.append(
            RunMapAdmission(
                scope,
                {"num_cpus": 1, "num_gpus": 0.5},
                output=Output(),
                sdk_progress=SimpleNamespace(resource_revision=(None, 0)),
            )
        )

    def denied_round():
        for gate in gates:
            gate.sdk_progress.resource_revision = (
                core.progress(gate.scope.as_dict())["revision"],
                0,
            )
            assert not gate.ready("bundle")
            assert not gate.ready("bundle")

    for _ in range(4):
        denied_round()
    before = core.progress(gates[0].scope.as_dict())["revision"]
    acquisitions = [gate.output.acquisitions for gate in gates]
    for _ in range(100):
        denied_round()
    assert [gate.output.acquisitions for gate in gates] == acquisitions
    assert core.progress(gates[0].scope.as_dict())["revision"] == before
    assert core.snapshot()["pending_count"] == 2
    assert all(core.grant_state(grant["token"]) == "started" for grant in held)
    core.confirm_terminal(held[0]["token"])
    for gate in gates:
        gate.sdk_progress.resource_revision = (
            core.progress(gate.scope.as_dict())["revision"],
            0,
        )
        assert not gate.ready("bundle")
        assert gate.ready("bundle")
        grant = gate.activate()
        gate.finish(grant, gate.output.active)
        gate.close()
    core.confirm_terminal(held[1]["token"])
    assert core.snapshot()["pending_count"] == 0
    assert core.snapshot()["grant_count"] == 0


def test_map_gate_retries_pending_writer_on_new_output_node(rpc):
    other_node = "b" * 56
    core = RunResourceBroker({node: {"CPU": 1} for node in (NODE, other_node)})
    remote = Remote(core)
    writer = scope_group(remote, group="writer")
    core.register_group(writer.as_dict(), 2, {"num_cpus": 1}, role="drain")
    busy = core.request(writer.as_dict(), "busy", "drain", node_hint=NODE)
    core.submitted(busy["token"])
    core.started(busy["token"])
    released = []
    offers = iter(((NODE, "first"), (other_node, "second")))

    class Output:
        granted = None
        active = None

        def ready(self):
            if self.granted is None:
                self.granted = next(offers)
            return True

        def release(self, value):
            released.append(value)

        def close(self):
            pass

    output = Output()
    gate = RunMapAdmission(writer, {"num_cpus": 1}, output=output, kind="drain")
    assert not gate.ready("bundle")
    assert not gate.ready("bundle")
    assert released == [(NODE, "first")]
    assert core.snapshot()["pending_count"] == 1
    with pytest.raises(ConfigurationError, match="pending resource request changed requirements"):
        core.request(writer.as_dict(), "bundle", "drain", {"num_cpus": 0.5}, other_node)

    assert not gate.ready("bundle")
    assert gate.ready("bundle")
    grant = gate.activate()
    assert grant["node_id"] == output.active[0] == other_node
    assert core.snapshot()["pending_count"] == 0
    with pytest.raises(ConfigurationError, match="resource request identity reused"):
        core.request(writer.as_dict(), "bundle", "drain", node_hint=NODE)
    gate.finish(grant, output.active)
    assert released == [(NODE, "first"), (other_node, "second")]
    assert core.confirm_terminal(busy["token"])
    gate.close()
    assert core.snapshot()["grant_count"] == 0


class Bundle:
    blocks = (object(),)

    def __init__(self, name):
        self.name = name

    def size_bytes(self):
        return 123


class Bundler:
    def __init__(self):
        self.items = deque()
        self.finalized = False

    def num_blocks(self):
        return len(self.items)

    def has_next(self):
        return self.finalized and bool(self.items)

    def get_next_with_original(self):
        bundle = self.items.popleft()
        return bundle, (bundle,)

    def finalize(self):
        self.finalized = True


class FakeTaskOperator:
    def __init__(self, gate):
        self._ray_remote_args_fn = gate
        self._block_ref_bundler = Bundler()
        self._metrics = SimpleNamespace(
            on_input_queued=lambda *a, **k: None, on_input_dequeued=lambda *a, **k: None
        )
        self._inputs_complete = False
        self._next_data_task_idx = 0
        self.id = "map"
        self.scheduled = []
        self.active = []

    def _try_schedule_task(self, bundle, strict):
        completed = Future()
        gen = SimpleNamespace(completed=lambda: completed)
        self.scheduled.append((bundle, self.get_map_task_kwargs()))
        self._next_data_task_idx += 1
        self._submit_data_task(gen, bundle, lambda: None)

    def get_map_task_kwargs(self):
        return {}

    def _submit_data_task(self, gen, bundle, task_done_callback=None):
        self.active.append((gen, task_done_callback))

    def finish(self):
        gen, done = self.active.pop(0)
        gen.completed().set_result(None)
        done()

    def can_add_input(self):
        return len(self.active) < 1

    def all_inputs_done(self):
        self._inputs_complete = True

    def has_completed(self):
        return (
            self._inputs_complete and not self.active and not self.internal_input_queue_num_blocks()
        )

    def internal_input_queue_num_bytes(self):
        return self._block_ref_bundler.num_blocks() * 123

    def internal_input_queue_num_blocks(self):
        return self._block_ref_bundler.num_blocks()

    def num_active_tasks(self):
        return len(self.active)

    def _do_shutdown(self, force=False):
        pass


@contextmanager
def scheduler_hooks(monkeypatch):
    from ray.data._internal.execution import streaming_executor_state as streaming
    from ray.data._internal.execution.backpressure_policy import (
        resource_budget_backpressure_policy as budget_policy,
    )
    from ray.data._internal.execution.operators import task_pool_map_operator as task_module
    from ray.data._internal.execution.operators.actor_pool_map_operator import (
        ActorPoolMapOperator,
        _ActorPool,
    )

    classes = [
        ActorPoolMapOperator,
        _ActorPool,
        FakeTaskOperator,
        budget_policy.ResourceBudgetBackpressurePolicy,
    ]
    snapshots = {cls: dict(vars(cls)) for cls in classes}
    old_eligible = streaming.get_eligible_operators
    monkeypatch.setattr(task_module, "TaskPoolMapOperator", FakeTaskOperator)
    monkeypatch.setattr(streaming, "get_eligible_operators", lambda *args, **kwargs: [])
    install_run_resource_admission()
    try:
        yield streaming.get_eligible_operators
    finally:
        streaming.get_eligible_operators = old_eligible
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)
        for name in list(vars(FakeTaskOperator)):
            if name == "_recipe_run_resources":
                delattr(FakeTaskOperator, name)


def test_run_budget_uses_broker_compute_but_retains_sdk_memory_backpressure(rpc, monkeypatch):
    from ray.data._internal.execution.backpressure_policy import (
        resource_budget_backpressure_policy as budget_policy,
    )
    from ray.data._internal.execution.interfaces.execution_options import ExecutionResources

    _, remote = rpc
    gate = RunMapAdmission(scope_group(remote), {"num_cpus": 1, "num_gpus": 0.5})
    budget = ExecutionResources(cpu=0, gpu=0, memory=1024, object_store_memory=256)
    allocator = SimpleNamespace(
        get_budget=lambda op: budget,
        can_submit_new_task=lambda op: False,
    )
    policy = object.__new__(budget_policy.ResourceBudgetBackpressurePolicy)
    policy._resource_manager = SimpleNamespace(_op_resource_allocator=allocator)
    usage = ExecutionResources(cpu=1, gpu=0.5, memory=512, object_store_memory=128)
    op = SimpleNamespace(
        _ray_remote_args_fn=gate,
        incremental_resource_usage=lambda: usage,
        metrics=SimpleNamespace(obj_store_mem_max_pending_output_per_task=128),
    )
    with scheduler_hooks(monkeypatch):
        assert policy.can_add_input(op)
        op._ray_remote_args_fn = None
        assert not policy.can_add_input(op)  # Static/non-Run operators retain the SDK policy.
        op._ray_remote_args_fn = gate
        usage = usage.copy(memory=2048)
        assert not policy.can_add_input(op)
        usage = usage.copy(memory=512, object_store_memory=512)
        assert not policy.can_add_input(op)
        usage = usage.copy(object_store_memory=128)
        op.metrics.obj_store_mem_max_pending_output_per_task = 512
        assert not policy.can_add_input(op)


def test_task_scheduler_retains_one_pending_bundle_and_flushes_tail_without_early_eof(
    rpc, monkeypatch
):
    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 1, {"num_cpus": 1})
    busy = core.request(scope.as_dict(), "busy", "task")
    core.submitted(busy["token"])
    core.started(busy["token"])
    gate = RunMapAdmission(scope, {"num_cpus": 1})
    with scheduler_hooks(monkeypatch) as pump:
        op = FakeTaskOperator(gate)
        topology = {op: SimpleNamespace(has_pending_bundles=lambda: False)}
        # Idle inspection creates no normal demand or grant.
        pump(topology, [], ensure_liveness=True)
        assert gate.request is None
        op._try_schedule_task(Bundle("full"), strict=True)
        assert not op.scheduled and not op.can_add_input()
        assert op.internal_input_queue_num_bytes() == 123
        op._block_ref_bundler.items.append(Bundle("tail"))
        op.all_inputs_done()
        assert not op.has_completed()
        core.confirm_terminal(busy["token"])
        for _ in range(4):
            pump(topology, [], ensure_liveness=True)
        assert [item[0].name for item in op.scheduled] == ["full"]
        assert gate.pending_bundle.name == "tail"
        op.finish()
        for _ in range(4):
            pump(topology, [], ensure_liveness=True)
        assert [item[0].name for item in op.scheduled] == ["full", "tail"]
        assert all("recipe_resource_grant" in kwargs for _, kwargs in op.scheduled)
        op.finish()
        assert op.has_completed()
        assert op.internal_input_queue_num_bytes() == 0
        op._do_shutdown()
    assert core.snapshot()["grant_count"] == 0


class Handle:
    def __init__(self, identity):
        self.identity = identity
        self._actor_id = SimpleNamespace(hex=lambda: identity)


class Pool:
    def __init__(self, op):
        from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import (
            AutoscalingActorConfig,
        )
        from ray.data._internal.execution.interfaces.execution_options import ExecutionResources

        self._create_actor_fn = op._start_actor
        self._pending_actors = {}
        self._running_actors = {}
        self._config = AutoscalingActorConfig(
            min_size=2,
            max_size=3,
            initial_size=2,
            max_tasks_in_flight_per_actor=1,
            max_actor_concurrency=1,
            per_actor_resource_usage=ExecutionResources(cpu=1),
        )

    def min_size(self):
        return getattr(self, "_minimum", self._config.min_size)

    def max_size(self):
        return getattr(self, "_maximum", self._config.max_size)

    def current_size(self):
        return self.num_running_actors() + self.num_pending_actors()

    def num_running_actors(self):
        return len(self._running_actors)

    def num_pending_actors(self):
        return len(self._pending_actors)

    def scale(self, req):
        if req.delta < 0:
            removed = sum(self._remove_inactive_actor() for _ in range(-req.delta))
            return -removed
        for _ in range(req.delta):
            actor, ready, _ = self._create_actor_fn({}, "logical")
            self._pending_actors[ready] = actor
        return req.delta

    def pending_to_running(self, ref):
        actor = self._pending_actors.pop(ref)
        self._running_actors[actor] = SimpleNamespace(num_tasks_in_flight=0)
        return actor

    def select_actors(self, bundle=None, actor_locality_enabled=False):
        return next(iter(self._running_actors), None)

    def get_actor_location(self, actor):
        return NODE

    def on_task_submitted(self, actor):
        self._running_actors[actor].num_tasks_in_flight += 1

    def _release_pending_actors(self, force):
        self._pending_actors.clear()

    def _try_remove_pending_actor(self):
        if not self._pending_actors:
            return False
        self._pending_actors.pop(next(iter(self._pending_actors)))
        return True

    def _release_running_actor(self, actor):
        self._running_actors.pop(actor)

    def _remove_inactive_actor(self):
        return False


class ActorOperator:
    def __init__(self, gate):
        self._ray_remote_args_fn = gate
        self._actor_pool = Pool(self)
        self._bundle_queue = SimpleNamespace(has_next=lambda: False)
        self._block_ref_bundler = Bundler()
        self._counter = 0
        self.id = "actor-map"
        self._next_data_task_idx = 0
        self._inputs_complete = False

    def _start_actor(self, labels, logical_actor_id):
        self._counter += 1
        actor = Handle(str(self._counter))
        assert self._ray_remote_args_fn()["scheduling_strategy"].node_id == NODE
        return actor, f"ready-{self._counter}", None

    def _try_schedule_task(self, bundle, strict):
        pass

    def _try_schedule_tasks_internal(self):
        return 0

    def can_add_input(self):
        return True

    def all_inputs_done(self):
        self._inputs_complete = True

    def num_active_tasks(self):
        return sum(state.num_tasks_in_flight for state in self._actor_pool._running_actors.values())


@pytest.mark.parametrize("withdrawal", ["no_op", "downscale", "disallowed", "no_input", "at_max"])
def test_abandoned_actor_upscale_does_not_block_existing_actor_calls(rpc, withdrawal):
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    available = {NODE: {"CPU": 4, "GPU": 1}}
    core = RunResourceBroker({NODE: {"CPU": 4, "GPU": 1}}, lambda: available)
    scope = scope_group(Remote(core))
    resources = {"num_cpus": 1, "num_gpus": 0.5}
    core.register_group(scope.as_dict(), 2, resources, 1, 2)
    gate = RunMapAdmission(scope, resources, actor=True)
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        pool._minimum, pool._maximum = 1, 2
        upscale = ActorPoolScalingRequest(delta=1)
        assert pool.scale(upscale) == 0 and pool.scale(upscale) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        gate.has_external_input = True
        available[NODE] = {"CPU": 3, "GPU": 0}
        assert pool.scale(upscale) == 0
        assert gate.cohort_request.result() is None

        # The denied expansion becomes eligible once another GPU user exits.
        # Its older FIFO entry now blocks calls on our already idle resident.
        available[NODE] = {"CPU": 3, "GPU": 0.5}
        assert not gate.ready("next", node_hint=NODE)
        assert not gate.ready("next", node_hint=NODE)
        assert core.snapshot()["pending_reasons"]["ready_drain_or_older_normal"] == 1
        if withdrawal == "no_op":
            request = ActorPoolScalingRequest(delta=0)
        elif withdrawal == "downscale":
            request = ActorPoolScalingRequest(delta=-1)
        else:
            request = upscale
            if withdrawal == "disallowed":
                gate.scale_up_allowed = False
            elif withdrawal == "no_input":
                gate.has_external_input = False
            else:
                pool._maximum = 1
        assert pool.scale(request) == 0
        assert not any(p["kind"] == "resident" for p in core.snapshot()["pending"])
        assert not gate.ready("next", node_hint=NODE)
        assert gate.ready("next", node_hint=NODE)
        assert pool.current_size() == 1
        assert core.snapshot()["used"][NODE]["GPU"] == 0.5
        gate.close()
        assert core.snapshot()["pending_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


@pytest.mark.parametrize("response", ["ready", "late", "queued"])
def test_withdrawn_actor_upscale_releases_unused_and_late_grants_only(rpc, response):
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    resources = {"num_cpus": 1, "num_gpus": 0.5}
    core.register_group(scope.as_dict(), 2, resources, 1, 2)
    gate = RunMapAdmission(scope, resources, actor=True)
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        pool._minimum, pool._maximum = 1, 2
        upscale = ActorPoolScalingRequest(delta=1)
        assert pool.scale(upscale) == 0 and pool.scale(upscale) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        resident = next(iter(gate.residents.values()))
        gate.has_external_input = True
        assert pool.scale(upscale) == 0
        grants = gate.cohort_request.result()
        assert len(grants) == 1 and core.snapshot()["grant_count"] == 2
        if response == "late":
            delayed = Future()
            gate.cohort_request = delayed
        elif response == "queued":
            gate.cohort_request = None
            gate.cohort_key = None
            gate.resident_queue.extend(grants)
        assert pool.scale(ActorPoolScalingRequest(delta=0)) == 0
        if response == "late":
            assert gate.cohort_stale
            assert core.snapshot()["grant_count"] == 2
            assert pool.scale(upscale) == 0
            delayed.set_result(grants)
            gate.observe(op, True)
        assert core.snapshot()["grant_count"] == 1
        assert core.grant_state(resident["token"]) == "started"
        assert core.snapshot()["pending_count"] == 0
        assert not gate.cohort_stale and gate.cohort_request is None
        assert not gate.resident_queue and op._counter == 1
        assert pool.scale(upscale) == 0 and pool.scale(upscale) == 1
        assert op._counter == 2
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


def test_actor_cohort_elastic_growth_and_release_wait_for_actual_death(rpc, monkeypatch):
    from ray._private import state
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 3, {"num_cpus": 1, "num_gpus": 0.25}, 2, 3)
    gate = RunMapAdmission(scope, {"num_cpus": 1, "num_gpus": 0.25}, actor=True)
    dead = set()
    killed = []
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor.identity))
    monkeypatch.setattr(
        state, "actors", lambda identity: {"State": "DEAD" if identity in dead else "ALIVE"}
    )
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        # Initial target may exceed minimum; only the complete minimum cohort is required.
        request = ActorPoolScalingRequest(delta=3)
        assert pool.scale(request) == 0
        assert pool.scale(request) == 2
        assert all(grant["minimum"] for grant in gate.residents.values())
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        assert core.snapshot()["grant_count"] == 2
        # An idle graph never grows to its declared maximum just because a scaler asks.
        assert pool.scale(ActorPoolScalingRequest(delta=1)) == 0
        gate.has_external_input = True
        assert pool.scale(ActorPoolScalingRequest(delta=1)) == 0
        assert pool.scale(ActorPoolScalingRequest(delta=1)) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        extra = next(
            actor for actor in pool._running_actors if not gate.residents[actor.identity]["minimum"]
        )
        assert pool.scale(ActorPoolScalingRequest(delta=-1, force=True)) == -1
        assert killed == [extra.identity]
        assert core.snapshot()["grant_count"] == 3
        gate.poll_retired()
        assert core.snapshot()["grant_count"] == 3
        dead.add(extra.identity)
        gate.poll_retired()
        assert core.snapshot()["grant_count"] == 2
        assert len(pool._running_actors) == 2
        # Minimum residency is protected from ordinary idle shrinking.
        assert pool.scale(ActorPoolScalingRequest(delta=-1, force=True)) == 0
        for actor in list(pool._running_actors):
            pool._release_running_actor(actor)
            dead.add(actor.identity)
        gate.poll_retired()
        gate.close()
        assert core.snapshot()["grant_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


def _tail(rpc, monkeypatch, expected):
    from recipe.executor.memory_pressure import MemoryHeadroom
    from recipe.executor.ray_data import cooperative_tail as tail

    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 4, {"num_cpus": 1})
    core.register_group(scope.for_group("drain").as_dict(), 1, {"num_cpus": 1}, role="drain")
    core.set_phase_pressure("stage1", producer_done=True)
    parent = core.request(scope.as_dict(), "parent", "task")
    core.submitted(parent["token"])
    core.started(parent["token"])
    monkeypatch.setattr(tail, "read_memory_headroom", lambda: MemoryHeadroom(10_000_000, 9_000_000))
    coordinator = tail.TailCoordinator(
        expected_tasks=expected, workspace_budget_bytes=100_000, resource_scope=scope
    )
    call = coordinator.begin("work/0", 1, 4, {"num_cpus": 1})
    return coordinator, call, parent


def test_open_source_tail_candidate_is_bounded_and_requires_seen_count_and_spare(rpc, monkeypatch):
    coordinator, call, parent = _tail(rpc, monkeypatch, expected=None)
    assert not coordinator.register_work(call, "parent", "task", "work", (0, 1, 2, 3), 0)
    assert len(coordinator.candidates) == 1 and not coordinator.work
    assert not coordinator.helper_candidate_snapshot(2)
    assert coordinator.helper_candidate_snapshot(1)
    coordinator.forget_parent("parent")
    assert not coordinator.helper_candidate_snapshot(1)
    rpc[0].confirm_terminal(parent["token"])


def test_revoked_unstarted_helper_returns_episode_ownership_without_running_setup(rpc, monkeypatch):
    from tests.stage_fixtures.example_tag import ExampleTagOperator
    from tests.unit.executor.ray_data.test_cooperative_tail import task

    from recipe.executor.ray_data import cooperative_tail as tail

    coordinator, call, parent = _tail(rpc, monkeypatch, expected=1)
    assert coordinator.register_work(call, "parent", "task", "work", (0, 1, 2, 3), 0)
    token, _ = coordinator.assign("parent", "parent", (2, 3), 1000)
    pending = Future()
    coordinator.remember(token, [pending])
    core, _ = rpc
    core.set_phase_pressure("stage2", normal_demand=1)
    assert core.grant_state(token) == "revoking"
    assert core.snapshot()["grant_count"] == 2
    monkeypatch.setattr(
        tail, "initialize_stage", lambda stage: pytest.fail("revoked helper ran setup")
    )
    result = tail._run_fragment(
        ExampleTagOperator(tag="helper"),
        ray.cloudpickle.dumps(task(2)),
        token,
        Remote(coordinator),
        "parent",
        (2, 3),
        setup=True,
    )
    assert result == tail.NotStartedRevoked(token)
    assert core.snapshot()["grant_count"] == 2
    pending.set_result(result)
    coordinator.confirm_not_started("parent", token)
    assert coordinator.reclaimed_work("parent") == (2, 3)
    assert core.snapshot()["grant_count"] == 1
    core.confirm_terminal(parent["token"])


def test_memory_pressured_helper_returns_all_work_to_parent_without_running_setup(rpc, monkeypatch):
    from tests.stage_fixtures.example_tag import ExampleTagOperator
    from tests.unit.executor.ray_data.test_cooperative_tail import task

    from recipe.executor.memory_pressure import MemoryHeadroom
    from recipe.executor.ray_data import cooperative_tail as tail

    coordinator, call, parent = _tail(rpc, monkeypatch, expected=1)
    original = task(4)
    stage = ExampleTagOperator(tag="computed")
    runtime = tail.TailRuntime(
        coordinator=Remote(coordinator), group="work/0", cap=4, resources={}, blueprints={}
    )
    session = tail._EpisodeSession(runtime, stage, original)
    assert coordinator.register_work(
        call, session.parent, original.task_id, stage.name, (0, 1, 2, 3)
    )
    token, _ = coordinator.assign(session.parent, session.parent, (2, 3), 1000)
    pending = Future()
    coordinator.remember(token, [pending])
    session.pending[pending] = token, (2, 3)
    monkeypatch.setattr(tail, "read_memory_headroom", lambda: MemoryHeadroom(10_000_000, 1))
    monkeypatch.setattr(
        tail, "initialize_stage", lambda stage: pytest.fail("pressured helper ran setup")
    )
    rejected = tail._run_fragment(
        stage,
        ray.cloudpickle.dumps(tail.slice_task(original, (2, 3))),
        token,
        Remote(coordinator),
        session.parent,
        (2, 3),
        setup=True,
    )
    assert rejected == tail.NotStartedRevoked(token, reason="memory_pressure")
    assert not coordinator.leases[token]["started"]
    assert rpc[0].snapshot()["grant_count"] == 2
    pending.set_result(rejected)
    session.receive(timeout=0)
    assert not session.pending
    assert coordinator.reclaimed_work(session.parent) == (2, 3)
    assert rpc[0].snapshot()["grant_count"] == 1

    def owned(item):
        for index, episode in enumerate(item.episodes):
            if coordinator.claim(session.parent, session.parent, index):
                yield episode
                coordinator.finish(session.parent, session.parent, index)

    with stage.episode_iteration(owned):
        local = stage.process(original)
    session.process_reclaimed()
    result = tail.merge_fragments(original, local, session.completed)
    assert result.task_id == original.task_id
    assert tuple(ep.ref for ep in result.episodes) == tuple(ep.ref for ep in original.episodes)
    assert all(len(ep.governance) == 1 for ep in result.episodes)
    assert coordinator.reclaimed_work(session.parent) == ()
    snapshot = coordinator.snapshot()
    assert snapshot["started_helpers"] == snapshot["active_helpers"] == 0
    assert snapshot["reserved_bytes"] == 0
    rpc[0].confirm_terminal(parent["token"])
    assert rpc[0].snapshot()["grant_count"] == 0


def test_started_helper_is_preserved_when_new_normal_work_arrives(rpc, monkeypatch):
    coordinator, call, parent = _tail(rpc, monkeypatch, expected=1)
    assert coordinator.register_work(call, "parent", "task", "work", (0, 1, 2, 3), 0)
    token, _ = coordinator.assign("parent", "parent", (2, 3), 1000)
    coordinator.remember(token, [Future()])
    assert coordinator.started(token, 100) is True
    core, _ = rpc
    core.set_phase_pressure("stage2", normal_demand=1)
    assert core.grant_state(token) == "started"
    assert coordinator.revoke_unstarted([token]) == []
    core.confirm_terminal(token)
    core.confirm_terminal(parent["token"])


@pytest.mark.parametrize(
    "active,exhausted,expected", [(0, True, True), (1, True, False), (0, False, False)]
)
def test_partial_batch_seal_requires_real_partial_queue_and_no_business_or_ready_input(
    rpc, monkeypatch, tmp_path, active, exhausted, expected
):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue

    from tests.unit.executor.ray_data.test_dynamic_stream import Source

    from recipe.common.core import EpisodeRef, EpisodeRefTask, FailurePolicy, SourceRef
    from recipe.executor.ray_data import executor as executor_module
    from recipe.executor.ray_data.dataset_admission import compute_task_coverage
    from recipe.executor.ray_data.dynamic_stream import (
        GENERATION_SEALED,
        BackendTaskContext,
        BackendTaskEnvelope,
        DynamicDatasetSealed,
    )
    from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 1, {"num_cpus": 1})
    task = EpisodeRefTask.from_refs(
        (EpisodeRef.from_source(SourceRef("test", "file:///data", "0", 0)),)
    )
    envelope = BackendTaskEnvelope(task, BackendTaskContext("d", "a" * 64, "1", "1"))
    source = Source([envelope, DynamicDatasetSealed("d", "a" * 64)])
    reasons = []
    source.input_exhausted = lambda: exhausted

    def seal(reason):
        reasons.append(reason)
        source.push_control(GENERATION_SEALED)

    source.request_seal = seal

    class Handoff:
        def __init__(self, *, on_request):
            self.values = Queue()
            self.closed = False
            self.on_request = on_request

        def requested(self):
            return not self.closed and self.values.empty()

        def submit(self, payload):
            self.values.put(payload)

        def request_seal(self):
            self.close()

        def seal_complete(self):
            return self.closed

        def close(self):
            if not self.closed:
                self.closed = True
                self.values.put(None)
                self.on_request()

        def shutdown(self):
            self.close()

    executor = RayDataExecutor(driver_scratch_root=tmp_path, resource_scope=scope)

    def consume(pipeline, *, source, terminal_event_consumer, **kwargs):
        payload = source.values.get(timeout=3)
        core.report_group_activity(scope.as_dict(), True, active)
        source.on_request()
        assert source.values.get(timeout=3) is None
        terminal_event_consumer(ray.cloudpickle.loads(payload))
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor_module, "PullTaskSource", Handoff)
    monkeypatch.setattr(executor, "execute_admitted_pipeline", consume)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            executor.execute_dynamic_task_stream,
            SimpleNamespace(),
            source=source,
            failure_policy=FailurePolicy(),
            run_id="partial",
            terminal_event_consumer=lambda _: None,
            task_identity=lambda item: item.task_id,
            task_uids=lambda item: tuple(ref.episode_uid for ref in item.episode_refs),
            terminal_task_identity=lambda item: item.task_id,
            terminal_task_coverage=lambda item: compute_task_coverage(
                tuple(ref.episode_uid for ref in item.episode_refs)
            ),
            validate_context=lambda _: None,
        )
        if not expected:
            time.sleep(0.12)
            assert not reasons and not result.done()
            source.push_control(GENERATION_SEALED)
        assert result.result(timeout=3).succeeded
    assert reasons == (["partial_batch_tail"] if expected else [])
    assert not list(tmp_path.iterdir())


def test_stage1_actual_source_eof_clears_normal_demand_before_tail_returns(
    rpc, monkeypatch, tmp_path
):
    from tests.unit.executor.ray_data.test_pull_stream import Receiver

    from recipe.common.core import FailurePolicy
    from recipe.executor.ray_data import executor as executor_module
    from recipe.executor.ray_data.executor import RayDataExecutor

    core, remote = rpc
    scope = RunResourceScope(remote, "stage1", "stage1")
    core.register_group(scope.for_group("source").as_dict(), 1, {"num_cpus": 1})
    core.set_phase_pressure("stage1", normal_demand=1)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        executor_module, "PullTaskSource", lambda **kw: pytest.fail("empty source started compute")
    )
    executor = RayDataExecutor(driver_scratch_root=tmp_path, resource_scope=scope)
    executor._execute_pull_stream(
        SimpleNamespace(),
        datasets=(("d", ()),),
        failure_policy=FailurePolicy(),
        terminal_event_consumer=lambda _: None,
        run_id="stage1",
        checkpoint_enabled=False,
        result_receiver=Receiver(),
    )
    assert core.snapshot()["phase_pressure"]["stage1"]["normal_demand"] == 0
    assert not core.snapshot()["phase_pressure"]["stage1"]["producer_done"]


def test_tail_preparation_rotates_safe_minimum_retires_idle_actor_then_restores_elastic_growth(
    rpc, monkeypatch
):
    from ray._private import state
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.memory_pressure import MemoryHeadroom
    from recipe.executor.ray_data import cooperative_tail as tail
    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    resources = {"num_cpus": 1, "num_gpus": 0.5}
    core.register_group(scope.as_dict(), 2, resources, 1, 2)
    core.register_group(scope.for_group("drain").as_dict(), 1, {"num_cpus": 1}, role="drain")
    core.set_phase_pressure("stage1", producer_done=True)
    gate = RunMapAdmission(scope, resources, actor=True)
    dead, killed = set(), []
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor.identity))
    monkeypatch.setattr(
        state, "actors", lambda identity: {"State": "DEAD" if identity in dead else "ALIVE"}
    )
    monkeypatch.setattr(tail, "read_memory_headroom", lambda: MemoryHeadroom(10_000_000, 9_000_000))
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        pool._minimum, pool._maximum = 1, 2
        request = ActorPoolScalingRequest(delta=1)
        assert pool.scale(request) == 0 and pool.scale(request) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        gate.has_external_input = True
        assert pool.scale(request) == 0 and pool.scale(request) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        minimum = next(
            actor for actor in pool._running_actors if gate.residents[actor.identity]["minimum"]
        )
        extra = next(
            actor for actor in pool._running_actors if not gate.residents[actor.identity]["minimum"]
        )
        pool._running_actors[extra].num_tasks_in_flight = 1
        call_grant = core.request(scope.as_dict(), "tail-call", "actor_call", {}, NODE, 1)
        core.submitted(call_grant["token"])
        core.started(call_grant["token"])
        assert core.snapshot()["used"][NODE]["GPU"] == 1
        assert core.snapshot()["slots_by_group"]["stage2/work"] == 1
        coordinator = tail.TailCoordinator(expected_tasks=None, resource_scope=scope)
        call = coordinator.begin("work/0", 1, 2, resources)
        assert not coordinator.register_work(call, "parent", "task", "work", (0, 1, 2, 3), 0)
        assert not coordinator.helper_candidate_snapshot(1)
        # The active Actor happens to be the elastic extra. Swap only its
        # placement label, never its work, then release the idle original minimum.
        gate.observe(op, False)
        gate.observe(op, False)
        assert killed == [minimum.identity]
        assert gate.residents[extra.identity]["minimum"]
        assert not coordinator.helper_candidate_snapshot(1)  # Still charged until DEAD.
        dead.add(minimum.identity)
        gate.poll_retired()
        assert coordinator.helper_candidate_snapshot(1)
        coordinator.expected_tasks = 1
        assert coordinator.register_work(call, "parent", "task", "work", (0, 1, 2, 3), 0)
        token, node = coordinator.assign("parent", "parent", (2, 3), 1000)
        assert node == NODE
        assert core.snapshot()["used"][NODE]["GPU"] == 1
        assert core.snapshot()["slots_by_group"]["stage2/work"] == 2
        core.confirm_terminal(token)
        core.confirm_terminal(call_grant["token"])
        pool._running_actors[extra].num_tasks_in_flight = 0
        coordinator.forget_parent("parent")
        gate.status_since = 0
        gate.observe(op, True)
        gate.observe(op, True)
        assert gate.scale_up_allowed
        assert pool.scale(request) == 0 and pool.scale(request) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        for actor in list(pool._running_actors):
            pool._release_running_actor(actor)
            dead.add(actor.identity)
        gate.poll_retired()
        gate.close()
        assert core.snapshot()["grant_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


@pytest.mark.parametrize(
    "initial_min,extra_state", [(2, "idle"), (2, "active"), (1, "pending"), (1, "idle")]
)
def test_actor_oom_reduction_updates_existing_pool_and_retires_only_unstarted_or_idle(
    rpc, monkeypatch, initial_min, extra_state
):
    from dataclasses import replace

    from ray._private import state
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 3, {"num_cpus": 1, "num_gpus": 0.25}, initial_min, 3)
    core.update_group_runtime(scope.as_dict(), 3, initial_min, 3, 0)
    gate = RunMapAdmission(scope, {"num_cpus": 1, "num_gpus": 0.25}, actor=True)
    killed, dead = [], set()
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor.identity))
    monkeypatch.setattr(
        state, "actors", lambda identity: {"State": "DEAD" if identity in dead else "ALIVE"}
    )
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        pool._config = replace(
            pool._config, min_size=initial_min, max_size=3, initial_size=initial_min
        )
        request = ActorPoolScalingRequest(delta=initial_min)
        assert pool.scale(request) == 0
        assert pool.scale(request) == initial_min
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        gate.has_external_input = True
        if initial_min == 1:
            request = ActorPoolScalingRequest(delta=1)
            assert pool.scale(request) == 0
            assert pool.scale(request) == 1
            if extra_state != "pending":
                for ref in list(pool._pending_actors):
                    pool.pending_to_running(ref)
        all_actors = [*pool._running_actors, *pool._pending_actors.values()]
        retained, demoted = all_actors
        if extra_state == "active":
            pool._running_actors[demoted].num_tasks_in_flight = 1
        # A second physical graph lowers the logical group's limits, without restarting this pool.
        newer = scope.for_generation("2")
        core.register_group(newer.as_dict(), 3, {"num_cpus": 1, "num_gpus": 0.25}, initial_min, 3)
        core.update_group_runtime(newer.as_dict(), 1, 1, 1, 1)
        for _ in range(3):
            gate.status_since = 0
            gate.observe(op, False)
        assert (pool.min_size(), pool.max_size(), pool._config.initial_size) == (1, 1, 1)
        assert gate.residents[retained.identity]["minimum"]
        if extra_state == "active":
            assert killed == []
            assert not gate.residents[demoted.identity]["minimum"]
            assert demoted in pool._running_actors
            pool._running_actors[demoted].num_tasks_in_flight = 0
            for _ in range(3):
                gate.status_since = 0
                gate.observe(op, False)
        assert killed == [demoted.identity]
        assert retained in pool._running_actors
        assert core.snapshot()["grant_count"] == 2  # No credit returns on kill request alone.
        gate.poll_retired()
        assert core.snapshot()["grant_count"] == 2
        dead.add(demoted.identity)
        gate.poll_retired()
        assert core.snapshot()["grant_count"] == 1
        assert pool.current_size() == 1
        assert pool.scale(ActorPoolScalingRequest(delta=1)) == 0
        pool._release_running_actor(retained)
        dead.add(retained.identity)
        gate.poll_retired()
        gate.close()
        assert core.snapshot()["grant_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


@pytest.mark.parametrize("unstarted", ["queue", "request", "late_request"])
def test_actor_oom_reduction_cancels_unused_cohort_without_creating_actor(
    rpc, monkeypatch, unstarted
):
    from dataclasses import replace

    from ray._private import state
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 3, {"num_cpus": 1}, 1, 3)
    gate = RunMapAdmission(scope, {"num_cpus": 1}, actor=True)
    dead, killed = set(), []
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor.identity))
    monkeypatch.setattr(
        state, "actors", lambda identity: {"State": "DEAD" if identity in dead else "ALIVE"}
    )
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, Pool)}
    _install_actor_hooks(ActorOperator, Pool)
    try:
        op = ActorOperator(gate)
        pool = op._actor_pool
        pool._config = replace(pool._config, min_size=1, max_size=3, initial_size=1)
        request = ActorPoolScalingRequest(delta=1)
        assert pool.scale(request) == 0
        assert pool.scale(request) == 1
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        gate.has_external_input = True
        if unstarted == "queue":
            grant = core.request(scope.as_dict(), "unused", "resident")
            gate.resident_queue.append(grant)
        else:
            assert pool.scale(request) == 0
            if unstarted == "late_request":
                granted = gate.cohort_request.result()
                late = Future()
                gate.cohort_request = late
        assert core.snapshot()["grant_count"] == 2
        core.update_group_runtime(scope.as_dict(), 1, 1, 1, 1)
        for _ in range(3):
            gate.status_since = 0
            gate.observe(op, False)
        if unstarted == "late_request":
            assert gate.cohort_stale
            assert pool.scale(request) == 0
            assert core.snapshot()["grant_count"] == 2
            late.set_result(granted)
            gate.discard_stale_cohort()
        assert core.snapshot()["grant_count"] == 1
        assert core.snapshot()["pending_count"] == 0
        assert not gate.resident_queue and gate.cohort_request is None
        assert not killed and op._counter == 1
        actor = next(iter(pool._running_actors))
        pool._release_running_actor(actor)
        dead.add(actor.identity)
        gate.poll_retired()
        gate.close()
        assert core.snapshot()["grant_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


def test_actor_oom_reduction_updates_real_sdk_pool_without_restarting_active_actor(
    rpc, monkeypatch
):
    from dataclasses import replace

    from ray._private import state
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest
    from ray.data._internal.execution.interfaces.execution_options import ExecutionResources
    from ray.data._internal.execution.operators.actor_pool_map_operator import _ActorPool

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    core, remote = rpc
    scope = scope_group(remote)
    core.register_group(scope.as_dict(), 2, {"num_cpus": 1}, 2, 2)
    core.update_group_runtime(scope.as_dict(), 2, 2, 2, 0)
    gate = RunMapAdmission(scope, {"num_cpus": 1}, actor=True)
    dead, killed = set(), []
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor.identity))
    monkeypatch.setattr(
        state, "actors", lambda identity: {"State": "DEAD" if identity in dead else "ALIVE"}
    )
    original_start = ActorOperator._start_actor

    def start(op, labels, logical_actor_id):
        actor, ready, _ = original_start(op, labels, logical_actor_id)
        return actor, ready, ExecutionResources(cpu=1)

    monkeypatch.setattr(ActorOperator, "_start_actor", start)
    snapshots = {cls: dict(vars(cls)) for cls in (ActorOperator, _ActorPool)}
    _install_actor_hooks(ActorOperator, _ActorPool)
    try:
        op = ActorOperator(gate)
        config = replace(op._actor_pool._config, min_size=2, max_size=2, initial_size=2)
        pool = _ActorPool(op._start_actor, config)
        op._actor_pool = pool
        request = ActorPoolScalingRequest(delta=2)
        assert pool.scale(request) == 0
        assert pool.scale(request) == 2
        for ref in list(pool._pending_actors):
            pool.pending_to_running(ref)
        retained, demoted = pool._running_actors
        pool.on_task_submitted(demoted)
        newer = scope.for_generation("2")
        core.register_group(newer.as_dict(), 2, {"num_cpus": 1}, 2, 2)
        core.update_group_runtime(newer.as_dict(), 1, 1, 1, 1)
        for _ in range(3):
            gate.status_since = 0
            gate.observe(op, False)
        assert not killed and pool.current_size() == 2
        assert (pool.min_size(), pool.max_size(), pool._config.initial_size) == (1, 1, 1)
        assert not gate.residents[demoted.identity]["minimum"]
        pool.on_task_completed(demoted)
        for _ in range(3):
            gate.status_since = 0
            gate.observe(op, False)
        assert killed == [demoted.identity]
        assert pool.current_size() == 1 and retained in pool._running_actors
        assert pool.current_logical_usage().cpu == 1
        assert core.snapshot()["used"][NODE]["CPU"] == 2
        dead.add(demoted.identity)
        gate.poll_retired()
        assert core.snapshot()["used"][NODE]["CPU"] == 1
        pool._release_running_actor(retained)
        dead.add(retained.identity)
        gate.poll_retired()
        gate.close()
        assert core.snapshot()["grant_count"] == 0
    finally:
        for cls, snapshot in snapshots.items():
            for name in set(vars(cls)) - set(snapshot):
                delattr(cls, name)
            for name, value in snapshot.items():
                if name not in {"__dict__", "__weakref__"}:
                    setattr(cls, name, value)


def test_actor_status_roles_are_complete_beyond_diagnostic_snapshot_limit():
    core = RunResourceBroker({NODE: {"CPU": 400}})
    scope = {"phase": "stage2", "generation": "1", "group": "wide-pool"}
    core.register_group(scope, 300, {"num_cpus": 1}, 257, 300)
    grants = core.request_actor_cohort(scope, "minimum", 257)
    assert grants is not None and len(grants) == 257
    core.update_group_runtime(scope, 1, 1, 1, 1)
    status = core.scope_status(scope)
    assert status["runtime"] == {"cap": 1, "actor_min": 1, "actor_max": 1, "flow_generation": 1}
    assert len(status["resident_roles"]) == 257
    assert sum(status["resident_roles"].values()) == 1
    assert len(core.snapshot(limit=256)["grants"]) == 256
    for grant in grants:
        assert core.cancel_unstarted(grant["token"])
    assert core.snapshot()["grant_count"] == 0


def test_normal_default_does_not_queue_behind_busy_local_actor():
    from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import AutoscalingActorConfig
    from ray.data._internal.execution.interfaces.execution_options import ExecutionResources
    from ray.data._internal.execution.operators.actor_pool_map_operator import _ActorPool

    from recipe.executor.flow_control import RayDataExecutionProfile

    limit = RayDataExecutionProfile().normal_max_tasks_in_flight_per_actor
    pool = _ActorPool(
        lambda _: None,
        AutoscalingActorConfig(
            min_size=2,
            max_size=2,
            initial_size=2,
            max_tasks_in_flight_per_actor=limit,
            max_actor_concurrency=1,
            per_actor_resource_usage=ExecutionResources(cpu=1),
        ),
    )
    busy, idle = Handle("busy"), Handle("idle")
    pool._alive_actors_to_in_flight_tasks_heap[busy] = 1
    pool._alive_actors_to_in_flight_tasks_heap[idle] = 0
    pool._alive_node_to_actor_heap["local"][busy] = 1
    pool._alive_node_to_actor_heap["other"][idle] = 0
    bundle = SimpleNamespace(get_preferred_object_locations=lambda: {"local": 1024})
    assert pool.select_actors(bundle, actor_locality_enabled=True) is idle
    pool._alive_actors_to_in_flight_tasks_heap[idle] = 1
    pool._alive_node_to_actor_heap["other"][idle] = 1
    assert pool.select_actors(bundle, actor_locality_enabled=True) is None
    pool._alive_actors_to_in_flight_tasks_heap[busy] = 0
    pool._alive_node_to_actor_heap["local"][busy] = 0
    assert pool.select_actors(bundle, actor_locality_enabled=True) is busy


def test_worker_logs_actor_identity_without_thread_local_context(monkeypatch, caplog):
    from recipe.executor.ray_data.resource_admission import _observe_actor_call

    context = SimpleNamespace(
        kwargs={
            "recipe_actor_dispatch": {
                "run_id": "run",
                "group": "work",
                "dispatch_id": "dispatch",
                "actor_id": "actor",
                "submitted_at_unix": 10.0,
            }
        }
    )
    monkeypatch.setattr("recipe.executor.ray_data.resource_admission.time.time", lambda: 10.5)
    worker_logger = logging.getLogger("ray.data.recipe.resource_admission")
    monkeypatch.setattr(worker_logger, "handlers", [caplog.handler])
    monkeypatch.setattr(worker_logger, "propagate", False)
    caplog.set_level("INFO")
    blocks = [object(), object()]
    assert list(_observe_actor_call(iter(blocks), context)) == blocks
    assert "Run Actor call started run_id=run group=work" in caplog.text
    assert "dispatch_id=dispatch actor_id=actor" in caplog.text
    assert "started_at_unix=10.500000" in caplog.text
    assert "dispatch_to_start_seconds=0.500000" in caplog.text


def test_installed_observer_preserves_lazy_blocks_and_is_installed_once(rpc):
    import pyarrow as pa

    from recipe.executor.ray_data.resource_admission import _install_actor_hooks

    class LocalPool(Pool):
        pass

    class ObservedOperator(ActorOperator):
        def start(self, *args):
            return None

    _, remote = rpc
    op = ObservedOperator(RunMapAdmission(scope_group(remote), {"num_cpus": 1}, actor=True))
    transforms = []
    op._map_transformer = SimpleNamespace(get_transform_fns=lambda: transforms)
    _install_actor_hooks(ObservedOperator, LocalPool)
    op.start()
    op.start()
    assert len(transforms) == 1
    blocks = [pa.table({"value": [1]}), pa.table({"value": [2]})]
    consumed = []

    def source():
        for index, block in enumerate(blocks):
            consumed.append(index)
            yield block

    output = iter(transforms[0](source(), SimpleNamespace(kwargs={})))
    assert consumed == []
    assert next(output) is blocks[0]
    assert consumed == [0]
    assert next(output) is blocks[1]
    assert consumed == [0, 1]
    with pytest.raises(StopIteration):
        next(output)
