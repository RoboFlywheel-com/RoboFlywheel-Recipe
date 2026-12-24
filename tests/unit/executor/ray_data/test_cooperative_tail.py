from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from tests.stage_fixtures.example_derivation import ExampleDerivationOperator
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe.common.core import Episode, EpisodeRef, EpisodeTask, SourceRef
from recipe.common.core.dataset_outputs import EpisodePublicationResult
from recipe.common.core.errors import ConfigurationError, ContractError, FailurePolicy
from recipe.common.core.fields import EpisodeFields, EpisodeFieldsRequest
from recipe.common.core.operator import OperatorProperties
from recipe.executor.base import StageAdapter
from recipe.executor.flow_control import ActorPoolProfile, RayDataExecutionProfile
from recipe.executor.memory_pressure import MemoryHeadroom
from recipe.executor.ray_data import cooperative_tail as tail
from recipe.executor.ray_data.run_resources import RunResourceBroker, RunResourceScope
from recipe.govern.stages.operators import DerivationTask

pytestmark = pytest.mark.usefixtures("example_stage_registry")


def task(count: int = 8) -> EpisodeTask:
    return EpisodeTask.from_episodes(
        Episode(
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri="oss://inputs/data",
                    episode_key=str(index),
                    source_order=index,
                ),
                frame_count=30,
            )
        )
        for index in range(count)
    )


def publication(episode: Episode) -> EpisodePublicationResult:
    return EpisodePublicationResult(
        run_id="run",
        dataset_id="data",
        dataset_uri=episode.source_ref.dataset_uri,
        episode_uid=episode.episode_uid,
        plan_fingerprint="a" * 64,
        status="failed",
        expected_paths=("data/episode.parquet",),
        error="source failed",
    )


def test_split_and_assembly_preserve_identity_order_and_all_carrying_results() -> None:
    parent = task()
    parent.publication_results = (publication(parent.episodes[0]),)
    first = ExampleDerivationOperator()
    first.name = "previous"
    first.producer = type(first.producer).from_parameters(
        name="previous", version="1", parameters={}
    )
    carried = first.process(parent)
    pristine = copy.deepcopy(carried)
    indices = (2, 4, 6)
    subset = tail.slice_task(carried, indices)
    assert subset.task_id == parent.task_id
    assert len(subset.derivations) == len(indices)
    assert not subset.publication_results
    second = ExampleDerivationOperator()
    helper = second.process(subset)
    with second.episode_iteration(
        lambda item: (ep for index, ep in enumerate(item.episodes) if index not in indices)
    ):
        local = second.process(carried)
    assembled = tail.merge_fragments(pristine, local, [(indices, helper)])
    assert isinstance(assembled, DerivationTask)
    assert assembled.task_id == parent.task_id
    assert tuple(ep.ref for ep in assembled.episodes) == tuple(ep.ref for ep in parent.episodes)
    assert len(assembled.derivations) == 2 * len(parent.episodes)
    assert assembled.publication_results == parent.publication_results
    assert all(len(ep.governance) == 2 for ep in assembled.episodes)


def test_reject_duplicate_or_changed_helper_coverage() -> None:
    parent = task()
    fragment = tail.slice_task(parent, (1, 3))
    with pytest.raises(ContractError, match="duplicate"):
        tail.merge_fragments(parent, parent, [((1, 3), fragment), ((1, 3), fragment)])
    with pytest.raises(ContractError, match="identity"):
        tail.merge_fragments(parent, parent, [((0, 2), fragment)])
    with pytest.raises(ContractError, match="cover"):
        tail.merge_fragments(parent, parent, [((1,), fragment)])


def test_iterator_scope_restored_on_failure_and_inactive_stays_local() -> None:
    operator = ExampleTagOperator(tag="reviewed")
    parent = task(3)
    with (
        pytest.raises(RuntimeError),
        operator.episode_iteration(lambda item: iter(item.episodes[:1])),
    ):
        operator.process(parent)
        raise RuntimeError("failure")
    fresh = task(3)
    operator.process(fresh)
    assert all(len(ep.governance) == 1 for ep in fresh.episodes)


@pytest.mark.parametrize("fail", [False, True])
def test_unregistered_fast_operator_needs_no_parent_control_rpc(monkeypatch, fail):
    owner = SimpleNamespace()
    runtime = tail.TailRuntime(coordinator=owner, group="g", cap=2, resources={}, blueprints={})
    runtime.call = "call"
    # Keep the dispatcher dormant independently of machine speed.
    monkeypatch.setattr(tail._EpisodeSession, "_pump", lambda self: self.stopping.wait())
    stage = ExampleTagOperator(tag="fast")
    if fail:

        def failed(episode):
            raise RuntimeError("operator failed")

        monkeypatch.setattr(stage, "process_episode", failed)
        with pytest.raises(RuntimeError, match="operator failed"):
            runtime.process(stage, task(2))
    else:
        result = runtime.process(stage, task(2))
        assert all("fast" in episode.tags for episode in result.episodes)


@pytest.mark.parametrize("registration_fails", [False, True])
def test_registration_attempt_is_cleaned_even_when_not_registered(monkeypatch, registration_fails):
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    monkeypatch.setattr(
        tail, "MemoryPressureGate", lambda: SimpleNamespace(pressured=lambda: False)
    )
    calls = []

    class Owner:
        def register_work(self, *args):
            calls.append("register")
            if registration_fails:
                raise RuntimeError("reply lost after registration")
            return False

        def cancel_parent(self, parent):
            calls.append("cancel")

        def forget_parent(self, parent):
            calls.append("forget")

    runtime = tail.TailRuntime(
        coordinator=LocalControl(Owner()), group="g", cap=2, resources={}, blueprints={}
    )
    runtime.call = "call"

    def iterate(self, parent):
        self.activate(0)
        yield from parent.episodes

    monkeypatch.setattr(tail._EpisodeSession, "iterate", iterate)
    if registration_fails:
        with pytest.raises(RuntimeError, match="reply lost"):
            runtime.process(ExampleTagOperator(tag="registered"), task(2))
        assert calls == ["register", "cancel", "forget"]
    else:
        runtime.process(ExampleTagOperator(tag="registered"), task(2))
        assert calls == ["register", "forget"]


def coordinator(monkeypatch: pytest.MonkeyPatch, *, expected: int = 2, budget: int = 1000):
    monkeypatch.setattr(tail, "read_memory_headroom", lambda: MemoryHeadroom(10000, 9000))
    monkeypatch.setattr(tail.ray, "get", lambda value, **kwargs: value)
    broker = RunResourceBroker(
        {"node": {"CPU": 8.0, "GPU": 1.0, "model": 2}},
        lambda: {"node": {"CPU": 8.0, "GPU": 1.0}},
    )
    scope = RunResourceScope(LocalControl(broker), "stage1", "0")
    broker.register_group(scope.for_group("group").as_dict(), 10000, {"num_cpus": 1})
    broker.register_group(scope.for_group("drain").as_dict(), 1, {"num_cpus": 1}, role="drain")
    return tail.TailCoordinator(
        expected_tasks=expected, workspace_budget_bytes=budget, resource_scope=scope
    )


def set_resources(owner, resources):
    broker = owner.resource_scope.broker.owner
    broker.capacities = resources
    broker._available_provider = lambda: resources


def test_only_exhausted_source_and_empty_slots_can_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = coordinator(monkeypatch)
    a = owner.begin("group", 1, 3, {"num_cpus": 1})
    assert owner.capacity(a, "parent", "task", "stage", 1) == 0
    assert owner.reserve(a, "parent", 100) is None
    b = owner.begin("group", 1, 3, {"num_cpus": 1})
    assert owner.capacity(a, "parent", "task", "stage", 1) == 1
    token, _ = owner.reserve(a, "parent", 100)
    assert owner.reserve(b, "parent-b", 100) is None
    owner.end(b)
    assert owner.reserve(a, "parent", 100) is not None
    owner.started(token, 20)
    owner.output(token, 60)
    owner.received(token, 2)
    assert owner.snapshot()["reserved_bytes"] >= 120  # held through assembly
    assert owner.valid(token)
    with pytest.raises(ContractError, match="duplicate"):
        owner.received(token, 2)
    owner.release(token)
    assert not owner.valid(token)


def test_workspace_and_pending_resource_grants_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = coordinator(monkeypatch, expected=1, budget=300)
    call = owner.begin("group", 1, 20, {"num_cpus": 3})
    token, _ = owner.reserve(call, "parent", 120)
    assert owner.reserve(call, "parent", 200) is None
    assert owner.reserve(call, "parent", 120) is not None
    assert owner.reserve(call, "parent", 1) is None  # pending CPU grants consume capacity
    owner.started(token, 10)
    with pytest.raises(ContractError, match="budget"):
        owner.output(token, 400)
    assert owner.snapshot()["peak_reserved_bytes"] <= 300


def test_intermediate_results_use_result_workspace_not_source_payload_limit(monkeypatch):
    monkeypatch.setattr(tail, "default_result_processing_budget_bytes", lambda: 8 * 1024**3)
    owner = tail.TailCoordinator(expected_tasks=1)
    assert owner.workspace_budget_bytes == 8 * 1024**3


def test_custom_resources_and_gpu_use_real_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 4, {"num_gpus": 0.5, "resources": {"model": 1}})
    assert owner.reserve(call, "parent", 10) is None
    set_resources(owner, {"node": {"CPU": 8, "GPU": 1, "model": 2}})
    assert owner.reserve(call, "parent", 10) is not None
    assert owner.reserve(call, "parent", 10) is not None
    assert owner.reserve(call, "parent", 10) is None


def test_cancel_keeps_running_credit_until_cancel_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 2, {"num_cpus": 1})
    token, _ = owner.reserve(call, "parent", 100)
    ref = object()
    owner.remember(token, [ref])
    cancelled = []
    monkeypatch.setattr(tail.ray, "cancel", lambda *args, **kwargs: cancelled.append(args[0]))
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([], [ref]))
    owner.cancel_parent("parent")
    assert cancelled == [ref]
    assert not owner.valid(token)
    assert owner.reserve(call, "next-parent", 100) is None
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([ref], []))
    assert owner.reserve(call, "next-parent", 100) is not None


def test_stream_progress_must_be_closed_not_merely_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = coordinator(monkeypatch, expected=1)
    owner.expected_tasks = None
    closed = False
    owner.source = SimpleNamespace(execution_progress=SimpleNamespace(remote=lambda: (closed, 1)))
    monkeypatch.setattr(tail.ray, "get", lambda item: item)
    call = owner.begin("group", 1, 8, {})
    assert owner.capacity(call, "parent", "task", "stage", 1) == 0
    closed = True
    assert owner.capacity(call, "parent", "task", "stage", 1) == 7


def test_nonretry_operator_failure_is_never_reissued() -> None:
    operator = ExampleTagOperator(tag="reviewed")
    operator.properties = OperatorProperties(
        deterministic=False, idempotent=False, has_side_effects=True, allows_retry=False
    )
    attempts = []

    def fail(stage, item):
        attempts.append(item.task_id)
        raise TimeoutError("external result uncertain")

    result = StageAdapter(
        operator, failure_policy=FailurePolicy(max_attempts=3), stage_process=fail
    ).process_batch([task()])
    assert len(attempts) == 1
    assert len(result.failures) == 1
    assert result.failures[0].attempts == 1


def test_default_and_opt_out_are_physical_configuration_only() -> None:
    positional = RayDataExecutionProfile(None, ActorPoolProfile.fixed(2))
    assert positional.actor_pool == ActorPoolProfile.fixed(2)
    assert positional.cooperative_tail
    default = RayDataExecutionProfile.from_dict({})
    assert default.cooperative_tail
    assert default.to_dict() == {"stage_overrides": {}}
    disabled = RayDataExecutionProfile.from_dict({"cooperative_tail": False})
    assert not disabled.cooperative_tail
    assert disabled.to_dict() == {"stage_overrides": {}, "cooperative_tail": False}
    with pytest.raises(ConfigurationError, match="boolean"):
        RayDataExecutionProfile.from_dict({"cooperative_tail": "true"})


def test_helper_transfer_keeps_lazy_provider_loader_and_promoted_changes() -> None:
    class CredentialedLoader:
        def load_fields(self, request):
            assert request.source_version == "oss-object-version"
            return {"value": [1, 2, 3]}

    parent = task(2)
    ep = parent.episodes[1]
    ep.fields = EpisodeFields.lazy(
        loader=CredentialedLoader(),
        request=EpisodeFieldsRequest(
            data_key="data.parquet",
            columns=("value",),
            field_map={},
            expected_frame_count=3,
            episode_uid=ep.episode_uid,
            source_version="oss-object-version",
        ),
    )
    copied = tail.ray.cloudpickle.loads(tail.ray.cloudpickle.dumps(tail.slice_task(parent, (1,))))
    assert not copied.episodes[0].fields.is_materialized
    assert copied.episodes[0].fields["value"] == [1, 2, 3]
    ep.fields["value"] = [4, 5, 6]
    ep.fields.promote()
    carried = tail.ray.cloudpickle.loads(tail.ray.cloudpickle.dumps(tail.slice_task(parent, (1,))))
    assert carried.episodes[0].fields["value"] == [4, 5, 6]


def test_source_actor_reuses_serial_control_without_changing_source_lifecycle() -> None:
    from recipe.executor.ray_data.task_source import _TaskHandoffActorImpl

    source = _TaskHandoffActorImpl()
    source._submitted = 1
    source.cooperate("configure", 1024)
    call = source.cooperate("begin", "group", 1, 3, {"num_cpus": 1})
    assert source.cooperate("capacity", call, "parent", "task", "stage", 1) == 0
    source.close()
    assert source.cooperate("capacity", call, "parent", "task", "stage", 1) == 2
    source.cooperate("close")
    assert source.execution_progress() == (True, 1)


def test_delayed_example_sleeps_only_when_explicitly_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.stage_fixtures import example_tag

    pauses = []
    monkeypatch.setattr(example_tag.time, "sleep", pauses.append)
    normal = task(3)
    ExampleTagOperator(tag="reviewed").process(normal)
    assert pauses == []
    delayed = task(3)
    ExampleTagOperator(tag="reviewed", delay_seconds=5).process(delayed)
    assert pauses == [5, 5, 5]
    assert all(len(ep.governance) == 1 for ep in delayed.episodes)
    for value in (True, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="delay_seconds"):
            ExampleTagOperator(tag="reviewed", delay_seconds=value)


def test_fragmented_resources_must_fit_on_one_node(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    # Declared capacity fits, but the available resources are fragmented.
    broker = owner.resource_scope.broker.owner
    broker.capacities = {
        "parent": {"CPU": 2, "model": 1},
        "model_only": {"CPU": 1, "model": 1},
        "cpu_only": {"CPU": 2},
    }
    broker._available_provider = lambda: {
        "parent": {},
        "model_only": {"CPU": 1, "model": 1},
        "cpu_only": {"CPU": 2},
    }
    call = owner.begin("group", 1, 4, {"num_cpus": 2, "resources": {"model": 1}})
    assert owner.reserve(call, "parent", 10) is None
    assert owner.snapshot()["granted_helpers"] == 0


def test_pending_reservations_are_charged_to_selected_node(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    set_resources(
        owner,
        {
            "fits": {"CPU": 3, "model": 1},
            "cpu_only": {"CPU": 8},
            "model_only": {"CPU": 1, "model": 3},
        },
    )
    call = owner.begin("group", 1, 4, {"num_cpus": 2, "resources": {"model": 1}})
    token, node = owner.reserve(call, "parent", 10)
    assert node == "fits"
    assert owner.leases[token]["node_id"] == node
    assert owner.reserve(call, "another-parent", 10) is None


def test_unstarted_reclaim_fences_late_start_and_retains_credit(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    now = [0.0]
    monkeypatch.setattr(tail.time, "monotonic", lambda: now[0])
    call = owner.begin("group", 1, 2, {"num_cpus": 1})
    token, _ = owner.reserve(call, "parent", 100)
    reference = object()
    owner.remember(token, [reference])
    cancelled = []
    monkeypatch.setattr(tail.ray, "cancel", lambda ref, **kwargs: cancelled.append(ref))
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([], [reference]))
    assert not owner.revoke_unstarted([token])
    now[0] = tail._HELPER_START_TIMEOUT_S
    assert owner.revoke_unstarted([token]) == [token]
    assert not owner.revoke_unstarted([token])
    assert owner.started(token, 10) is False
    assert cancelled == [reference]
    assert owner.snapshot()["reserved_bytes"] == 100
    assert owner.snapshot()["revoked_unstarted_helpers"] == 1
    assert owner.reserve(call, "parent", 10) is None
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([reference], []))
    assert owner.reserve(call, "parent", 10) is not None


def test_started_helper_is_never_reclaimed_even_after_start_deadline(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    now = [0.0]
    monkeypatch.setattr(tail.time, "monotonic", lambda: now[0])
    call = owner.begin("group", 1, 2, {"num_cpus": 1})
    token, _ = owner.reserve(call, "parent", 100)
    owner.started(token, 10)
    now[0] = 1000
    assert not owner.revoke_unstarted([token])
    assert owner.valid(token)
    assert owner.snapshot()["revoked_unstarted_helpers"] == 0


def test_reclaimed_members_can_be_transferred_without_replaying_running_member(monkeypatch):
    owner = coordinator(monkeypatch, expected=1, budget=100000)
    call = owner.begin("group", 1, 8, {})
    owner.register_work(call, "parent", "task", "quality", tuple(range(6)), 0)
    revoked, _ = owner.assign("parent", "parent", (1, 2, 3, 4, 5), 100)
    owner.confirm_not_started("parent", revoked)
    assert owner.claim("parent", "reclaimed", 1)
    assert ("reclaimed", (2, 3, 4, 5), 0) in owner.work_plan("parent")
    assert owner.assign("parent", "reclaimed", (1,), 100) is None
    replacement = owner.assign("parent", "reclaimed", (2, 3, 4, 5), 100)
    assert replacement is not None
    token, _ = replacement
    owner.started(token, 10)
    for index in (2, 3, 4, 5):
        assert owner.claim("parent", token, index)
        owner.finish("parent", token, index)
    owner.finish("parent", "reclaimed", 1)
    assert not owner.claim("parent", "reclaimed", 2)
    owner.finish("parent", "parent", 0)
    assert owner.completed_work("parent", token) == (2, 3, 4, 5)
    assert owner.reclaimed_work("parent") == ()


def test_reclaimed_parent_skips_members_won_by_helper_and_preserves_derivations(monkeypatch):
    owner = coordinator(monkeypatch, expected=1, budget=100000)
    call = owner.begin("group", 1, 8, {})
    original = task(4)
    stage = ExampleDerivationOperator()
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=8, resources={}, blueprints={}
    )
    session = tail._EpisodeSession(runtime, stage, original)
    owner.register_work(call, session.parent, original.task_id, stage.name, (0, 1, 2, 3), 0)
    with stage.episode_iteration(lambda item: iter(item.episodes[:1])):
        local = stage.process(original)
    owner.finish(session.parent, session.parent, 0)
    revoked, _ = owner.assign(session.parent, session.parent, (1, 2, 3), 100)
    owner.confirm_not_started(session.parent, revoked)
    claim = owner.claim

    def raced(parent, token, index):
        if token == "reclaimed" and index == 1:
            replacement = owner.assign(parent, "reclaimed", (2, 3), 100)
            assert replacement is not None
            helper, _ = replacement
            payload = tail._run_fragment(
                ExampleDerivationOperator(),
                tail.ray.cloudpickle.dumps(tail.slice_task(original, (2, 3))),
                helper,
                LocalControl(owner),
                parent,
                (2, 3),
                setup=False,
            )
            indices, result = tail.ray.cloudpickle.loads(payload)
            session.completed.append((indices, result))
            owner.received(helper, len(indices))
        return claim(parent, token, index)

    monkeypatch.setattr(owner, "claim", raced)
    session.process_reclaimed()
    merged = tail.merge_fragments(original, local, session.completed)
    assert merged.task_id == original.task_id
    assert tuple(ep.ref for ep in merged.episodes) == tuple(ep.ref for ep in original.episodes)
    assert len(merged.derivations) == 4
    assert all(len(ep.governance) == 1 for ep in merged.episodes)
    assert sorted(i for indices, _ in session.completed for i in indices) == [1, 2, 3]


def test_dispatcher_stays_alive_until_reclaimed_work_finishes(monkeypatch):
    import threading

    owner = coordinator(monkeypatch, expected=1, budget=100000)
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=8, resources={}, blueprints={}
    )
    runtime.call = owner.begin("group", 1, 8, {})
    session = tail._EpisodeSession(runtime, ExampleTagOperator(tag="recovered"), task(4))
    owner.register_work(runtime.call, session.parent, "task", "quality", (0, 1, 2, 3), 0)
    owner.finish(session.parent, session.parent, 0)
    revoked, _ = owner.assign(session.parent, session.parent, (1, 2, 3), 100)
    owner.confirm_not_started(session.parent, revoked)
    session.registered = True
    session.local_finished.set()
    session.dispatch = lambda: None
    session.thread = threading.Thread(target=session._dispatch_until_stopped)
    session.thread.start()
    try:
        assert not session.dispatch_finished.wait(0.2)
        session.process_reclaimed()
        assert session.dispatch_finished.wait(3)
        assert owner.reclaimed_work(session.parent) == ()
        assert sum(len(indices) for indices, _ in session.completed) == 3
    finally:
        session.stop()


class LocalControl:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self.owner, name))


def test_reclaimed_work_runs_while_another_helper_is_still_pending(monkeypatch):
    import threading

    owner = coordinator(monkeypatch, expected=1, budget=100000)
    original = task(4)
    first_done, all_reclaimed_done, slow_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    visited = []

    class RecordingTag(ExampleTagOperator):
        def process_episode(self, episode):
            visited.append(episode.source_ref.source_order)
            super().process_episode(episode)
            if episode.source_ref.source_order == 1:
                first_done.set()
            if episode.source_ref.source_order == 3:
                all_reclaimed_done.set()

    stage = RecordingTag(tag="recovered")
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=4, resources={}, blueprints={}
    )
    runtime.call = owner.begin("group", 1, 4, {})
    session = tail._EpisodeSession(runtime, stage, original)
    owner.register_work(runtime.call, session.parent, original.task_id, stage.name, (0, 1, 2, 3), 0)
    revoked, _ = owner.assign(session.parent, session.parent, (1,), 100)
    slow, _ = owner.assign(session.parent, session.parent, (2,), 100)
    late, _ = owner.assign(session.parent, session.parent, (3,), 100)
    owner.started(slow, 10)
    owner.claim(session.parent, slow, 2)
    owner.finish(session.parent, session.parent, 0)
    owner.leases[revoked]["cancelled"] = True
    owner.return_unstarted(session.parent, [revoked])
    session.registered = True
    session.local_indices = [0]
    session.pending = {"slow": (slow, (2,)), "late": (late, (3,))}

    def receive(*, timeout):
        if first_done.is_set() and "late" in session.pending:
            owner.leases[late]["cancelled"] = True
            owner.return_unstarted(session.parent, [late])
            del session.pending["late"]
            session.progress.set()
        if slow_done.is_set() and "slow" in session.pending:
            owner.finish(session.parent, slow, 2)
            owner.received(slow, 1)
            del session.pending["slow"]
            session.completed.append(((2,), tail.slice_task(original, (2,))))
            session.progress.set()

    session.receive = receive
    session.reclaim = lambda: None
    session.dispatch = lambda: None
    session.thread = threading.Thread(target=session._dispatch_until_stopped)
    session.thread.start()
    errors = []

    def drain():
        try:
            session.drain()
        except BaseException as error:
            errors.append(error)

    parent_thread = threading.Thread(target=drain)
    parent_thread.start()
    try:
        assert all_reclaimed_done.wait(3), "parent must not wait for the slow helper"
        assert parent_thread.is_alive() and not slow_done.is_set()
        assert visited == [1, 3]
    finally:
        slow_done.set()
        parent_thread.join(3)
        session.stop()
    assert not parent_thread.is_alive() and not errors
    assert owner.reclaimed_work(session.parent) == ()
    assert sorted(
        [*session.local_indices, *(i for indices, _ in session.completed for i in indices)]
    ) == list(range(4))


def test_drain_does_not_lose_the_pumps_final_notification(monkeypatch):
    import threading

    owner = coordinator(monkeypatch, expected=1)
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=4, resources={}, blueprints={}
    )
    runtime.call = owner.begin("group", 1, 4, {})
    session = tail._EpisodeSession(runtime, ExampleTagOperator(tag="review"), task(1))
    owner.register_work(runtime.call, session.parent, "single", "review", (0,), 0)
    owner.finish(session.parent, session.parent, 0)
    session.local_indices = [0]
    session.registered = True
    exit_notified, allow_exit, parent_checked = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    underlying = threading.Event()

    class PausedExit:
        def clear(self):
            underlying.clear()

        def set(self):
            underlying.set()
            if threading.current_thread() is session.thread:
                exit_notified.set()
                allow_exit.wait(3)

        def wait(self):
            underlying.wait()

    session.progress = PausedExit()
    reclaimed = owner.reclaimed_work

    def checked(parent):
        parent_checked.set()
        return reclaimed(parent)

    monkeypatch.setattr(owner, "reclaimed_work", checked)
    session.receive = lambda **kwargs: None
    session.reclaim = lambda: None
    session.dispatch = lambda: None
    session.local_finished.set()
    session.thread = threading.Thread(target=session._dispatch_until_stopped)
    session.thread.start()
    assert exit_notified.wait(3)
    errors = []

    def drain():
        try:
            session.drain()
        except BaseException as error:
            errors.append(error)

    parent_thread = threading.Thread(target=drain)
    parent_thread.start()
    try:
        assert parent_checked.wait(3)
        allow_exit.set()
        parent_thread.join(3)
        assert not parent_thread.is_alive()
        assert not errors
    finally:
        underlying.set()
        allow_exit.set()
        parent_thread.join(3)
        session.stop()


def test_local_reclaim_preserves_derivations_and_does_not_repeat_local_episodes(monkeypatch):
    import threading

    owner = coordinator(monkeypatch, expected=1, budget=1_000_000)
    call = owner.begin("group", 1, 4, {})
    original = task()
    stage = ExampleDerivationOperator()
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=4, resources={}, blueprints={}
    )
    session = tail._EpisodeSession(runtime, stage, original)
    session.registered = True
    owner.register_work(call, session.parent, original.task_id, stage.name, tuple(range(8)))
    indices = (2, 4, 6)
    token, _ = owner.assign(session.parent, session.parent, indices, 100)
    reference = object()
    owner.remember(token, [reference])
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    monkeypatch.setattr(tail.ray, "cancel", lambda *args, **kwargs: None)
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([reference], []))
    monkeypatch.setattr(tail.time, "monotonic", lambda: 1_000_000_000.0)

    def owned(item):
        for index, episode in enumerate(item.episodes):
            if owner.claim(session.parent, session.parent, index):
                yield episode
                owner.finish(session.parent, session.parent, index)
                session.local_indices.append(index)

    with stage.episode_iteration(owned):
        local = stage.process(original)
    session.pending[reference] = token, indices
    session.next_reclaim_probe = 0
    session.reclaim()
    session.thread = threading.Thread(target=lambda: None)
    session.dispatch_finished.set()
    session.thread.start()
    session.drain()
    merged = tail.merge_fragments(original, local, session.completed)
    assert merged.task_id == original.task_id
    assert len(merged.derivations) == len(original.episodes)
    assert all(len(ep.governance) == 1 for ep in merged.episodes)
    assert session.pending == {}
    assert session.received_tokens == []
    assert owner.snapshot()["reserved_bytes"] == 0


def test_started_helper_donates_pending_members_without_replaying_running_member(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 8, {})
    owner.register_work(call, "parent", "task", "quality", tuple(range(8)))
    assert owner.claim("parent", "parent", 0)
    first, _ = owner.assign("parent", "parent", (1, 2, 3, 4, 5), 10)
    owner.started(first, 1)
    assert owner.claim("parent", first, 1)
    second, _ = owner.assign("parent", first, (3, 4, 5), 10)
    owner.started(second, 1)
    assert owner.claim("parent", second, 3)
    third, _ = owner.assign("parent", second, (4, 5), 10)
    assert owner.assign("parent", first, (1,), 10) is None
    assert owner.valid(first) and owner.valid(second)
    assert owner.snapshot()["max_split_depth"] == 3
    assert owner.snapshot()["redistributed_helpers"] == 2
    assert owner.snapshot()["active_parents"]["parent"]["running_episodes"] == 3
    owner.started(third, 1)
    for index in (4, 5):
        assert owner.claim("parent", third, index)
        owner.finish("parent", third, index)
    assert owner.completed_work("parent", third) == (4, 5)
    owner.finish("parent", first, 1)
    assert not owner.claim("parent", first, 3)
    owner.finish("parent", second, 3)
    assert not owner.claim("parent", second, 4)
    assert owner.claim("parent", first, 2)
    owner.finish("parent", first, 2)
    assert owner.completed_work("parent", first) == (1, 2)


def test_transfer_loses_to_start_and_cancel_fences_every_generation(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 8, {})
    owner.register_work(call, "parent", "task", "quality", (0, 1, 2))
    assert owner.claim("parent", "parent", 0)
    assert owner.assign("parent", "parent", (0,), 10) is None
    child, _ = owner.assign("parent", "parent", (1, 2), 10)
    owner.started(child, 1)
    assert owner.claim("parent", child, 1)
    grandchild, _ = owner.assign("parent", child, (2,), 10)
    owner.cancel_parent("parent")
    assert not owner.valid(child) and not owner.valid(grandchild)
    with pytest.raises(ContractError, match="cancelled"):
        owner.claim("parent", child, 2)
    with pytest.raises(ContractError, match="cancelled"):
        owner.finish("parent", child, 1)
    owner.forget_parent("parent")
    assert not owner.work


def test_dispatch_rejects_stale_local_plan_before_serializing_mutating_input(monkeypatch):
    runtime = tail.TailRuntime(coordinator=None, group="group", cap=4, resources={}, blueprints={})
    session = tail._EpisodeSession(runtime, ExampleTagOperator(tag="checked"), task())
    session.running = 2

    def unexpected_serialization(*args, **kwargs):
        pytest.fail("stale work must be rejected before reading mutable Episode state")

    monkeypatch.setattr(tail, "slice_task", unexpected_serialization)
    assert not session.submit(session.parent, (2, 3))
    session.running = None
    session.local_indices.append(2)
    assert not session.submit(session.parent, (2, 3))


def test_close_discards_transient_work_even_without_helpers(monkeypatch):
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 4, {})
    owner.register_work(call, "parent", "task", "stage", (0, 1), 0)
    assert owner.snapshot()["active_parents"]["parent"]["running_episodes"] == 1
    assert owner.close()["active_parents"] == {}
    assert not owner.work


def test_multiround_helper_returns_only_owned_derivations_and_carried_publications(monkeypatch):
    owner = coordinator(monkeypatch, expected=1, budget=1_000_000)
    call = owner.begin("group", 1, 8, {})
    original = task()
    original.publication_results = (publication(original.episodes[3]),)
    previous = ExampleDerivationOperator()
    previous.name = "previous"
    previous.producer = type(previous.producer).from_parameters(
        name="previous", version="1", parameters={}
    )
    carried = previous.process(original)
    pristine = copy.deepcopy(carried)
    owner.register_work(call, "parent", original.task_id, "derived", tuple(range(8)))
    first, _ = owner.assign("parent", "parent", (1, 2, 3, 4), 100)
    children = []
    started = owner.started

    def start(token, amount):
        started(token, amount)
        if token == first:
            children.append(owner.assign("parent", first, (3, 4), 100)[0])

    monkeypatch.setattr(owner, "started", start)
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    fragments = []
    first_payload = tail._run_fragment(
        ExampleDerivationOperator(),
        tail.ray.cloudpickle.dumps(tail.slice_task(carried, (1, 2, 3, 4))),
        first,
        LocalControl(owner),
        "parent",
        (1, 2, 3, 4),
        setup=True,
    )
    indices, partial = tail.ray.cloudpickle.loads(first_payload)
    assert indices == (1, 2)
    assert not partial.publication_results
    fragments.append((indices, partial))
    second_payload = tail._run_fragment(
        ExampleDerivationOperator(),
        tail.ray.cloudpickle.dumps(tail.slice_task(carried, (3, 4))),
        children[0],
        LocalControl(owner),
        "parent",
        (3, 4),
        setup=True,
    )
    indices, partial = tail.ray.cloudpickle.loads(second_payload)
    assert indices == (3, 4)
    assert partial.publication_results == original.publication_results
    fragments.append((indices, partial))

    def locally_owned(item):
        for index, episode in enumerate(item.episodes):
            if owner.claim("parent", "parent", index):
                yield episode
                owner.finish("parent", "parent", index)

    stage = ExampleDerivationOperator()
    with stage.episode_iteration(locally_owned):
        local = stage.process(carried)
    result = tail.merge_fragments(pristine, local, fragments)
    assert result.task_id == original.task_id
    assert len(result.derivations) == 16
    assert all(len(ep.governance) == 2 for ep in result.episodes)
    assert result.publication_results == original.publication_results


def test_derivation_helper_identity_survives_actual_result_receiver(monkeypatch):
    owner = coordinator(monkeypatch, expected=1, budget=1_000_000)
    call = owner.begin("group", 1, 4, {})
    original = task()
    original.publication_results = (publication(original.episodes[3]),)
    stage = ExampleDerivationOperator()
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=4, resources={}, blueprints={}
    )
    session = tail._EpisodeSession(runtime, stage, original)
    owner.register_work(call, session.parent, original.task_id, stage.name, tuple(range(8)))
    indices = (1, 3)
    token, _ = owner.assign(session.parent, session.parent, indices, 100)
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    payload = tail._run_fragment(
        stage,
        tail.ray.cloudpickle.dumps(tail.slice_task(original, indices)),
        token,
        LocalControl(owner),
        session.parent,
        indices,
        setup=True,
    )
    session.pending[payload] = token, indices
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([payload], []))
    session.receive(timeout=0)
    ((received_indices, result),) = session.completed
    assert received_indices == indices
    assert isinstance(result, DerivationTask)
    assert result.task_id == original.task_id
    assert tuple(ep.ref for ep in result.episodes) == tuple(
        original.episodes[i].ref for i in indices
    )
    assert len(result.derivations) == 2
    assert result.publication_results == original.publication_results
    session.release()
    assert not session.pending
    assert owner.snapshot()["reserved_bytes"] == 0


def test_result_receiver_still_rejects_foreign_task_identity(monkeypatch):
    original = task()
    partial = tail.slice_task(original, (1, 3))
    partial.task_id = "foreign-task"
    owner = SimpleNamespace(completed_work=SimpleNamespace(remote=lambda *args: (1, 3)))
    runtime = tail.TailRuntime(coordinator=owner, group="group", cap=4, resources={}, blueprints={})
    session = tail._EpisodeSession(runtime, ExampleTagOperator(tag="checked"), original)
    payload = tail.ray.cloudpickle.dumps(((1, 3), partial))
    session.pending[payload] = "token", (1, 3)
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([payload], []))
    with pytest.raises(ContractError, match="coverage"):
        session.receive(timeout=0)


def test_helper_worker_loss_uses_existing_retry_policy(monkeypatch):
    stage = ExampleTagOperator(tag="reviewed")
    runtime = tail.TailRuntime(coordinator=None, group="group", cap=4, resources={}, blueprints={})
    session = tail._EpisodeSession(runtime, stage, task())
    reference = object()
    session.pending[reference] = ("token", (1,))
    monkeypatch.setattr(tail.ray, "wait", lambda *args, **kwargs: ([reference], []))

    def crash(_):
        raise tail.ray.exceptions.WorkerCrashedError()

    monkeypatch.setattr(tail.ray, "get", crash)
    calls = []

    def process(operator, item):
        calls.append(item)
        if len(calls) == 1:
            session.receive(timeout=0)
        return operator.process(item)

    result = StageAdapter(
        stage,
        failure_policy=FailurePolicy(max_attempts=2),
        stage_process=process,
        sleep=lambda _: None,
    ).process_batch([task()])
    assert len(calls) == 2
    assert len(result.outputs) == 1
    assert result.failures == ()
    assert result.metrics.retry_count == 1
    assert result.metrics.retry_category_counts == (("worker", 1),)


def test_memory_decline_returns_work_only_after_terminal_result(monkeypatch, caplog):
    owner = coordinator(monkeypatch, expected=1, budget=1_000_000)
    stage = ExampleTagOperator(tag="reviewed")
    stage.properties = OperatorProperties(
        deterministic=False, idempotent=False, has_side_effects=True, allows_retry=False
    )
    original = task(4)
    runtime = tail.TailRuntime(
        coordinator=LocalControl(owner), group="group", cap=4, resources={}, blueprints={}
    )
    runtime.call = owner.begin("group", 1, 4, {"num_cpus": 1})
    session = tail._EpisodeSession(runtime, stage, original)
    owner.register_work(runtime.call, session.parent, original.task_id, stage.name, (0, 1, 2, 3))
    indices = (1, 3)
    token, _ = owner.assign(session.parent, session.parent, indices, 100)
    reference = object()
    owner.remember(token, [reference])
    session.pending[reference] = token, indices
    payload = tail.ray.cloudpickle.dumps(tail.slice_task(original, indices))
    monkeypatch.setattr(tail, "read_memory_headroom", lambda: MemoryHeadroom(10000, 1000))
    monkeypatch.setattr(
        tail, "initialize_stage", lambda _: pytest.fail("declined helper must not initialize")
    )
    rejected = tail._run_fragment(
        stage, payload, token, LocalControl(owner), session.parent, indices, setup=True
    )
    assert isinstance(rejected, tail.NotStartedRevoked)
    assert rejected.reason == "memory_pressure"
    assert owner.leases[token]["started"] is False
    assert owner.reclaimed_work(session.parent) == ()
    assert owner.work[session.parent]["holders"][token]["pending"] == set(indices)
    assert "available_bytes=1000 margin_bytes=2000" in caplog.text
    assert "limit_bytes=10000" in caplog.text
    assert f"task_id={original.task_id}" in caplog.text
    assert f"payload_bytes={len(payload)} setup=True" in caplog.text
    assert "episode_count=2" in caplog.text
    assert "pid=" in caplog.text and "hostname=" in caplog.text
    broker = owner.resource_scope.broker.owner
    assert broker.grant_state(token) == "submitted"
    # Only observing the terminal ObjectRef permits releasing its grant and ownership.
    original_get = tail.ray.get
    monkeypatch.setattr(
        tail.ray, "get", lambda ref, **kwargs: rejected if ref is reference else original_get(ref)
    )
    monkeypatch.setattr(tail.ray, "wait", lambda refs, **kwargs: (list(refs), []))
    session.receive(timeout=0)
    assert not session.pending
    assert owner.reclaimed_work(session.parent) == indices
    assert owner.snapshot()["reserved_bytes"] == 0
    assert owner.snapshot()["rejections"]["worker_memory_pressure"] == 1
    assert broker.grant_state(token) == "terminal"
    session.process_reclaimed()
    for i, episode in enumerate(original.episodes):
        assert len(episode.governance) == int(i in indices)
    assert owner.reclaimed_work(session.parent) == ()
    assert session.completed[0][0] == indices
    assert owner.started(token, len(payload)) is False


@pytest.mark.parametrize("failure_site", ["setup", "episode"])
def test_started_helper_business_errors_still_propagate(monkeypatch, failure_site):
    owner = coordinator(monkeypatch, expected=1)
    call = owner.begin("group", 1, 4, {"num_cpus": 1})
    original = task(2)
    stage = ExampleTagOperator(tag="reviewed")
    owner.register_work(call, "parent", original.task_id, stage.name, (0, 1))
    token, _ = owner.assign("parent", "parent", (1,), 100)

    def fail(_):
        raise RuntimeError("business result uncertain")

    if failure_site == "setup":
        monkeypatch.setattr(tail, "initialize_stage", fail)
    else:
        monkeypatch.setattr(stage, "process_episode", fail)
    with pytest.raises(Exception, match="business result uncertain"):
        tail._run_fragment(
            stage,
            tail.ray.cloudpickle.dumps(tail.slice_task(original, (1,))),
            token,
            LocalControl(owner),
            "parent",
            (1,),
            setup=True,
        )
    assert owner.leases[token]["started"] is True
    with pytest.raises(ContractError, match="started helper"):
        owner.confirm_not_started("parent", token, "memory_pressure")
    assert owner.reclaimed_work("parent") == ()


def test_helper_inherits_typed_tolerance_but_parent_owns_denominator(monkeypatch):
    from recipe.common.core import EpisodeExecutionError, ExecutionContext, GovernanceOutcome

    owner = coordinator(monkeypatch, expected=1, budget=1_000_000)
    call = owner.begin("group", 1, 4, {})
    original = task(100)
    owner.register_work(call, "parent", original.task_id, "example_tag", tuple(range(100)))
    indices = (95, 96, 97, 98, 99)
    token, _ = owner.assign("parent", "parent", indices, 100)
    helper = ExampleTagOperator(tag="reviewed")

    def failure(episode):
        raise EpisodeExecutionError(
            "exhausted",
            context=ExecutionContext(
                stage_name=helper.name,
                episode_uid=episode.episode_uid,
            ),
        )

    monkeypatch.setattr(helper, "process_episode", failure)
    monkeypatch.setattr(tail.ray, "get", lambda value: value)
    payload = tail._run_fragment(
        helper,
        tail.ray.cloudpickle.dumps(tail.slice_task(original, indices)),
        token,
        LocalControl(owner),
        "parent",
        indices,
        setup=True,
        max_failed_episode_ratio=0.05,
    )
    completed, partial = tail.ray.cloudpickle.loads(payload)
    assert completed == indices
    assert all(e.terminal_outcome is GovernanceOutcome.FAILED for e in partial.episodes)
    parent_stage = ExampleTagOperator(tag="reviewed")

    def assemble(stage, item):
        with stage.episode_iteration(lambda t: iter(t.episodes[:95])):
            local = stage.process(item)
        return tail.merge_fragments(item, local, [(indices, partial)])

    result = StageAdapter(
        parent_stage,
        failure_policy=FailurePolicy(max_failed_episode_ratio=0.05),
        stage_process=assemble,
    ).process_batch([original])
    assert not result.failures and len(result.outputs) == 1
    assert sum(not e.is_active for e in result.outputs[0].episodes) == 5
