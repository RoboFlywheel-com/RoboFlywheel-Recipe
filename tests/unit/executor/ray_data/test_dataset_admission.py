import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from recipe.common.core.errors import ContractError
from recipe.common.core.models import EpisodeRef, SourceRef
from recipe.common.core.tasks import EpisodeRefTask
from recipe.executor.ray_data.dataset_admission import DatasetTaskAdmission


def test_control_pressure_yields_without_advancing_or_registering_twice(tmp_path):
    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY

    pulled, admitted = [], []
    available = False

    def tasks():
        for index in range(2):
            pulled.append(index)
            yield task(index)

    def admit(task_id, rows, dataset_id, size):
        if not available:
            return False
        admitted.append((task_id, rows, dataset_id, size))
        return True

    admission = DatasetTaskAdmission(
        datasets=(("d", tasks()),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=lambda _: None,
        task_payload_admitted=admit,
    )
    try:
        assert admission.pull() is DATASET_BOUNDARY
        assert type(admission._pending_payload) is int
        assert admission._db.execute("SELECT source_payload FROM task").fetchall() == [
            (b"payload",)
        ]
        statements = []
        admission._db.set_trace_callback(statements.append)
        assert admission.pull() is DATASET_BOUNDARY
        assert not any("SELECT source_payload " in statement for statement in statements)
        assert pulled == [0] and not admitted
        available = True
        assert admission.pull() == b"payload"
        assert admission._db.execute("SELECT source_payload FROM task").fetchall() == [(None,)]
        assert admission.pull() == b"payload"
        assert pulled == [0, 1] and len(admitted) == 2
        assert admission._db.execute("SELECT COUNT(*) FROM task").fetchone() == (2,)
    finally:
        admission.close()


def task(index: int) -> EpisodeRefTask:
    return EpisodeRefTask.from_refs(
        (
            EpisodeRef.from_source(
                SourceRef(
                    format_name="lerobot_v21",
                    dataset_uri="file:///dataset",
                    episode_key=str(index),
                    source_order=index,
                )
            ),
        )
    )


def test_pull_has_no_task_count_admission_cap_and_flushes_tail(tmp_path: Path) -> None:
    tasks = tuple(task(i) for i in range(257))
    received = []
    durable = []

    def complete(dataset_id: str) -> None:
        assert len(received) == 257
        durable.extend(received)

    admission = DatasetTaskAdmission(
        datasets=(("dataset", iter(tasks)),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda task: b"payload",
        terminal_consumer=received.append,
        dataset_completion_consumer=complete,
    )
    try:
        # More than the old 64 Task cap may be submitted without any terminal.
        for _ in tasks:
            assert admission.pull() == b"payload"
        assert admission.pull() is None
        assert not durable
        for item in reversed(tasks):
            admission.terminal(
                SimpleNamespace(episode_uids=tuple(ref.episode_uid for ref in item.episode_refs))
            )
        admission.verify_complete()
        assert len(durable) == 257
        assert not admission._completions
        assert not any(isinstance(value, dict) and value for value in vars(admission).values())
    finally:
        admission.close()


def test_duplicate_terminal_is_rejected_before_consumer(tmp_path: Path) -> None:
    item = task(0)
    admission = DatasetTaskAdmission(
        datasets=(("dataset", [item]),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda task: b"payload",
        terminal_consumer=lambda result: None,
    )
    try:
        admission.pull()
        result = SimpleNamespace(episode_uids=(item.episode_refs[0].episode_uid,))
        admission.terminal(result)
        with pytest.raises(ContractError, match="duplicate"):
            admission.terminal(result)
    finally:
        admission.close()


@pytest.mark.parametrize("failure_point", ["terminal", "admission", "prepare"])
def test_pull_failure_stops_consumer_before_source_shutdown(
    monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    import threading

    from recipe.common.core.errors import FailurePolicy
    from recipe.executor.ray_data import ExecutionResult, RayDataExecutor
    from recipe.executor.ray_data import executor as executor_module

    monkeypatch.setattr(executor_module.ray, "is_initialized", lambda: True)
    closed = threading.Event()
    events = []
    failure = RuntimeError("injected Driver failure")

    class Source:
        def __init__(self, *, on_request):
            pass

        def requested(self):
            return failure_point == "admission"

        def close(self):
            closed.set()

        def shutdown(self):
            assert events[-1] == "consumer-stopped"
            events.append("shutdown")

    class Admission:
        def __init__(self, **kwargs):
            pass

        def terminal(self, item):
            events.append("terminal")
            raise failure

        def pull(self):
            if failure_point == "prepare":
                return b"payload"
            raise failure

        def poll_completions(self):
            return False

        def close(self):
            events.append("admission-close")

    class Receiver:
        def prepare(self, item):
            events.append("prepare")
            raise failure

        def poll(self):
            pass

        def can_admit(self):
            return True

        def complete_dataset(self, dataset_id):
            raise AssertionError("failed preparation must not publish")

        def task_admitted(self, episode_count, dataset_id=""):
            pass

    def execute(self, pipeline, **kwargs):
        relay = kwargs["terminal_event_consumer"]
        try:
            if failure_point == "admission":
                assert closed.wait(timeout=5)
            relay("first")
        finally:
            events.append("consumer-stopped")
        return ExecutionResult((), (), ())

    monkeypatch.setattr(executor_module, "PullTaskSource", Source)
    monkeypatch.setattr(executor_module, "DatasetTaskAdmission", Admission)
    monkeypatch.setattr(RayDataExecutor, "execute_admitted_pipeline", execute)
    with pytest.raises(RuntimeError) as caught:
        RayDataExecutor()._execute_pull_stream(
            object(),
            datasets=(("stream", ()),),
            run_id="failure-drain",
            checkpoint_enabled=False,
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda item: None,
            result_receiver=Receiver() if failure_point == "prepare" else None,
        )
    assert caught.value is failure
    expected = [] if failure_point == "admission" else [failure_point]
    assert events == expected + ["consumer-stopped", "shutdown", "admission-close"]


def test_complete_tasks_keep_index_size_independent_of_episode_count(tmp_path: Path) -> None:
    sizes = []
    for episode_count in (10, 20000):
        uids = tuple(f"uid-{index:08d}" for index in range(episode_count))
        item = SimpleNamespace(task_id="task", episode_uids=uids)
        path = tmp_path / f"{episode_count}.sqlite"
        received = []
        completed = []
        admission = DatasetTaskAdmission(
            datasets=(("dataset", (item,)),),
            index_path=path,
            serialize_task=lambda _: b"payload",
            terminal_consumer=received.append,
            dataset_completion_consumer=completed.append,
            task_identity=lambda task: task.task_id,
            task_uids=lambda task: task.episode_uids,
            terminal_task_identity=lambda result: result.task_id,
        )
        try:
            assert admission.pull() == b"payload"
            assert admission.pull() is None
            assert completed == []
            admission.terminal(SimpleNamespace(task_id="task", episode_uids=tuple(reversed(uids))))
            admission.verify_complete()
            assert len(received) == 1
            assert completed == ["dataset"]
            with sqlite3.connect(path) as database:
                assert (
                    database.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name='uid'"
                    ).fetchone()
                    is None
                )
        finally:
            admission.close()
        sizes.append(path.stat().st_size)
    assert sizes[1] == sizes[0]


@pytest.mark.parametrize(
    ("result_task", "result_uids", "message"),
    [
        ("unknown", ("first", "second"), "unknown"),
        ("task", ("first", "foreign"), "coverage"),
        ("task", ("first",), "coverage"),
        ("task", ("first", "second", "extra"), "coverage"),
        ("task", ("first", "first"), "unique"),
        ("task", ("first", ""), "unique"),
    ],
)
def test_complete_task_rejects_bad_results_before_consumer(
    tmp_path: Path,
    result_task: str,
    result_uids: tuple[str, ...],
    message: str,
) -> None:
    item = SimpleNamespace(task_id="task", episode_uids=("first", "second"))
    received = []
    admission = DatasetTaskAdmission(
        datasets=(("dataset", (item,)),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=received.append,
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        terminal_task_identity=lambda result: result.task_id,
    )
    try:
        admission.pull()
        admission.pull()
        with pytest.raises(ContractError, match=message):
            admission.terminal(SimpleNamespace(task_id=result_task, episode_uids=result_uids))
        assert not received
        with pytest.raises(ContractError, match="before durable"):
            admission.verify_complete()
        admission.terminal(item)
        with pytest.raises(ContractError, match="duplicate"):
            admission.terminal(item)
        assert len(received) == 1
        admission.verify_complete()
    finally:
        admission.close()


def test_complete_dataset_waits_for_out_of_order_tasks_and_successful_consumer(
    tmp_path: Path,
) -> None:
    tasks = [SimpleNamespace(task_id=f"task-{i}", episode_uids=(f"uid-{i}",)) for i in range(3)]
    completed = []
    received = []
    fail = True

    def consume(item: object) -> None:
        if fail:
            raise RuntimeError("consumer failed")
        received.append(item)

    admission = DatasetTaskAdmission(
        datasets=(("a", tasks[:2]), ("b", tasks[2:])),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=consume,
        dataset_completion_consumer=completed.append,
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
        terminal_task_identity=lambda result: result.task_id,
    )
    try:
        for _ in tasks:
            admission.pull()
        admission.pull()
        with pytest.raises(RuntimeError, match="consumer failed"):
            admission.terminal(tasks[2])
        assert not completed
        fail = False
        admission.terminal(tasks[2])
        assert completed == ["b"]
        admission.terminal(tasks[1])
        assert completed == ["b"]
        admission.terminal(tasks[0])
        assert completed == ["b", "a"]
        admission.verify_complete()
    finally:
        admission.close()


def test_partial_results_still_reject_mixed_and_repeated_uids(tmp_path: Path) -> None:
    tasks = [
        SimpleNamespace(task_id="a", episode_uids=("a1", "a2")),
        SimpleNamespace(task_id="b", episode_uids=("b1",)),
    ]
    received = []
    completed = []
    admission = DatasetTaskAdmission(
        datasets=(("dataset", tasks),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=received.append,
        dataset_completion_consumer=completed.append,
        task_identity=lambda task: task.task_id,
        task_uids=lambda task: task.episode_uids,
    )
    try:
        admission.pull()
        admission.pull()
        admission.pull()
        with pytest.raises(ContractError, match="mixed"):
            admission.terminal(SimpleNamespace(episode_uids=("a1", "b1")))
        admission.terminal(SimpleNamespace(episode_uids=("a1",)))
        with pytest.raises(ContractError, match="duplicate"):
            admission.terminal(SimpleNamespace(episode_uids=("a1",)))
        assert not completed
        admission.terminal(SimpleNamespace(episode_uids=("b1",)))
        admission.terminal(SimpleNamespace(episode_uids=("a2",)))
        assert completed == ["dataset"]
        assert len(received) == 3
        admission.verify_complete()
    finally:
        admission.close()


def test_async_completion_waits_for_durable_notification_and_yields_input(tmp_path: Path) -> None:
    from concurrent.futures import Future

    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY

    completed: Future[None] = Future()
    requests = []
    item = task(0)
    admission = DatasetTaskAdmission(
        datasets=(("first", [item]), ("second", [])),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=lambda _: pytest.fail("async receiver must own ingestion"),
        dataset_completion_submitter=lambda dataset_id: (requests.append(dataset_id), completed)[1],
    )
    try:
        assert admission.pull() == b"payload"
        result = SimpleNamespace(episode_uids=(item.episode_refs[0].episode_uid,))
        assert not admission.try_terminal(result, lambda _: False)
        assert admission.try_terminal(result, lambda _: True)
        assert admission.pull() is DATASET_BOUNDARY
        assert requests == ["first"]
        assert admission.completed_dataset_count == 0
        assert admission.pull() is DATASET_BOUNDARY
        assert requests == ["first", "second"]
        assert admission.pull() is None
        with pytest.raises(ContractError, match="before durable"):
            admission.verify_complete()
        completed.set_result(None)
        assert not admission.poll_completions()
        admission.verify_complete()
    finally:
        admission.close()


def test_async_provenance_is_validated_before_receiver_and_errors_propagate(tmp_path: Path) -> None:
    from concurrent.futures import Future

    completed: Future[None] = Future()
    item = task(0)
    admission = DatasetTaskAdmission(
        datasets=(("dataset", [item]),),
        index_path=tmp_path / "index.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=lambda _: None,
        dataset_completion_submitter=lambda _: completed,
    )
    try:
        admission.pull()
        with pytest.raises(ContractError, match="unknown"):
            admission.try_terminal(
                SimpleNamespace(episode_uids=("unknown",)),
                lambda _: pytest.fail("invalid result reached processing owner"),
            )
        admission.try_terminal(
            SimpleNamespace(episode_uids=(item.episode_refs[0].episode_uid,)), lambda _: True
        )
        admission.pull()
        completed.set_exception(OSError("commit failed"))
        with pytest.raises(OSError, match="commit failed"):
            admission.poll_completions()
        assert admission.completed_dataset_count == 0
    finally:
        admission.close()


@pytest.mark.parametrize("operation", ["pull", "terminal"])
def test_scratch_transactions_roll_back_partial_uid_updates(tmp_path: Path, operation: str) -> None:
    first = SimpleNamespace(task_id="first", episode_uids=("a", "b"))
    overlap = SimpleNamespace(task_id="overlap", episode_uids=("new", "a"))
    admission = DatasetTaskAdmission(
        datasets=(("dataset", [first, overlap]),),
        index_path=tmp_path / "scratch.sqlite",
        serialize_task=lambda item: b"payload",
        terminal_consumer=lambda item: None,
        task_identity=lambda item: item.task_id,
        task_uids=lambda item: item.episode_uids,
    )
    try:
        assert admission.pull() == b"payload"
        if operation == "pull":
            with pytest.raises(ContractError, match="overlapping"):
                admission.pull()
            assert admission._db.execute("SELECT id FROM task").fetchall() == [("first",)]
            assert admission._db.execute("SELECT id FROM uid ORDER BY id").fetchall() == [
                ("a",),
                ("b",),
            ]
        else:
            admission._db.execute(
                "CREATE TRIGGER reject_second BEFORE UPDATE ON uid WHEN NEW.id='b' "
                "BEGIN SELECT RAISE(ABORT, 'injected terminal write failure'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="injected terminal"):
                admission.terminal(first)
            assert admission._db.execute("SELECT received FROM uid ORDER BY id").fetchall() == [
                (0,),
                (0,),
            ]
            assert admission._db.execute("SELECT pending FROM task").fetchone() == (2,)
            admission._db.execute("DROP TRIGGER reject_second")
            admission.terminal(first)
            assert admission._db.execute("SELECT pending FROM task").fetchone() == (0,)
        assert not admission._db.in_transaction
    finally:
        admission.close()


def test_dataset_credit_waits_before_iterator_and_empty_completion(tmp_path):
    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY
    from recipe.govern.pipeline.result_handoff import ResultHandoff

    box = ResultHandoff(budget_bytes=20000, run_id="empty")
    assert box.try_acquire(18000)
    visited = []

    def empty():
        visited.append("opened")
        yield from ()

    admission = DatasetTaskAdmission(
        datasets=(("empty", empty()),),
        index_path=tmp_path / "empty.sqlite",
        serialize_task=lambda _: pytest.fail("empty dataset serialized a task"),
        terminal_consumer=lambda _: None,
        dataset_admitted=box.dataset_admitted,
        dataset_completion_submitter=box.complete_dataset,
    )
    try:
        assert admission.pull() is DATASET_BOUNDARY
        assert admission.pull() is DATASET_BOUNDARY
        assert visited == [] and admission.registered_dataset_count == 1
        box.release(18000)
        assert admission.pull() is DATASET_BOUNDARY
        assert visited == ["opened"]
        box.take(allow_results=False).future.set_result(None)
        assert not admission.poll_completions()
        assert admission.pull() is None
        admission.verify_complete()
        assert box.snapshot()["total_reserved_bytes"] == 0
    finally:
        admission.close()


def test_replay_yields_control_without_registering_boundary_as_task(tmp_path):
    from recipe.executor.ray_data.dataset_admission import DATASET_BOUNDARY

    admission = DatasetTaskAdmission(
        datasets=(("d", (DATASET_BOUNDARY, task(0))),),
        index_path=tmp_path / "replay.sqlite",
        serialize_task=lambda _: b"payload",
        terminal_consumer=lambda _: None,
    )
    try:
        assert admission.pull() is DATASET_BOUNDARY
        assert admission._db.execute("SELECT COUNT(*) FROM task").fetchone() == (0,)
        assert admission.pull() == b"payload"
    finally:
        admission.close()
