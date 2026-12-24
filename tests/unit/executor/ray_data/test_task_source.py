from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from recipe.executor.ray_data import task_source


def test_handoff_waits_for_request_and_preserves_one_payload() -> None:
    actor = task_source._TaskHandoffActorImpl()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for value in (b"first", b"second"):
            requested = pool.submit(actor.wait_requested)
            take = pool.submit(actor.take)
            assert requested.result(timeout=2) is True
            actor.submit(value)
            assert take.result(timeout=2) == (True, value)
        requested = pool.submit(actor.wait_requested)
        actor.close()
        assert requested.result(timeout=2) is False
        assert actor.take() == (False, None)


def test_source_reuses_one_request_future_until_payload_is_submitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    ready = []
    request = object()

    def wait_requested() -> object:
        calls.append("wait_requested")
        return request

    def submit(payload: bytes) -> bool:
        calls.append(payload)
        return True

    source = object.__new__(task_source.PullTaskSource)
    source._closed = False
    source._request = None
    source._on_request = None
    source._seal = None
    source._actor = SimpleNamespace(
        wait_requested=SimpleNamespace(remote=wait_requested),
        submit=SimpleNamespace(remote=submit),
    )
    monkeypatch.setattr(task_source.ray, "wait", lambda refs, **kwargs: (ready, []))
    monkeypatch.setattr(task_source.ray, "get", lambda ref: True)
    assert source.requested() is False
    assert source.requested() is False
    assert calls == ["wait_requested"]
    ready.append(request)
    assert source.requested() is True
    source.submit(b"payload")
    assert source._request is None
    assert calls == ["wait_requested", b"payload"]
    source._closed = True
    assert source.requested() is False


def test_read_worker_enables_object_fallback_before_yielding_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ray.data import DataContext

    context = DataContext.get_current()
    monkeypatch.setattr(context, "enable_fallback_to_arrow_object_ext_type", None)
    task = {"task_id": "source-task", "value": [1, 2, 3]}
    replies = iter([(True, task_source.ray.cloudpickle.dumps(task)), (False, None)])
    actor = SimpleNamespace(take=SimpleNamespace(remote=lambda: next(replies)))
    monkeypatch.setattr(task_source.ray, "get", lambda value: value)
    source = task_source._TaskHandoffDatasource(actor)

    blocks = list(source.get_read_tasks(parallelism=1)[0]())

    assert len(blocks) == 1
    assert blocks[0]["item"][0] == task
    assert context.enable_fallback_to_arrow_object_ext_type is True


@pytest.mark.parametrize("failed", [False, True])
def test_request_notification_wakes_once_and_preserves_rpc_failure(
    monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    from recipe.common.core.errors import ContractError

    future: Future[bool] = Future()
    ref = SimpleNamespace(future=lambda: future)
    notifications = []
    requests = []

    def request():
        requests.append(ref)
        return ref

    actor = SimpleNamespace(wait_requested=SimpleNamespace(remote=request))
    monkeypatch.setattr(task_source.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(task_source, "_TaskHandoffActor", SimpleNamespace(remote=lambda: actor))
    monkeypatch.setattr(
        task_source.ray, "wait", lambda refs, **kwargs: (refs if future.done() else [], [])
    )
    monkeypatch.setattr(task_source.ray, "get", lambda ref: future.result())
    source = task_source.PullTaskSource(on_request=lambda: notifications.append("ready"))
    assert source.requested() is False
    assert source.requested() is False
    assert requests == [ref]
    assert notifications == []
    if failed:
        error = ContractError("handoff lost")
        future.set_exception(error)
        with pytest.raises(ContractError) as caught:
            source.requested()
        assert caught.value is error
    else:
        future.set_result(True)
        assert source.requested() is True
        assert source.requested() is True
    assert notifications == ["ready"]


def _helper_source(monkeypatch: pytest.MonkeyPatch):
    probes: list[Future[bool]] = []
    notifications: list[str] = []

    def cooperate(command: str):
        assert command == "helper_candidate_snapshot"
        future: Future[bool] = Future()
        probes.append(future)
        return SimpleNamespace(future=lambda: future)

    actor = SimpleNamespace(cooperate=SimpleNamespace(remote=cooperate))
    monkeypatch.setattr(task_source.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(task_source, "_TaskHandoffActor", SimpleNamespace(remote=lambda: actor))
    monkeypatch.setattr(
        task_source.ray,
        "wait",
        lambda refs, **kwargs: ([ref for ref in refs if ref.future().done()], []),
    )
    monkeypatch.setattr(task_source.ray, "get", lambda ref: ref.future().result())
    source = task_source.PullTaskSource(on_request=lambda: notifications.append("ready"))
    return source, probes, notifications


@pytest.mark.parametrize("candidate", [False, True])
def test_helper_probe_completion_wakes_once_and_caches_same_revision(
    monkeypatch: pytest.MonkeyPatch, candidate: bool
) -> None:
    source, probes, notifications = _helper_source(monkeypatch)
    assert source.helper_candidate(progress_revision=10) is False
    assert source.helper_candidate(progress_revision=10) is False
    assert len(probes) == 1
    assert notifications == []
    probes[0].set_result(candidate)
    assert notifications == ["ready"]
    for _ in range(3):
        assert source.helper_candidate(progress_revision=10) is candidate
    assert len(probes) == 1
    assert notifications == ["ready"]
    assert source.helper_candidate(progress_revision=11) is False
    assert len(probes) == 2
    probes[1].set_result(not candidate)
    assert source.helper_candidate(progress_revision=11) is not candidate
    assert notifications == ["ready", "ready"]


@pytest.mark.parametrize("old_candidate", [False, True])
def test_old_helper_reply_starts_new_revision_probe_with_its_own_wake(
    monkeypatch: pytest.MonkeyPatch, old_candidate: bool
) -> None:
    source, probes, notifications = _helper_source(monkeypatch)
    assert source.helper_candidate(progress_revision=1) is False
    assert source.helper_candidate(progress_revision=2) is False
    assert len(probes) == 1
    probes[0].set_result(old_candidate)
    assert notifications == ["ready"]
    assert source.helper_candidate(progress_revision=2) is False
    assert len(probes) == 2
    assert source.helper_candidate(progress_revision=2) is False
    assert len(probes) == 2
    probes[1].set_result(not old_candidate)
    assert notifications == ["ready", "ready"]
    assert source.helper_candidate(progress_revision=2) is not old_candidate
    assert source.helper_candidate(progress_revision=2) is not old_candidate
    assert len(probes) == 2


def test_helper_probe_without_revision_preserves_legacy_requery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, probes, notifications = _helper_source(monkeypatch)
    assert source.helper_candidate() is False
    probes[0].set_result(False)
    assert source.helper_candidate() is False
    assert source.helper_candidate() is False
    assert len(probes) == 2
    probes[1].set_result(True)
    assert source.helper_candidate() is True
    assert notifications == ["ready", "ready"]
    source._closed = True
    assert source.helper_candidate() is False
    assert len(probes) == 2


def test_helper_probe_failure_wakes_and_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.common.core.errors import ContractError

    source, probes, notifications = _helper_source(monkeypatch)
    assert source.helper_candidate(progress_revision=1) is False
    error = ContractError("helper snapshot lost")
    probes[0].set_exception(error)
    assert notifications == ["ready"]
    with pytest.raises(ContractError) as caught:
        source.helper_candidate(progress_revision=1)
    assert caught.value is error


def test_stream_buffer_is_bounded_and_accounted_in_dataset_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ray.data import DataContext

    current = DataContext.get_current()
    previous_buffer = current._max_num_blocks_in_streaming_gen_buffer
    previous_block_size = current.target_max_block_size
    context = current.copy()
    calls = []

    def read(datasource, **kwargs):
        calls.append(kwargs)
        assert isinstance(datasource, task_source._TaskHandoffDatasource)
        return SimpleNamespace(context=context)

    source = object.__new__(task_source.PullTaskSource)
    source._actor = object()
    monkeypatch.setattr(task_source.ray.data, "read_datasource", read)
    dataset = source.dataset()
    assert dataset.context.target_max_block_size == 1
    assert current.target_max_block_size == previous_block_size
    assert dataset.context._max_num_blocks_in_streaming_gen_buffer == 16
    assert current._max_num_blocks_in_streaming_gen_buffer == previous_buffer
    assert calls == [
        {"override_num_blocks": 1, "ray_remote_args": {"max_retries": 0, "num_cpus": 0}}
    ]


@pytest.mark.parametrize("version", ["2.58.1", "2.59.0"])
def test_uncertified_ray_retains_native_buffer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, version: str
) -> None:
    context = SimpleNamespace(_max_num_blocks_in_streaming_gen_buffer=3)
    source = object.__new__(task_source.PullTaskSource)
    source._actor = object()
    monkeypatch.setattr(task_source.ray, "__version__", version)
    monkeypatch.setattr(
        task_source.ray.data,
        "read_datasource",
        lambda *args, **kwargs: SimpleNamespace(context=context),
    )
    assert source.dataset().context._max_num_blocks_in_streaming_gen_buffer == 3
    assert "retaining the Ray default" in caplog.text


def test_certified_ray_missing_buffer_fails_without_inventing_a_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.common.core.errors import ContractError

    context = SimpleNamespace()
    source = object.__new__(task_source.PullTaskSource)
    source._actor = object()
    monkeypatch.setattr(task_source.ray, "__version__", "2.58.0")
    monkeypatch.setattr(
        task_source.ray.data,
        "read_datasource",
        lambda *args, **kwargs: SimpleNamespace(context=context),
    )
    with pytest.raises(ContractError, match="missing its stream buffer"):
        source.dataset()
    assert not hasattr(context, "_max_num_blocks_in_streaming_gen_buffer")
