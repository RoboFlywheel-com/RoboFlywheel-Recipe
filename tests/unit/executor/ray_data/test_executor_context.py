from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
from ray.data import DataContext

from recipe.common.core import FailurePolicy
from recipe.executor.ray_data import executor as executor_module
from recipe.executor.ray_data import task_source
from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor


@pytest.mark.parametrize("entrypoint", ["pipeline", "plan"])
@pytest.mark.parametrize("failed", [False, True])
def test_admitted_datasets_keep_context_isolated_during_overlap(
    monkeypatch: pytest.MonkeyPatch, entrypoint: str, failed: bool
) -> None:
    default = DataContext.get_current()
    original_block_size = default.target_max_block_size
    original_buffer = default._max_num_blocks_in_streaming_gen_buffer
    entered = [Event(), Event()]
    release = [Event(), Event()]
    contexts = []
    failure = OSError("dataset A failed")
    monkeypatch.setattr(
        task_source.ray.data,
        "read_datasource",
        lambda *args, **kwargs: SimpleNamespace(context=DataContext.get_current().copy()),
    )
    monkeypatch.setattr(executor_module, "slice_execution_groups", lambda *args, **kwargs: ())

    def execute(index):
        executor = RayDataExecutor()
        source = object.__new__(task_source.PullTaskSource)
        source._actor = object()

        def stages(**kwargs):
            context = kwargs["input_dataset"].context
            contexts.append(context)
            assert context is not default
            assert context.target_max_block_size == 1
            assert context.op_resource_reservation_ratio == default.op_resource_reservation_ratio
            entered[index].set()
            assert release[index].wait(10)
            assert context.target_max_block_size == 1
            if failed and index == 0:
                raise failure
            return ExecutionResult((), (), ())

        monkeypatch.setattr(executor, "_execute_stages", stages)
        pipeline = SimpleNamespace(stages=(object(),))
        common = dict(source=source, terminal_event_consumer=lambda row: None)
        if entrypoint == "pipeline":
            return executor.execute_admitted_pipeline(
                pipeline, failure_policy=FailurePolicy(), **common
            )
        plan = SimpleNamespace(
            is_multi_pass=False,
            pipeline=pipeline,
            physical_plan=SimpleNamespace(groups=()),
            failure_policy=FailurePolicy(),
        )
        return executor.execute_admitted_plan(
            plan, start_stage_index=0, run_id="context", checkpoint_enabled=False, **common
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            first = pool.submit(execute, 0)
            assert entered[0].wait(10)
            second = pool.submit(execute, 1)
            assert entered[1].wait(10)
            assert default.target_max_block_size == original_block_size
            release[0].set()
            if failed:
                with pytest.raises(OSError) as caught:
                    first.result(timeout=10)
                assert caught.value is failure
            else:
                first.result(timeout=10)
            assert not second.done()
            assert default.target_max_block_size == original_block_size
            release[1].set()
            second.result(timeout=10)
        finally:
            for event in release:
                event.set()
    assert len(contexts) == 2
    assert contexts[0] is not contexts[1]
    assert default.target_max_block_size == original_block_size
    assert default._max_num_blocks_in_streaming_gen_buffer == original_buffer


def test_admitted_source_build_failure_preserves_default_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default = DataContext.get_current()
    original = default.target_max_block_size
    failure = OSError("cannot construct source")

    def dataset():
        assert default.target_max_block_size == original
        raise failure

    source = SimpleNamespace(dataset=dataset, execution_progress_handle=None)
    with pytest.raises(OSError) as caught:
        RayDataExecutor().execute_admitted_pipeline(
            SimpleNamespace(stages=()),
            source=source,
            failure_policy=FailurePolicy(),
            terminal_event_consumer=lambda row: None,
        )
    assert caught.value is failure
    assert default.target_max_block_size == original


def test_admission_window_changes_only_with_actual_facts() -> None:
    windows = []
    publish = executor_module._source_admission_publisher(12, windows.append)
    publish(0, 0, 0)
    publish(0, 0, 0)
    publish(2, 1, 3)
    publish(2, 1, 3)
    publish(0, 1, 3)
    assert [window.revision for window in windows] == [0, 1, 2]
    assert [window.task_credits for window in windows] == [12, 12, 12]
    assert [
        (window.active_tasks, window.pending_tasks, window.resident_actors) for window in windows
    ] == [(0, 0, 0), (2, 1, 3), (0, 1, 3)]
    # Byte credit belongs to the existing shared inbox, not another SDK owner.
    assert all(window.byte_credits == 0 for window in windows)
    reduced = []
    executor_module._source_admission_publisher(3, reduced.append)(0, 0, 0)
    assert reduced[0].task_credits == 3
    assert windows[-1].task_credits == 12
