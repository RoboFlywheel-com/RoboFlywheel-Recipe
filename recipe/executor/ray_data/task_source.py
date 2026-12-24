"""Consumer-requested, attempt-local handoff into Ray Data."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any, cast

import pandas as pd  # type: ignore[import-untyped]
import ray
from ray.data import Dataset
from ray.data.block import BlockMetadata
from ray.data.datasource import Datasource, ReadTask

from recipe.common.core.errors import ContractError
from recipe.executor.ray_data.cooperative_tail import TailCoordinator
from recipe.executor.ray_data.diagnostics import configure_arrow_object_fallback


class _TaskHandoffActorImpl:
    def __init__(self) -> None:
        self._payload: bytes | None = None
        self._requested = False
        self._closed = False
        self._submitted = 0
        self._cooperation: TailCoordinator | None = None
        self._condition = threading.Condition()

    def wait_requested(self) -> bool:
        with self._condition:
            self._condition.wait_for(lambda: self._requested or self._closed)
            return self._requested and not self._closed

    def submit(self, payload: bytes) -> None:
        with self._condition:
            if self._closed or not self._requested or self._payload is not None:
                raise ContractError("Task handoff has no outstanding consumer request")
            if not isinstance(payload, bytes) or not payload:
                raise ContractError("Task handoff requires non-empty serialized bytes")
            self._payload = payload
            self._submitted += 1
            self._requested = False
            self._condition.notify_all()

    def take(self) -> tuple[bool, bytes | None]:
        with self._condition:
            if self._closed:
                return False, None
            self._requested = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._payload is not None or self._closed)
            payload = self._payload
            self._payload = None
            self._condition.notify_all()
            return payload is not None, payload

    def seal(self) -> None:
        """Close only after a submitted slot was taken; results can drain concurrently."""
        with self._condition:
            self._condition.wait_for(lambda: self._payload is None or self._closed)
            self._closed = True
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def execution_progress(self) -> tuple[bool, int]:
        """Expose source exhaustion, independently of consumer backpressure."""
        with self._condition:
            return self._closed, self._submitted

    @ray.method(concurrency_group="cooperation")  # type: ignore[untyped-decorator]
    def cooperate(self, command: str, *args: Any) -> Any:
        if command == "configure":
            self._cooperation = TailCoordinator(
                expected_tasks=None,
                workspace_budget_bytes=args[0],
                resource_scope=args[1] if len(args) > 1 else None,
            )
            return None
        owner = self._cooperation
        if owner is None:
            raise ContractError("cooperative source control has not been configured")
        with self._condition:
            if self._closed:
                owner.expected_tasks = self._submitted
            submitted = self._submitted
        if command == "helper_candidate_snapshot":
            return owner.helper_candidate_snapshot(submitted)
        return getattr(owner, command)(*args)


_TaskHandoffActor = cast(Any, ray.remote)(
    num_cpus=0, max_concurrency=8, concurrency_groups={"cooperation": 1}
)(_TaskHandoffActorImpl)


class _TaskHandoffDatasource(Datasource):  # type: ignore[misc]
    def __init__(self, actor: Any) -> None:
        self._actor = actor

    def estimate_inmemory_data_size(self) -> None:
        return None

    def get_read_tasks(
        self,
        parallelism: int,
        per_task_row_limit: int | None = None,
        data_context: object | None = None,
    ) -> list[ReadTask]:
        del parallelism, per_task_row_limit, data_context
        actor = self._actor

        def read() -> Any:
            configure_arrow_object_fallback()
            while True:
                present, payload = ray.get(actor.take.remote())
                if not present:
                    return
                yield pd.DataFrame({"item": [ray.cloudpickle.loads(payload)]})

        return [ReadTask(read, BlockMetadata(num_rows=None, size_bytes=None, exec_stats=None))]


_STREAMING_BUFFER_BLOCKS = 16
_STREAMING_BUFFER_RAY_VERSION = "2.58.0"
_LOGGER = logging.getLogger(__name__)


class PullTaskSource:
    """One transfer payload, with no limit on submitted or executing Task counts."""

    def __init__(self, *, on_request: Callable[[], None] | None = None) -> None:
        if not ray.is_initialized():
            raise ContractError("Task source requires an initialized Ray cluster")
        self._actor = _TaskHandoffActor.remote()
        self._closed = False
        self._request: Any | None = None
        self._on_request = on_request
        self._seal: Any | None = None
        self._helper_probe: Any | None = None
        self._helper_probe_revision: int | None = None
        self._helper_result: tuple[int, bool] | None = None

    def helper_candidate(self, progress_revision: int | None = None) -> bool:
        if self._closed:
            return False
        if (
            progress_revision is not None
            and self._helper_result is not None
            and self._helper_result[0] == progress_revision
        ):
            return self._helper_result[1]
        if self._helper_probe is None:
            self._start_helper_probe(progress_revision)
            return False
        if not ray.wait([self._helper_probe], timeout=0)[0]:
            return False
        probe, self._helper_probe = self._helper_probe, None
        result = bool(ray.get(probe))
        query_revision = self._helper_probe_revision
        if query_revision is not None:
            self._helper_result = (query_revision, result)
        if progress_revision != query_revision:
            # An old reply cannot decide a newer frontier. Its replacement has
            # its own completion notification, so the consumer can wait again.
            self._start_helper_probe(progress_revision)
            return False
        return result

    def _start_helper_probe(self, progress_revision: int | None) -> None:
        self._helper_probe_revision = progress_revision
        self._helper_probe = self._actor.cooperate.remote("helper_candidate_snapshot")
        if self._on_request is not None:
            notify = self._on_request
            self._helper_probe.future().add_done_callback(lambda _: notify())

    def requested(self) -> bool:
        if self._closed:
            return False
        if self._request is None:
            self._request = self._actor.wait_requested.remote()
            if self._on_request is not None:
                notify = self._on_request
                self._request.future().add_done_callback(lambda _: notify())
        ready, _ = ray.wait([self._request], num_returns=1, timeout=0)
        return bool(ready) and bool(ray.get(self._request))

    def submit(self, payload: bytes) -> None:
        if self._seal is not None:
            raise ContractError("Task source no longer accepts input after a generation seal")
        ray.get(self._actor.submit.remote(payload))
        self._request = None

    def request_seal(self) -> None:
        if self._seal is None and not self._closed:
            self._seal = self._actor.seal.remote()
            if self._on_request is not None:
                notify = self._on_request
                self._seal.future().add_done_callback(lambda _: notify())

    def seal_complete(self) -> bool:
        if self._closed:
            return True
        if self._seal is None:
            return False
        ready, _ = ray.wait([self._seal], num_returns=1, timeout=0)
        if not ready:
            return False
        ray.get(self._seal)
        self._closed = True
        return True

    def dataset(self) -> Dataset:
        # A destructive source cannot reproduce earlier generator output on retry.
        # Propagate read loss to the runner, which rebuilds from the frozen plan.
        dataset = ray.data.read_datasource(
            _TaskHandoffDatasource(self._actor),
            override_num_blocks=1,
            ray_remote_args={"max_retries": 0, "num_cpus": 0},
        )
        # Ray seals a copy per Dataset; never tune the process-wide default while
        # independently admitted Datasets are being built or executed.
        dataset.context.target_max_block_size = 1
        # A single read task must feed the pool between Ray scheduler polls. Set
        # the copied Dataset context, so Ray also budgets the bounded buffer; a
        # per-task remote override would leave its memory estimate at two blocks.
        if ray.__version__ == _STREAMING_BUFFER_RAY_VERSION:
            if not hasattr(dataset.context, "_max_num_blocks_in_streaming_gen_buffer"):
                raise ContractError(
                    "Certified Ray Task source is missing its stream buffer setting"
                )
            dataset.context._max_num_blocks_in_streaming_gen_buffer = _STREAMING_BUFFER_BLOCKS
        else:
            _LOGGER.warning(
                "stage=Read_TaskHandoff ray_version=%s: stream buffer tuning requires %s; "
                "retaining the Ray default",
                ray.__version__,
                _STREAMING_BUFFER_RAY_VERSION,
            )
        return dataset

    @property
    def execution_progress_handle(self) -> Any:
        return self._actor

    def close(self) -> None:
        if not self._closed:
            ray.get(self._actor.close.remote())
            self._closed = True

    def shutdown(self) -> None:
        self.close()
        ray.kill(self._actor)
