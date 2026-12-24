"""Task-level recovery from committed, immutable Writer result shards."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from recipe.common.core.errors import (
    ContractError,
    DataInvariantError,
)
from recipe.common.core.models import DatasetManifest
from recipe.common.core.tasks import EpisodeRefTask
from recipe.executor.memory_pressure import default_result_processing_budget_bytes
from recipe.executor.ray_data.executor import ExecutionResult, RayDataExecutor
from recipe.govern.checkpoint.result_shards import (
    ResultShardFiles,
)
from recipe.govern.governance.replay_records import PreparedTaskReplay, ReplayEncodingSpec
from recipe.govern.observability.observer import RunObserver
from recipe.govern.pipeline.planning import ExecutionPlan
from recipe.govern.pipeline.task_accounting import TaskStreamAccounting
from recipe.govern.pipeline.task_plan_store import TaskPlanSource
from recipe.govern.stages.writers.governance import GovernanceTaskResult


class ShardCheckpointTaskRunner:
    """Commit a complete Task before exposing its Writer result to finalization."""

    def __init__(
        self,
        *,
        run_id: str,
        source_fingerprint: str,
        checkpoint_path: Path,
        actor: Any,
        source: TaskPlanSource,
        accounting: TaskStreamAccounting,
        accounting_path: Path,
        executor: RayDataExecutor,
        plan: ExecutionPlan,
        start_stage_index: int,
        observer: RunObserver,
        before_commit_result: Callable[[GovernanceTaskResult], GovernanceTaskResult] | None = None,
        on_result: Callable[[GovernanceTaskResult], bool | None],
        on_replay_records: Callable[[PreparedTaskReplay], bool | None] | None = None,
        replay_encoding_spec: Callable[[DatasetManifest], ReplayEncodingSpec] | None = None,
        on_committed_task: Callable[[EpisodeRefTask, DatasetManifest], None] | None = None,
        on_restored_task: Callable[[EpisodeRefTask, DatasetManifest], None] | None = None,
        on_dataset_complete: Callable[
            [str, Callable[[BaseException], None]], Callable[[], bool] | None
        ]
        | None,
        settled_datasets: Callable[[str], bool] | None = None,
        on_ingestion_flush: Callable[[], None] | None = None,
        on_progress: Callable[[], None] | None = None,
        persisted_inputs: Callable[[EpisodeRefTask, DatasetManifest], Mapping[str, object] | None]
        | None = None,
        result_processing_memory_budget_bytes: int | None = None,
        result_commit_batch_size: int = 1,
    ) -> None:
        self.run_id = run_id
        self.source_fingerprint = source_fingerprint
        self.actor = actor
        self.source = source
        self.accounting = accounting
        self.files = ResultShardFiles(checkpoint_path, run_id=run_id)
        self.accounting_path = accounting_path
        self.executor = executor
        self.plan = plan
        self.start_stage_index = start_stage_index
        self.observer = observer
        self.before_commit_result = before_commit_result
        self.on_result = on_result
        if (on_replay_records is None) != (replay_encoding_spec is None):
            raise ValueError("prepared replay requires both encoding specification and consumer")
        self.on_replay_records = on_replay_records
        self.replay_encoding_spec = replay_encoding_spec
        self.on_committed_task = on_committed_task
        self.on_restored_task = on_restored_task
        self.on_dataset_complete = on_dataset_complete
        self.settled_datasets = settled_datasets
        self.on_ingestion_flush = on_ingestion_flush
        self.on_progress = on_progress
        self.persisted_inputs = persisted_inputs
        self.result_commit_batch_size = result_commit_batch_size
        self.budget_bytes = (
            default_result_processing_budget_bytes()
            if result_processing_memory_budget_bytes is None
            else result_processing_memory_budget_bytes
        )
        self.processing_diagnostics: dict[str, object] = {}

    def run(self) -> tuple[ExecutionResult, TaskStreamAccounting, int]:
        """One owner handles both worker descriptors and old checkpoint replay."""
        from recipe.govern.pipeline.distributed_result_runtime import run_distributed_results

        return run_distributed_results(self)


def _terminal_task_identity(item: object) -> str:
    task_id = getattr(item, "task_id", None)
    if not isinstance(task_id, str) or not task_id:
        raise ContractError("terminal result requires a Task identity")
    return task_id


def _validate_result(
    task: EpisodeRefTask,
    result: GovernanceTaskResult | PreparedTaskReplay,
    manifest: DatasetManifest,
) -> None:
    if result.task_id != task.task_id or result.dataset_uri != manifest.dataset_uri:
        raise DataInvariantError("Writer Task or Dataset identity differs from frozen plan")
    if isinstance(result, PreparedTaskReplay) and (
        result.identity.dataset_uri != manifest.dataset_uri
        or bool(result.annotation_results) != bool(result.annotation_rows)
    ):
        raise DataInvariantError("prepared replay Dataset or Annotation coverage differs")
    expected = {ref.episode_uid: ref.source_ref.source_order for ref in task.episode_refs}
    actual = {row.episode_uid: row.source_ref.source_order for row in result.rows}
    if len(actual) != len(result.rows) or actual != expected:
        raise DataInvariantError("Writer result Episode coverage differs from frozen Task")
