"""Exact bottom-k position selection before media work; bounded recoverable reduction tree.

Only auxiliary metadata is partitioned. Encoding, moments and retry remain Episode scoped.
Intermediate receipts bind deterministic inputs, so no second Episode ledger is needed.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import tempfile
from bisect import bisect_right
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.core.pipeline import Pipeline
from recipe.common.core.stage import Stage, StageRole
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.deployment.worker import WorkerOperatorResources
from recipe.training import sample_statistics as stats
from recipe.training.sample_runtime import execute_sample_pipeline

if TYPE_CHECKING:
    from recipe.executor.cluster.client import ClusterContext

PARTITION_EPISODES = 128
REDUCTION_FAN_IN = 16
SELECTION_SCHEMA = 1
Key = tuple[str, str, str, int, int]


@dataclass(slots=True)
class _Largest:
    key: Key

    def __lt__(self, other: _Largest) -> bool:
        return self.key > other.key


class PositionHeap:
    def __init__(self) -> None:
        self.heap: list[_Largest] = []

    def offer(self, key: Key) -> None:
        if len(self.heap) < stats.QUANTILE_CAPACITY:
            heapq.heappush(self.heap, _Largest(key))
        elif key < self.heap[0].key:
            heapq.heapreplace(self.heap, _Largest(key))

    def keys(self) -> list[Key]:
        return sorted(item.key for item in self.heap)


class PositionRanks:
    """Reuse the exact canonical JSON prefix; integer suffixes preserve the SHA256 input."""

    def __init__(self, dataset: str, episode: str) -> None:
        self.prefix = hashlib.sha256(
            canonical_bytes([stats.QUANTILE_SEED, dataset, episode])[:-1] + b","
        )

    def frame(self, anchor: int) -> str:
        value = self.prefix.copy()
        value.update(f"{anchor}]".encode("ascii"))
        return value.hexdigest()

    def window(self, anchor: int, offset: int) -> str:
        value = self.prefix.copy()
        value.update(f"{anchor},{offset}]".encode("ascii"))
        return value.hexdigest()


def select_positions(
    rows: Iterable[Mapping[str, Any]],
    horizon: int,
    delta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    heaps = {role: PositionHeap() for role in stats.ROLES}
    counts = dict.fromkeys(stats.ROLES, 0)
    for row in rows:
        dataset, episode, frames = row["dataset_id"], row["episode_uid"], row["frame_count"]
        if type(frames) is not int or frames <= 0 or type(horizon) is not int or horizon <= 0:
            raise ValueError("selection requires positive frame count and horizon")
        ranks = PositionRanks(dataset, episode)
        for anchor in range(frames):
            key = (ranks.frame(anchor), dataset, episode, anchor, 0)
            heaps["state"].offer(key)
            if not stats.window_delta(delta):
                heaps["action"].offer(key)
            else:
                for offset in range(min(horizon, frames - anchor)):
                    heaps["action"].offer(
                        (
                            ranks.window(anchor, offset),
                            dataset,
                            episode,
                            anchor,
                            offset,
                        )
                    )
        counts["state"] += frames
        counts["action"] += stats.action_population_count(frames, horizon, delta)
    return {"counts": counts, "keys": {role: h.keys() for role, h in heaps.items()}}


def validate_positions(
    value: Mapping[str, Any], horizon: int, delta: Mapping[str, Any] | None
) -> None:
    if (
        set(value) != {"counts", "keys"}
        or set(value["counts"]) != set(stats.ROLES)
        or set(value["keys"]) != set(stats.ROLES)
    ):
        raise ValueError("invalid selection roles")
    ranks: dict[tuple[str, str], PositionRanks] = {}
    for role in stats.ROLES:
        windows = role == "action" and stats.window_delta(delta)
        count, keys = value["counts"][role], value["keys"][role]
        if type(count) is not int or count <= 0 or len(keys) != min(count, stats.QUANTILE_CAPACITY):
            raise ValueError("selection count/coverage differs")
        previous = None
        for raw in keys:
            if len(raw) != 5:
                raise ValueError("invalid selection key")
            rank, dataset, episode, anchor, offset = raw
            if any(not isinstance(s, str) or not s for s in (rank, dataset, episode)) or any(
                type(i) is not int or i < 0 for i in (anchor, offset)
            ):
                raise ValueError("invalid selection position")
            if offset >= (horizon if windows else 1):
                raise ValueError("invalid selection offset")
            identity = (dataset, episode)
            prefix = ranks.get(identity)
            if prefix is None:
                prefix = ranks[identity] = PositionRanks(dataset, episode)
            expected = prefix.window(anchor, offset) if windows else prefix.frame(anchor)
            key = tuple(raw)
            if rank != expected or (previous is not None and previous >= key):
                raise ValueError("selection rank/order differs")
            previous = key


def merge_positions(
    values: Iterable[Mapping[str, Any]],
    horizon: int,
    delta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    keys: dict[str, list[Key]] = {role: [] for role in stats.ROLES}
    counts = dict.fromkeys(stats.ROLES, 0)
    for value in values:
        # Validate the entire child, including candidates outside the final bottom-K.
        validate_positions(value, horizon, delta)
        for role in stats.ROLES:
            counts[role] += value["counts"][role]
            retained = keys[role]
            child = value["keys"][role]
            # After full child validation, ranks above the retained Kth cannot win.
            # Keep ties so duplicate detection remains with final validation.
            stop = (
                bisect_right(child, retained[-1], key=tuple)
                if len(retained) == stats.QUANTILE_CAPACITY
                else len(child)
            )
            retained.extend(
                (rank, dataset, episode, anchor, offset)
                for rank, dataset, episode, anchor, offset in itertools.islice(child, stop)
            )
            retained.sort()
            del retained[stats.QUANTILE_CAPACITY :]
    result = {"counts": counts, "keys": keys}
    validate_positions(result, horizon, delta)
    return result


class SelectionPlan:
    def __init__(
        self, value: Mapping[str, Any], horizon: int, delta: Mapping[str, Any] | None
    ) -> None:
        validate_positions(value, horizon, delta)
        self.value, self.horizon, self.delta = value, horizon, delta
        self.digest = digest(
            {
                "schema": SELECTION_SCHEMA,
                "value": value,
                "horizon": horizon,
                "delta": delta,
            }
        )
        self.positions: dict[tuple[str, str], dict[str, list[list[int]]]] = {}
        for role in stats.ROLES:
            for _, dataset, episode, anchor, offset in value["keys"][role]:
                positions = self.positions.setdefault(
                    (dataset, episode), {r: [] for r in stats.ROLES}
                )
                positions[role].append([anchor, offset])

    def for_episode(self, row: Mapping[str, Any]) -> dict[str, Any]:
        selection = {
            "schema_version": SELECTION_SCHEMA,
            "plan_digest": self.digest,
            **{k: row[k] for k in ("dataset_id", "episode_uid", "frame_count")},
            "action_horizon": self.horizon,
            "action_delta": self.delta,
            "positions": self.positions.get(
                (row["dataset_id"], row["episode_uid"]), {r: [] for r in stats.ROLES}
            ),
        }
        stats.validate_episode_selection(selection, row, self.horizon, self.delta)
        return selection


@dataclass(frozen=True)
class SelectionTask:
    key: str
    input: dict[str, Any]

    @property
    def task_id(self) -> str:
        return self.key

    @property
    def episode_uids(self) -> tuple[str, ...]:
        return (self.key,)


def load_selection_result(
    task: SelectionTask, artifacts: TrainingArtifacts
) -> dict[str, Any] | None:
    receipt = artifacts.load_key(task.key + "/receipt.json")
    if receipt is None:
        return None
    if receipt.get("schema") != SELECTION_SCHEMA or receipt.get("input_digest") != digest(
        task.input
    ):
        raise ValueError("selection receipt input/schema differs")
    artifacts.verify(receipt["positions"])
    return receipt["positions"]  # type: ignore[no-any-return]


def load_selection_results(
    tasks: Iterable[SelectionTask], artifacts: TrainingArtifacts
) -> Generator[tuple[SelectionTask, dict[str, Any] | None], None, None]:
    """Read complete receipts/content within the shared transfer budget, in input order."""
    budget = artifacts.stores.transfer_budget
    if budget is None:
        source = iter(tasks)
        try:
            for task in source:
                yield task, load_selection_result(task, artifacts)
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()
        return

    def load(task: SelectionTask) -> dict[str, Any] | None:
        return load_selection_result(task, artifacts)

    yield from budget.map_ordered(load, tasks, max_pending=16)


@dataclass(frozen=True)
class SelectionCompletion:
    key: str

    @property
    def episode_uids(self) -> tuple[str, ...]:
        return (self.key,)


class SelectionStage(Stage[SelectionTask, SelectionCompletion]):
    def __init__(self, resources: WorkerOperatorResources, store_name: str) -> None:
        super().__init__(name="training_samples.select", role=StageRole.SOURCE)
        self.worker_resources, self.store_name = resources, store_name

    def process(self, task: SelectionTask) -> SelectionCompletion:
        from recipe.training.sample_library import implementation_identity

        if task.input.get("implementation_digest") != digest(implementation_identity()):
            raise ValueError("selection Worker implementation differs from Driver")
        with tempfile.TemporaryDirectory(prefix="sample-selection-") as directory:
            artifacts = TrainingArtifacts(
                self.worker_resources.source_stores(), self.store_name, Path(directory)
            )
            if load_selection_result(task, artifacts) is None:
                data = task.input
                value = (
                    select_positions(data["rows"], data["horizon"], data["delta"])
                    if "rows" in data
                    else merge_positions(
                        (artifacts.read_json(ref) for ref in data["children"]),
                        data["horizon"],
                        data["delta"],
                    )
                )
                ref = artifacts.commit_json(task.key + "/positions.json", value)
                artifacts.verify(ref)
                artifacts.commit_receipt(
                    task.key + "/receipt.json",
                    {
                        "schema": SELECTION_SCHEMA,
                        "input_digest": digest(data),
                        "positions": ref,
                    },
                )
        return SelectionCompletion(task.key)


class SelectionTerminal(Stage[SelectionCompletion, SelectionCompletion]):
    def __init__(self) -> None:
        super().__init__(name="training_samples.selection_terminal", role=StageRole.SINK)

    def process(self, task: SelectionCompletion) -> SelectionCompletion:
        return task


def freeze_selection(
    jobs: Path,
    *,
    horizon: int,
    delta: Mapping[str, Any] | None,
    prefix: str,
    artifacts: TrainingArtifacts,
    resources: WorkerOperatorResources,
    store_name: str,
    environment: Mapping[str, str],
    assert_owned: Callable[[], None],
    execution_context: ClusterContext | None = None,
) -> SelectionPlan:
    from recipe.training.sample_library import implementation_identity, read_jobs

    implementation_digest = digest(implementation_identity())

    rows = (
        {k: job["row"][k] for k in ("dataset_id", "episode_uid", "frame_count")}
        for job in read_jobs(jobs)
    )
    plan_path = artifacts.scratch / "selection-tasks-0.jsonl"
    expected_counts = dict.fromkeys(stats.ROLES, 0)
    with plan_path.open("wb") as stream:
        ordinal = 0
        while batch := list(itertools.islice(rows, PARTITION_EPISODES)):
            for row in batch:
                expected_counts["state"] += row["frame_count"]
                expected_counts["action"] += stats.action_population_count(
                    row["frame_count"], horizon, delta
                )
            stream.write(
                canonical_bytes(
                    {
                        "rows": batch,
                        "horizon": horizon,
                        "delta": delta,
                        "implementation_digest": implementation_digest,
                    }
                )
                + b"\n"
            )
            ordinal += 1
    # When every value is selected, hashing is bounded by 2K and no distributed reduction is needed.
    if ordinal and max(expected_counts.values()) <= stats.QUANTILE_CAPACITY:
        assert_owned()
        return SelectionPlan(
            select_positions((job["row"] for job in read_jobs(jobs)), horizon, delta),
            horizon,
            delta,
        )
    count, level = ordinal, 0
    if not count:
        raise ValueError("cannot select an empty source")
    while True:

        def tasks(path: Path = plan_path, tree_level: int = level) -> Iterator[SelectionTask]:
            for i, data in enumerate(read_jobs(path)):
                yield SelectionTask(f"{prefix}/selection/v1/{tree_level}/{i:08d}", data)

        with closing(load_selection_results(tasks(), artifacts)) as checked:
            pending = (task for task, ref in checked if ref is None)
            first = next(pending, None)
            if first is not None:

                def commit(item: object) -> None:
                    if not isinstance(item, SelectionCompletion):
                        raise ValueError(f"sample selection failed: {item}")
                    assert_owned()

                execute_sample_pipeline(
                    Pipeline.from_stages(
                        (SelectionStage(resources, store_name), SelectionTerminal()),
                        name="sample-selection",
                    ),
                    itertools.chain((first,), pending),
                    resources=resources,
                    environment=environment,
                    commit=commit,
                    execution_context=execution_context,
                    run_id=prefix.rsplit("/", 1)[-1] + f"-select-{level}",
                )

        def results() -> Generator[dict[str, Any], None, None]:
            with closing(load_selection_results(tasks(), artifacts)) as checked:
                for _, ref in checked:
                    if ref is None:
                        raise ValueError("selection partition completion missing")
                    yield ref

        if count == 1:
            assert_owned()
            with closing(results()) as refs:
                value = artifacts.read_json(next(refs))
            if value["counts"] != expected_counts:
                raise ValueError("selection total coverage differs from frozen jobs")
            return SelectionPlan(value, horizon, delta)
        next_path = artifacts.scratch / f"selection-tasks-{level + 1}.jsonl"
        count = 0
        with closing(results()) as refs, next_path.open("wb") as stream:
            while children := list(itertools.islice(refs, REDUCTION_FAN_IN)):
                stream.write(
                    canonical_bytes(
                        {
                            "children": children,
                            "horizon": horizon,
                            "delta": delta,
                            "implementation_digest": implementation_digest,
                        }
                    )
                    + b"\n"
                )
                count += 1
        plan_path, level = next_path, level + 1
