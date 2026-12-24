"""Shared test fixtures for Pass 1, Converge, and Governance recovery."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from recipe.common.core import ComponentKind, ComponentRegistry, Episode
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    ConvergeContract,
    ConvergeInputProvider,
    DecisionOutcome,
    DecisionRecord,
    ProviderKind,
    compute_frozen_plan_identity,
)
from recipe.govern.pipeline.multipass.inline_sink import (
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
    INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.operators import Operator, OperatorProperties
from tests.collection_fixtures import load_multipass_fixture

if TYPE_CHECKING:
    from recipe.executor.cluster import ClusterClient
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
from recipe.govern.stages.readers import LeRobotReader

DEFAULT_RECIPE = load_multipass_fixture()
DEFAULT_WORK_DIR = Path(tempfile.gettempdir()) / "roboflywheel-multi-pass-fixture"


class DemoSignatureOperator(Operator):
    """Publish deterministic evidence used by the demo dedup converge step."""

    def __init__(self, *, num_hashes: int) -> None:
        if isinstance(num_hashes, bool) or not isinstance(num_hashes, int) or num_hashes <= 0:
            raise ValueError("num_hashes must be a positive integer")
        super().__init__(
            name="demo_signature",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.num_hashes = num_hashes

    def process_episode(self, episode: Episode) -> None:
        episode.metadata["signature_score"] = 1.0 / (1.0 + episode.source_ref.source_order)


class DemoDedupConverge:
    """Turn inline evidence into deterministic keep/drop decisions."""

    contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name=INLINE_EVIDENCE_PAYLOAD_SCHEMA_NAME,
        payload_schema_version=INLINE_EVIDENCE_PAYLOAD_SCHEMA_VERSION,
        partitioning="provider_shard",
        max_working_set_bytes=1024 * 1024,
    )

    def __init__(self, *, threshold: float) -> None:
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1
        ):
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = float(threshold)

    def converge(self, provider: ConvergeInputProvider) -> Iterable[DecisionRecord]:
        for shard in provider.manifest.shards:
            for record in provider.iter_records(shard):
                evidence = record.get("evidence")
                if not isinstance(evidence, dict):
                    raise ValueError("demo inline evidence must contain an evidence object")
                score = evidence.get("score")
                source_order = record.get("source_order")
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError("demo inline evidence score must be numeric")
                if isinstance(source_order, bool) or not isinstance(source_order, int):
                    raise ValueError("demo inline evidence source_order must be an integer")
                keep = float(score) >= self.threshold
                yield DecisionRecord(
                    dataset_id=str(record["dataset_id"]),
                    source_order=source_order,
                    episode_uid=str(record["episode_uid"]),
                    decision=DecisionOutcome.KEEP if keep else DecisionOutcome.DROP,
                    reason_code=("demo_keep_threshold" if keep else "demo_drop_threshold"),
                )


class DemoPass2AuditOperator(Operator):
    """A real Pass 2 operator whose governance record proves selected execution."""

    def __init__(self, *, label: str) -> None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")
        super().__init__(
            name="demo_pass2_audit",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.label = label

    def process_episode(self, episode: Episode) -> None:
        episode.metadata["pass2_audit_label"] = self.label


def create_executable_multi_pass_registry() -> ComponentRegistry:
    registry = create_builtin_registry()
    registry.register(
        name="demo_signature",
        kind=ComponentKind.OPERATOR,
        factory=DemoSignatureOperator,
    )
    registry.register(
        name="demo_dedup",
        kind=ComponentKind.CONVERGE_OP,
        factory=DemoDedupConverge,
    )
    registry.register(
        name="demo_pass2_audit",
        kind=ComponentKind.OPERATOR,
        factory=DemoPass2AuditOperator,
    )
    return registry


def load_runtime_recipe(recipe_path: Path, output_path: Path) -> GovernSpec:
    """Create a run-local source copy because Governance is source-colocated."""

    work_dir = output_path.expanduser().resolve().parent
    document = GovernSpec.from_yaml(recipe_path).to_dict()
    staged_paths = []
    for index, source_path in enumerate(document["reader"]["paths"]):
        source = Path(source_path).resolve()
        staged_source = work_dir / "input" / f"{index:04d}-{source.name}"
        if not staged_source.exists():
            staged_source.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, staged_source)
        staged_paths.append(str(staged_source))
    document["reader"]["paths"] = staged_paths
    return GovernSpec.from_dict(document)


def commit_demo_decisions(
    recipe: GovernSpec,
    *,
    registry: ComponentRegistry,
    decisions_path: Path,
    run_id: str,
) -> tuple[int, int]:
    """Keep the first Episode and drop the rest, emulating committed Converge output."""

    components = recipe.bind(registry)
    if not isinstance(components.reader, LeRobotReader):
        raise TypeError("the executable example requires LeRobotReader")
    plans = components.reader.build_task_plans()
    identity = compute_frozen_plan_identity(plans)
    decisions: list[DecisionRecord] = []
    keep_count = 0
    drop_count = 0
    for plan in plans:
        for ref in plan.episode_refs:
            keep = ref.source_ref.source_order == 0
            outcome = DecisionOutcome.KEEP if keep else DecisionOutcome.DROP
            keep_count += int(keep)
            drop_count += int(not keep)
            decisions.append(
                DecisionRecord(
                    dataset_id=plan.manifest.dataset_id,
                    source_order=ref.source_ref.source_order,
                    episode_uid=ref.episode_uid,
                    decision=outcome,
                    reason_code="demo_keep_first" if keep else "demo_drop_non_first",
                )
            )
    decisions.sort(key=lambda record: record.key)
    CommittedControlStore(decisions_path).commit_decisions(
        run_id=run_id,
        segment="cv1",
        dataset_catalog_digest=identity.dataset_catalog_digest,
        episode_index_manifest_digest=identity.episode_index_manifest_digest,
        records=decisions,
        shard_size=1,
    )
    return keep_count, drop_count


def run_multi_pass_pipeline(
    recipe_path: Path,
    work_dir: Path,
    *,
    run_id: str,
    num_cpus: int,
    nas_root: Path | None = None,
    state_local_max_bytes: int | None = None,
) -> tuple[MultiPassRuntimeResult, int, int, ClusterClient]:
    """Execute the compiled segment loop through the public Runtime."""

    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.executor.cluster import ClusterClient
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
    from recipe.govern.pipeline.runtime import Runtime

    work_dir = work_dir.expanduser().resolve()
    recipe = load_runtime_recipe(recipe_path, work_dir / "output")
    registry = create_executable_multi_pass_registry()
    cluster = ClusterClient(num_cpus=num_cpus)
    environment = {
        "EC_RUN_DIR": str(work_dir),
        "EC_CHECKPOINT_DIR": str(work_dir / "checkpoints"),
    }
    if nas_root is not None:
        environment["EC_MULTIPASS_NAS_ROOT"] = str(nas_root.expanduser().resolve())
    if state_local_max_bytes is not None:
        environment["EC_MULTIPASS_LOCAL_MAX_BYTES"] = str(state_local_max_bytes)
    result = Runtime(
        registry=registry,
        cluster_client=cluster,
        environment=environment,
        stores=StoreSet(
            {
                "workspace": PosixArtifactStore(
                    work_dir,
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        governance_scratch_root=work_dir / "governance-scratch",
    ).run(recipe, run_id=run_id)
    if not isinstance(result, MultiPassRuntimeResult):
        raise TypeError("the executable example requires a multi-pass Runtime result")
    return (
        result,
        sum(item.converge.decisions_manifest.keep_count for item in result.dataset_results)
        if result.dataset_results
        else result.converge.decisions_manifest.keep_count,
        sum(item.converge.decisions_manifest.drop_count for item in result.dataset_results)
        if result.dataset_results
        else result.converge.decisions_manifest.drop_count,
        cluster,
    )


def _multi_pass_fixture_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute Pass 1 -> Converge -> Pass 2 -> Writer on Ray"
    )
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--run-id", default="multi-pass-example")
    parser.add_argument("--num-cpus", type=int, default=2)
    parser.add_argument("--nas-root", type=Path)
    parser.add_argument("--state-local-max-bytes", type=int)
    return parser


def run_multi_pass_fixture(argv: Sequence[str] | None = None) -> int:
    args = _multi_pass_fixture_parser().parse_args(argv)
    result, keep_count, drop_count, cluster = run_multi_pass_pipeline(
        args.recipe,
        args.work_dir,
        run_id=args.run_id,
        num_cpus=args.num_cpus,
        nas_root=args.nas_root,
        state_local_max_bytes=args.state_local_max_bytes,
    )
    print("multi_pass_pipeline=completed")
    print(f"run_id={result.run_id}")
    print(f"decision_keep={keep_count}")
    print(f"decision_drop={drop_count}")
    plan_shards = (
        sum(len(item.pass2.plan.shards) for item in result.dataset_results)
        if result.dataset_results
        else len(result.pass2.plan.shards)
    )
    print(f"pass2_plan_shards={plan_shards}")
    print(f"restored_episodes={result.restored_episodes}")
    print(f"processed_episodes={result.processed_episodes}")
    print(f"output_episodes={result.output.total_episodes}")
    print(f"output_datasets={len(result.output.datasets)}")
    for dataset in result.output.datasets:
        print(f"governance_uri={dataset.artifact_ref.location.uri}")
    print(f"cluster_state={cluster.state.value}")
    return 0
