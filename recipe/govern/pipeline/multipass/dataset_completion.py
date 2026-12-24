"""Final Dataset facts authorize payload reclamation and completion-first recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast
from urllib.parse import unquote, urlsplit

from recipe.common.checkpoint._paths import checkpoint_run_directory
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import ArtifactRef, StorageError, VerificationLevel
from recipe.common.utils.filesystem import fsync_directory
from recipe.executor.ray_data import ExecutionResult
from recipe.govern.checkpoint import load_run_checkpoint
from recipe.govern.checkpoint.dataset_bindings import DatasetCheckpointBinding
from recipe.govern.pipeline.multipass.converge import (
    ConvergeOperationIdentity,
    ConvergeRunResult,
    ConvergeSegmentCompletion,
)
from recipe.govern.pipeline.multipass.inline_provider import (
    InlineEvidenceAttempt,
    InlineEvidenceStore,
)
from recipe.govern.pipeline.multipass.models import digest_json
from recipe.govern.pipeline.multipass.pass1 import (
    Pass1RunResult,
    Pass1SegmentCompletion,
    _write_json_atomically,
    compute_frozen_source_identity,
)
from recipe.govern.pipeline.multipass.pass2 import Pass2RunResult
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.multipass.task_state import TaskStateStore
from recipe.govern.stages.writers import GovernanceCollectionWriteResult

if TYPE_CHECKING:
    from recipe.common.storage import ResolvedOutputPlan, StoreSet
    from recipe.govern.pipeline.multipass.converge import ConvergeContract
    from recipe.govern.pipeline.multipass.models import DecisionsManifest, Pass2PlanManifest
    from recipe.govern.pipeline.multipass.provider import ProviderManifest
    from recipe.govern.pipeline.multipass.runtime import DatasetMultiPassResult
    from recipe.govern.pipeline.multipass.state_storage import TaskStateStorage
    from recipe.govern.pipeline.planning import ExecutionPlan
    from recipe.govern.pipeline.task_plan_store import TaskPlanSource
    from recipe.govern.stages.writers import GovernanceSidecarWriter

_FINAL_FILE = "dataset-completion.json"


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except (OSError, ValueError) as error:
        raise DataInvariantError(
            f"cannot read Dataset completion control {path}: {error}"
        ) from error


def commit_dataset_result(
    root: Path,
    result: DatasetMultiPassResult,
    *,
    source: TaskPlanSource,
    plan: ExecutionPlan,
    checkpoint_root: Path,
    stores: StoreSet,
) -> str:
    checkpoint_binding = getattr(result.pass2, "checkpoint_binding", None)
    checkpoint = load_run_checkpoint(checkpoint_root, run_id=result.pass2.run_id)
    if checkpoint_binding is None:
        if checkpoint is None or checkpoint.status != "finalized":
            raise DataInvariantError("Dataset cleanup requires a finalized Pass 2 checkpoint")
        if checkpoint.output_summary != result.pass2.output.to_checkpoint_dict():
            raise DataInvariantError("Dataset final output differs from its checkpoint")
    else:
        _validate_checkpoint_binding(checkpoint_binding, source=source)
    _validate_output_coverage(
        result.pass2.output,
        dataset_id=result.manifest.dataset_id,
        dataset_uri=result.manifest.dataset_uri,
        episode_count=source.collection.episode_count,
        run_id=result.pass2.run_id,
    )
    verify_completed_output(stores, result.pass2.output)
    content = {
        "schema_version": (
            "dataset-completion/v1" if checkpoint_binding is None else "dataset-completion/v2"
        ),
        "run_id": result.pass2.run_id,
        "dataset_id": result.manifest.dataset_id,
        "dataset_plan_fingerprint": source.collection.plan_fingerprint,
        "execution_plan_fingerprint": plan.fingerprint,
        "pass1_completion_digest": result.pass1.completion.completion_digest,
        "provider_manifest_digest": result.pass1.provider_manifest.manifest_digest,
        "state_manifest_digest": result.pass1.state_manifest_digest,
        "decisions_manifest_digest": result.converge.decisions_manifest.manifest_digest,
        "converge_completion_digest": result.converge.completion.completion_digest,
        "pass2_plan_manifest_digest": result.pass2.plan.manifest_digest,
        "operation_identity": result.converge.operation_identity.to_dict(),
        "cleanup_eligible": True,
    }
    if checkpoint_binding is None:
        assert checkpoint is not None
        content["checkpoint_digest"] = digest_json(checkpoint.to_dict())
    else:
        content["checkpoint_binding"] = checkpoint_binding
        content["output_summary"] = result.pass2.output.to_checkpoint_dict()
    record = {**content, "record_digest": digest_json(content)}
    path = root / _FINAL_FILE
    if path.exists() and _read(path) != record:
        raise DataInvariantError("Dataset already has a different final completion")
    _write_json_atomically(path, record)
    fsync_directory(path.parent)
    return str(record["record_digest"])


def _validate_checkpoint_binding(
    raw: dict[str, object], *, source: TaskPlanSource
) -> DatasetCheckpointBinding:
    binding = DatasetCheckpointBinding.from_dict(raw)
    if (
        len(source.manifests) != 1
        or binding.dataset_id != source.manifests[0].dataset_id
        or binding.task_count != source.collection.task_count
        or binding.episode_count != source.collection.episode_count
    ):
        raise DataInvariantError("Dataset completion binding differs from frozen coverage")
    if (
        source.persisted_root != Path(binding.frozen_plan_root).expanduser().resolve()
        or source.full_plan_fingerprint != binding.frozen_plan_fingerprint
    ):
        raise DataInvariantError("Dataset completion binding differs from frozen plan")
    return binding


def load_dataset_completion(root: Path) -> dict[str, Any]:
    raw = _read(root / _FINAL_FILE)
    content = {key: value for key, value in raw.items() if key != "record_digest"}
    if digest_json(content) != raw.get("record_digest"):
        raise DataInvariantError("Dataset final completion digest differs")
    return raw


def _verify_ref(stores: StoreSet, ref: ArtifactRef, *, store_name: str | None = None) -> None:
    if store_name is None:
        matches = []
        for name, store in stores.items():
            try:
                store.parse_location(ref.location.uri, role=ref.location.role)
            except StorageError:
                continue
            matches.append((len(store.root_uri), name))
        if not matches:
            raise DataInvariantError(f"no Store can verify completed artifact {ref.location.uri}")
        longest = max(length for length, _ in matches)
        names = [name for length, name in matches if length == longest]
        if len(names) != 1:
            raise DataInvariantError("completed artifact has ambiguous Store ownership")
        store_name = names[0]
    verdict = stores.require(store_name).verify(ref, level=VerificationLevel.CONTENT)
    if not verdict.valid:
        raise DataInvariantError(
            f"completed Dataset artifact failed validation uri={ref.location.uri}: "
            f"{verdict.message}"
        )


def verify_completed_output(stores: StoreSet, output: GovernanceCollectionWriteResult) -> None:
    for dataset in output.datasets:
        refs = (dataset.artifact_ref, *dataset.part_artifact_refs)
        if dataset.frame_detection_index_ref is not None:
            refs = (*refs, dataset.frame_detection_index_ref)
        for ref in refs:
            _verify_ref(stores, ref, store_name=dataset.store_name)
    for publication in output.dataset_publications:
        for ref in publication.artifact_refs:
            _verify_ref(stores, ref)


def _validate_output_coverage(
    output: GovernanceCollectionWriteResult,
    *,
    dataset_id: str,
    dataset_uri: str,
    episode_count: int,
    run_id: str,
) -> None:
    if (
        len(output.datasets) != 1
        or output.datasets[0].dataset_id != dataset_id
        or output.datasets[0].run_id != run_id
        or output.datasets[0].source_dataset_uri != dataset_uri
        or output.total_episodes != episode_count
    ):
        raise DataInvariantError("completed Dataset output differs from its frozen coverage")


class CompletedDatasetControls(NamedTuple):
    provider: ProviderManifest
    pass1: Pass1SegmentCompletion
    state: TaskStateStore
    decisions: DecisionsManifest
    converge: ConvergeSegmentCompletion
    pass2: Pass2PlanManifest


def load_completed_dataset_controls(
    root: Path,
    record: dict[str, Any],
    *,
    provider_root: Path,
    checkpoint_root: Path,
    validate_shards: bool = False,
) -> CompletedDatasetControls:
    """Read the durable controls that remain required after Dataset payload cleanup."""
    run_id = record["run_id"]
    provider = InlineEvidenceStore(provider_root).load_manifest(validate_shards=False)
    pass1 = Pass1SegmentCompletion.from_dict(_read(provider_root / "pass1-segment-completion.json"))
    state = TaskStateStore(
        provider_root / "task-state",
        run_id=run_id,
        segment=pass1.segment,
        plan_digest=digest_json(
            {"source": pass1.source_fingerprint, "plan": record["execution_plan_fingerprint"]}
        ),
    )
    decisions = CommittedControlStore(root / "decisions").load_decisions_manifest(
        validate_shards=validate_shards
    )
    converge = ConvergeSegmentCompletion.from_dict(
        _read(root / "decisions/segment-completion.json")
    )
    pass2 = CommittedControlStore(
        checkpoint_run_directory(checkpoint_root, run_id=run_id) / "multipass/pass2_plan"
    ).load_pass2_plan_manifest(validate_shards=validate_shards)
    for key, value in {
        "run_id": provider.run_id,
        "provider_manifest_digest": provider.manifest_digest,
        "pass1_completion_digest": pass1.completion_digest,
        "state_manifest_digest": state.manifest_digest(),
        "decisions_manifest_digest": decisions.manifest_digest,
        "converge_completion_digest": converge.completion_digest,
        "pass2_plan_manifest_digest": pass2.manifest_digest,
    }.items():
        if record.get(key) != value:
            raise DataInvariantError(f"completed Dataset control identity differs field={key}")
    return CompletedDatasetControls(provider, pass1, state, decisions, converge, pass2)


def recover_dataset_result(
    root: Path,
    *,
    source: TaskPlanSource,
    plan: ExecutionPlan,
    run_id: str,
    provider_root: Path,
    checkpoint_root: Path,
    stores: StoreSet,
    writer: GovernanceSidecarWriter,
    output_plan: ResolvedOutputPlan,
    contract: ConvergeContract,
) -> DatasetMultiPassResult | None:
    from recipe.govern.pipeline.multipass.runtime import DatasetMultiPassResult

    path = root / _FINAL_FILE
    if not path.exists():
        return None
    raw = load_dataset_completion(root)
    shared = raw.get("schema_version") == "dataset-completion/v2"
    manifest = source.manifests[0]
    for key, value in {
        "schema_version": "dataset-completion/v2" if shared else "dataset-completion/v1",
        "run_id": run_id,
        "dataset_id": manifest.dataset_id,
        "execution_plan_fingerprint": plan.fingerprint,
        "dataset_plan_fingerprint": source.collection.plan_fingerprint,
        "cleanup_eligible": True,
    }.items():
        if raw.get(key) != value:
            raise DataInvariantError(f"Dataset final completion identity differs field={key}")
    checkpoint_binding = raw.get("checkpoint_binding") if shared else None
    if shared:
        if not isinstance(checkpoint_binding, dict):
            raise DataInvariantError("Dataset completion lacks its checkpoint binding")
        _validate_checkpoint_binding(checkpoint_binding, source=source)
        output = GovernanceCollectionWriteResult.from_checkpoint_dict(raw["output_summary"])
    else:
        checkpoint = load_run_checkpoint(checkpoint_root, run_id=run_id)
        if (
            checkpoint is None
            or checkpoint.status != "finalized"
            or checkpoint.output_summary is None
        ):
            raise DataInvariantError("Dataset final completion lacks its finalized checkpoint")
        if digest_json(checkpoint.to_dict()) != raw["checkpoint_digest"]:
            raise DataInvariantError("Dataset checkpoint differs from its final completion")
        output = GovernanceCollectionWriteResult.from_checkpoint_dict(checkpoint.output_summary)
    if writer.frame_detections_enabled:
        try:
            output = writer.restore_published_artifact_refs(output, output_plan)
        except (ValueError, StorageError) as error:
            raise DataInvariantError(
                f"completed Dataset auxiliary artifacts failed validation "
                f"dataset_id={manifest.dataset_id} run_id={run_id}: {error}"
            ) from error
    _validate_output_coverage(
        output,
        dataset_id=manifest.dataset_id,
        dataset_uri=manifest.dataset_uri,
        episode_count=source.collection.episode_count,
        run_id=run_id,
    )
    verify_completed_output(stores, output)
    controls = load_completed_dataset_controls(
        root, raw, provider_root=provider_root, checkpoint_root=checkpoint_root
    )
    source_fingerprint, identity = compute_frozen_source_identity(source)
    if source_fingerprint != controls.pass1.source_fingerprint:
        raise DataInvariantError("completed Dataset Pass 1 source differs from the frozen plan")
    pass1 = Pass1RunResult(
        run_id=run_id,
        segment=controls.pass1.segment,
        plan=plan,
        source_fingerprint=source_fingerprint,
        frozen_plan_identity=identity,
        provider_manifest=controls.provider,
        completion=controls.pass1,
        execution=ExecutionResult((), (), ()),
        resumed=True,
        state_root=str(controls.state.root),
        state_plan_digest=controls.state.plan_digest,
        state_manifest_digest=raw["state_manifest_digest"],
    )
    operation_identity = ConvergeOperationIdentity(**raw["operation_identity"])
    converge = ConvergeRunResult(
        controls.provider, controls.decisions, contract, operation_identity, controls.converge, True
    )
    if controls.converge.contract_fingerprint != contract.fingerprint:
        raise DataInvariantError("completed Dataset Converge contract changed")
    pass2 = Pass2RunResult(
        run_id,
        controls.pass2,
        ExecutionResult((), (), ()),
        output,
        output.total_episodes,
        0,
        checkpoint_binding=checkpoint_binding,
    )
    return DatasetMultiPassResult(manifest, pass1, converge, pass2)


def cleanup_dataset_payloads(
    root: Path,
    result: DatasetMultiPassResult,
    *,
    provider_root: Path,
    storage: TaskStateStorage,
) -> None:
    if not (root / _FINAL_FILE).is_file():
        raise DataInvariantError("Dataset payload cleanup lacks durable final authorization")
    authorization = _read(root / _FINAL_FILE)
    content = {key: value for key, value in authorization.items() if key != "record_digest"}
    if digest_json(content) != authorization.get("record_digest") or any(
        authorization.get(key) != value
        for key, value in {
            "run_id": result.pass1.run_id,
            "dataset_id": result.manifest.dataset_id,
            "execution_plan_fingerprint": result.pass1.plan.fingerprint,
            "pass1_completion_digest": result.pass1.completion.completion_digest,
            "provider_manifest_digest": result.pass1.provider_manifest.manifest_digest,
            "state_manifest_digest": result.pass1.state_manifest_digest,
            "cleanup_eligible": True,
        }.items()
    ):
        raise DataInvariantError("Dataset payload cleanup authorization differs from its result")
    state = TaskStateStore(
        cast(str, result.pass1.state_root),
        run_id=result.pass1.run_id,
        segment=result.pass1.segment,
        plan_digest=cast(str, result.pass1.state_plan_digest),
        storage=storage,
    )
    storage.cleanup_store(state)
    for attempt_path in (provider_root / "attempts").glob("*/*/attempt.json"):
        logical_id, attempt_id = attempt_path.parent.parent.name, attempt_path.parent.name
        attempt = InlineEvidenceAttempt.from_dict(_read(attempt_path))
        if (attempt.run_id, attempt.segment) != (result.pass1.run_id, result.pass1.segment):
            raise DataInvariantError("refusing to clean another Run's evidence")
        if (attempt.logical_shard_id, attempt.attempt_id) != (logical_id, attempt_id):
            raise DataInvariantError("refusing to clean mismatched evidence control")
        producer = attempt.shard.artifact.producer
        if producer is None or (
            producer.run_id,
            producer.stage_name,
            producer.task_id,
            producer.attempt_id,
        ) != (attempt.run_id, attempt.segment, logical_id, attempt_id):
            raise DataInvariantError("refusing to clean evidence with a different producer")
        parts = logical_id.split("-", 3)
        if len(parts) != 4:
            raise DataInvariantError("refusing to clean evidence without a Task owner")
        state.descriptor(parts[3])
        parsed = urlsplit(attempt.shard.artifact.location.uri)
        path = Path(unquote(parsed.path))
        if (
            parsed.scheme != "file"
            or parsed.netloc not in {"", "localhost"}
            or path.resolve() != attempt_path.with_name("records.jsonl").resolve()
            or not path.resolve().is_relative_to(provider_root.resolve())
        ):
            raise DataInvariantError("refusing to clean evidence outside its Dataset root")
        path.unlink(missing_ok=True)
    _write_json_atomically(root / "cleanup.json", {"schema_version": "1", "status": "complete"})
