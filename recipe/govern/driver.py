"""Run one full Recipe Govern leaf and commit its final Receipt."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from recipe.common.core.errors import ConfigurationError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.run_layout import RunLayout
from recipe.common.observability.common.storage import load_status_snapshot
from recipe.common.observability.status.input_data import load_input_data_summary
from recipe.common.observability.status.models import RunOutcome, RunTimingSnapshot
from recipe.common.storage import ArtifactRef, StoreSet
from recipe.execution_identity import private_run_id
from recipe.execution_result import ModuleExecutionResult
from recipe.govern.execution import PreparedGovern, RunRequest, execute_govern, prepare_govern
from recipe.govern.governance import (
    AnnotationDatasetVerifier,
    AnnotationPublisher,
    AnnotationPublishResult,
)
from recipe.govern.governance.annotation.publication import DEFAULT_ANNOTATION_JSONL_ROW_LIMIT
from recipe.govern.governance.receipt_store import GovernReceiptStore
from recipe.govern.governance.schema import GovernanceCounts
from recipe.govern.runtime.driver_paths import ensure_local_directory
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.lerobot_format import LeRobotV21Format
from recipe.govern.stages.writers import GovernanceCollectionWriteResult

if TYPE_CHECKING:
    from recipe.execution_bootstrap import ExecutionBootstrap
    from recipe.govern.pipeline.multipass.runtime import MultiPassRuntimeResult
    from recipe.govern.pipeline.runtime import RuntimeResult
    from recipe.schema import Recipe


@dataclass(frozen=True, slots=True)
class GovernRuntimeAdapter:
    recipe: Recipe
    bootstrap: ExecutionBootstrap
    environment: Mapping[str, str]
    execution_id: str | None = None
    result_consumer: str | None = None
    exclusive_gpu: bool = False
    gpu_device_memory_gb: float | None = None

    def prepare(self, module_address: str, leaf: GovernSpec, run_id: str) -> PreparedGovern:
        if not module_address.startswith("govern."):
            raise ConfigurationError(f"unsupported Govern module address: {module_address}")
        name = module_address.removeprefix("govern.")
        if dict(self.recipe.govern).get(name) is not leaf:
            raise ConfigurationError(f"Govern leaf does not match {module_address}")
        return prepare_govern(
            RunRequest(
                recipe=leaf,
                deployment=self.bootstrap.deployment_for_govern(name, self.recipe),
                run_id=run_id,
                result_consumer=self.result_consumer,
                exclusive_gpu=self.exclusive_gpu,
                gpu_device_memory_gb=self.gpu_device_memory_gb,
                extensions=self.bootstrap.extensions,
                extension_root=self.bootstrap.run_root / "executions" / self.execution_id
                if self.execution_id is not None
                else None,
            ),
            environment=self.environment,
            storage_registry=self.bootstrap.storage_registry,
            stores=self.bootstrap.stores[name],
            output_router=self.bootstrap.output_routers[name],
        )

    def run(self, prepared: PreparedGovern) -> RuntimeResult | MultiPassRuntimeResult:
        return execute_govern(prepared)


@dataclass(frozen=True, slots=True)
class GovernExecutionDriver:
    adapter: GovernRuntimeAdapter

    def execute(
        self, module_address: str, recipe: GovernSpec, run_id: str
    ) -> ModuleExecutionResult:
        name = module_address.removeprefix("govern.")
        stores = self.adapter.bootstrap.stores[name]
        with ExitStack() as stack:
            prepared = self.adapter.prepare(module_address, recipe, run_id)
            stack.callback(prepared.close)
            training = None
            full_recipe = self.adapter.recipe
            # Standard LeRobot Receipts carry locators for future Mix modules.
            needs_training = (
                recipe.reader.type == "lerobot"
                or any(source.use == name for _, mix in full_recipe.mixes for source in mix.sources)
                or any(
                    getattr(stage, "type", "") == "field_statistics" for stage in recipe.pipeline
                )
            )
            runtime_result = self.adapter.run(prepared)
            output = runtime_result.output
            if any(not item.published for item in output.datasets):
                raise ConfigurationError("Governance publication is incomplete")
            if any(item.dataset_status != "complete" for item in output.dataset_publications):
                raise ConfigurationError(
                    "Dataset publication is incomplete; inspect its publication summary"
                )
            if needs_training:
                from recipe.common.storage.artifacts import TrainingArtifacts
                from recipe.govern.govern_artifacts import (
                    prepare_inputs,
                    publish_training_outputs,
                )

                directory = Path(stack.enter_context(TemporaryDirectory(prefix="govern-training-")))
                deployment = self.adapter.bootstrap.deployment_for_govern(name, full_recipe)
                assert stores.profile is not None and stores.profile.receipts is not None
                artifacts = TrainingArtifacts(
                    stores, stores.profile.receipts.store, directory, deployment.training
                )
                inputs = prepare_inputs(
                    prepared.components.reader,
                    deployment,
                    artifacts,
                    directory / "inputs",
                    metadata_directory=prepared.runtime_context.layout.directory,
                    included_dataset_uris={item.source_dataset_uri for item in output.datasets},
                )
                # Locators cover the full inventory; Mix selects only active Episodes.
                training = publish_training_outputs(
                    inputs,
                    output,
                    recipe,
                    deployment,
                    run_id,
                    artifacts,
                    registry=prepared.registry,
                )
        if not hasattr(runtime_result, "annotations") and any(
            getattr(item, "derivations", ()) for item in runtime_result.execution.outputs
        ):
            raise ConfigurationError("Govern annotation results cannot be pinned in a Receipt")
        annotations = list(getattr(runtime_result, "annotations", ()))
        incomplete = tuple(getattr(runtime_result, "incomplete_annotation_datasets", ()))
        if incomplete:
            annotations = self._repair_annotations(
                name,
                stores,
                output,
                annotations,
                incomplete,
                run_id,
                scratch_root=RunLayout(
                    prepared.runtime_context.plan.effective_driver_work_root, run_id
                ).scratch_directory
                / "annotations",
            )
        document: dict[str, object] = {
            "schema_version": "govern-receipt/v2",
            "module": module_address,
            "run_id": run_id,
            "coverage": output.total_episodes,
            "datasets": [item.to_dict() for item in output.datasets],
            "catalogs": [
                {
                    "collection_id": item.collection_id,
                    "dataset_ids": list(item.dataset_ids),
                    "row_count": item.row_count,
                    "manifest_ref": item.manifest_ref.to_dict(),
                    "shard_refs": [shard.artifact_ref.to_dict() for shard in item.shards],
                }
                for item in output.catalogs
            ],
            "dataset_publications": [item.to_dict() for item in output.dataset_publications],
            "annotations": [_annotation_record(item) for item in annotations],
            "artifacts": [ref.to_dict() for ref in _output_artifacts(output, annotations)],
        }
        if training is not None:
            document["training"] = training
            refs = document["artifacts"]
            assert isinstance(refs, list)
            document["artifacts"] = [*refs, *training["artifacts"]]
        if output.dataset_reports:
            document["dataset_reports"] = [report.to_dict() for report in output.dataset_reports]
            logging.getLogger(__name__).warning(
                "module=%s run_id=%s Govern completed with Dataset reports: %s",
                module_address,
                run_id,
                [
                    (report.source_dataset_uri, dict(report.summary))
                    for report in output.dataset_reports
                ],
            )
        digest, _ = GovernReceiptStore(stores).commit(document)
        failed_episodes = sum(item.counts.failed for item in output.datasets)
        if failed_episodes:
            logging.getLogger(__name__).warning(
                "module=%s run_id=%s Govern committed with %s isolated failed Episodes; "
                "failure records are retained and Mix excludes non-active Episodes.",
                module_address,
                run_id,
                failed_episodes,
            )
        if training is None or len(output.catalogs) != 1:
            logging.getLogger(__name__).warning(
                "module=%s run_id=%s Govern published without Mix-readable descriptors or "
                "one Catalog; future Mix consumption will fail. For LeRobot, enable "
                "writer.catalog.enabled before the first Govern; use a new execution_id "
                "to change an already frozen Govern.",
                module_address,
                run_id,
            )
        return ModuleExecutionResult(digest)

    def _repair_annotations(
        self,
        name: str,
        stores: StoreSet,
        output: GovernanceCollectionWriteResult,
        annotations: list[AnnotationPublishResult],
        incomplete: tuple[str, ...],
        run_id: str,
        *,
        scratch_root: Path,
    ) -> list[AnnotationPublishResult]:
        by_uri = {item.source_dataset_uri: item for item in output.datasets}
        ensure_local_directory(scratch_root, "annotation_scratch_root")
        with TemporaryDirectory(dir=scratch_root, prefix="govern-annotation-repair-") as directory:
            publisher = AnnotationPublisher(
                stores, scratch_root=directory, router=self.adapter.bootstrap.output_routers[name]
            )
            verifier = AnnotationDatasetVerifier(
                stores, scratch_root=directory, router=self.adapter.bootstrap.output_routers[name]
            )
            for dataset_uri in incomplete:
                dataset = by_uri.get(dataset_uri)
                if dataset is None:
                    raise ConfigurationError("incomplete Annotation has no Governance Dataset")
                manifest = DatasetManifest(
                    format_name=LeRobotV21Format.FORMAT_NAME,
                    dataset_uri=dataset_uri,
                    episode_index_uri=f"{dataset_uri.rstrip('/')}/{LeRobotV21Format.EPISODES_PATH}",
                )
                if manifest.dataset_id != dataset.dataset_id:
                    raise ConfigurationError("Annotation Dataset identity differs")
                jsonl_ref = publisher.repair_jsonl_from_parquet(manifest=manifest, run_id=run_id)
                verified = verifier.verify(manifest=manifest, run_id=run_id)
                skipped = verified.row_count > DEFAULT_ANNOTATION_JSONL_ROW_LIMIT
                if not skipped and jsonl_ref is None:
                    raise ConfigurationError("declared Annotation JSONL is incomplete")
                annotations.append(
                    AnnotationPublishResult(
                        dataset_id=verified.dataset_id,
                        source_dataset_uri=verified.dataset_uri,
                        run_id=run_id,
                        store_name=verified.store_name,
                        parquet_ref=verified.artifact_ref,
                        jsonl_ref=jsonl_ref,
                        counts=verified.counts,
                        jsonl_status="skipped_row_limit" if skipped else "published",
                        jsonl_row_limit=DEFAULT_ANNOTATION_JSONL_ROW_LIMIT,
                        output_form=verified.output_form,
                        part_artifact_refs=verified.part_artifact_refs,
                    )
                )
        return annotations

    def verify(self, result: ModuleExecutionResult, module_address: str) -> ModuleExecutionResult:
        name = module_address.removeprefix("govern.")
        stores = self.adapter.bootstrap.stores.get(name)
        if stores is None or name not in dict(self.adapter.recipe.govern):
            raise ConfigurationError("Govern Receipt module is not selected")
        receipt_store = GovernReceiptStore(stores)
        receipt = receipt_store.load(result.receipt_digest)
        if receipt is None:
            raise ConfigurationError(f"Govern Receipt is missing: {result.receipt_digest}")
        module = receipt.get("module")
        if module != module_address:
            raise ConfigurationError("Govern Receipt module differs from Execution result")
        if self.adapter.execution_id is not None and receipt.get("run_id") != private_run_id(
            self.adapter.execution_id, name
        ):
            raise ConfigurationError(
                f"Govern Receipt for {module} belongs to a different Execution; "
                "check execution_id/run_root and restore its original result reference; "
                "cross-Execution reuse is not supported"
            )
        receipt_store.verify(receipt, read_payload="training" not in receipt)
        return verified_govern_result(result, receipt, self.adapter.bootstrap.run_root)


def verified_govern_result(
    result: ModuleExecutionResult, receipt: Mapping[str, object], run_root: Path
) -> ModuleExecutionResult:
    """Verify counts against the receipt and fill available local run metadata."""
    datasets = receipt["datasets"]
    if not isinstance(datasets, list):
        raise ConfigurationError("Govern Receipt datasets are invalid")
    active = filtered = failed = skipped = 0
    for dataset in datasets:
        if not isinstance(dataset, Mapping):
            raise ConfigurationError("Govern Receipt Dataset is invalid")
        raw_counts = dataset.get("counts")
        if not isinstance(raw_counts, Mapping):
            raise ConfigurationError("Govern Receipt Dataset counts are invalid")
        counts = GovernanceCounts.from_dict(raw_counts)
        if counts.total != dataset.get("row_count"):
            raise ConfigurationError("Govern Receipt Dataset counts differ from row_count")
        active += counts.active
        filtered += counts.filtered
        failed += counts.failed
        skipped += counts.skipped
    counts = GovernanceCounts(active, filtered, failed, skipped)
    if counts.total != receipt["coverage"] or (
        result.counts is not None and result.counts != counts
    ):
        raise ConfigurationError("Govern Receipt Episode counts differ from Execution result")
    receipt_run_id = receipt["run_id"]
    assert isinstance(receipt_run_id, str)
    timing = result.timing or _load_run_timing(run_root, receipt_run_id)
    input_data = result.input_data_summary or load_input_data_summary(
        RunLayout(run_root, receipt_run_id).directory
    )
    return replace(result, counts=counts, timing=timing, input_data_summary=input_data)


def _load_run_timing(run_root: Path, run_id: str) -> RunTimingSnapshot | None:
    try:
        status = load_status_snapshot(RunLayout(run_root, run_id).status_file)
    except (OSError, ValueError):
        return None
    if status.run_id != run_id or status.outcome not in {
        RunOutcome.SUCCEEDED,
        RunOutcome.SUCCEEDED_WITH_CLEANUP_PENDING,
    }:
        return None
    return status.timing


def _output_artifacts(
    output: GovernanceCollectionWriteResult,
    annotations: list[AnnotationPublishResult],
) -> tuple[ArtifactRef, ...]:
    refs: dict[str, ArtifactRef] = {}

    def include(ref: ArtifactRef) -> None:
        uri = ref.location.uri
        previous = refs.get(uri)
        if previous is not None and previous != ref:
            raise ConfigurationError(f"Govern output has conflicting ArtifactRefs: {uri}")
        refs[uri] = ref

    for dataset in output.datasets:
        include(dataset.artifact_ref)
        for ref in dataset.part_artifact_refs:
            include(ref)
    for report in output.dataset_reports:
        include(report.artifact_ref)
    for catalog in output.catalogs:
        include(catalog.manifest_ref)
        for shard in catalog.shards:
            include(shard.artifact_ref)
    for publication in output.dataset_publications:
        for ref in publication.artifact_refs:
            include(ref)
    for annotation in annotations:
        include(annotation.parquet_ref)
        for ref in annotation.part_artifact_refs:
            include(ref)
        if annotation.jsonl_ref is not None:
            include(annotation.jsonl_ref)
    return tuple(refs[key] for key in sorted(refs))


def _annotation_record(item: AnnotationPublishResult) -> dict[str, object]:
    return {
        "dataset_id": item.dataset_id,
        "source_dataset_uri": item.source_dataset_uri,
        "run_id": item.run_id,
        "store_name": item.store_name,
        "counts": item.counts.to_dict(),
        "row_count": item.counts.annotation_row_count,
        "jsonl_status": item.jsonl_status,
        "jsonl_row_limit": item.jsonl_row_limit,
        "parquet_ref": item.parquet_ref.to_dict(),
        "jsonl_ref": None if item.jsonl_ref is None else item.jsonl_ref.to_dict(),
        "output_form": item.output_form,
        "part_refs": [ref.to_dict() for ref in item.part_artifact_refs],
    }
