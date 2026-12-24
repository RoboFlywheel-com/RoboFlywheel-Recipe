from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from tests.unit.govern.pipeline.multipass.test_converge_runtime import _provider, _ThresholdConverge

from recipe.common.core import (
    ConfigurationError,
    ContractError,
    DataInvariantError,
    DatasetManifest,
)
from recipe.common.core.registry import ComponentKind
from recipe.govern.pipeline.multipass import (
    CommittedControlStore,
    ConvergeOperationIdentity,
    ConvergeRuntime,
)
from recipe.govern.pipeline.multipass.converge_execution import (
    ConvergeExecutionContext,
    ConvergeExecutionMode,
    ConvergePublicationContext,
    publish_converge_dataset,
    requires_shared_write_coordination,
    validate_converge_execution,
)
from recipe.govern.registry import create_builtin_registry
from recipe.govern.stages.converge.dataset_embedding_dedup import (
    DatasetEmbeddingDedup,
    DedupProjection,
    VectorReference,
)

pytestmark = pytest.mark.usefixtures("example_stage_registry")


class WorkerConverge(_ThresholdConverge):
    execution_mode = ConvergeExecutionMode.DATASET_WORKER


@pytest.mark.parametrize("declaration", [False, True])
def test_shared_write_coordination_is_an_explicit_boolean_capability(declaration):
    operation = SimpleNamespace(requires_shared_write_coordination=lambda: declaration)
    assert requires_shared_write_coordination(operation) is declaration
    assert requires_shared_write_coordination(_ThresholdConverge()) is True


@pytest.mark.parametrize("declaration", [0, 1, None, "false"])
def test_invalid_shared_write_capability_is_rejected_before_execution(declaration):
    operation = SimpleNamespace(requires_shared_write_coordination=lambda: declaration)
    with pytest.raises(ConfigurationError, match="boolean"):
        validate_converge_execution(operation, None)


def test_dataset_dedup_declares_coordination_from_bound_backend_without_constructing_it():
    class Factory:
        def projects_dedup_status(self, configuration):
            assert configuration == {"output_mode": "opensearch"}
            return False

        def __call__(self, configuration):
            pytest.fail("capability validation must not construct a backend")

    operation = DatasetEmbeddingDedup(
        feature_from="video_embedding", vector_backend_factory=Factory()
    )
    operation.bind_pipeline_inputs(
        {
            "video_embedding": SimpleNamespace(
                vector_configuration=lambda: {"output_mode": "opensearch"}
            )
        }
    )
    assert requires_shared_write_coordination(operation) is False
    assert requires_shared_write_coordination(DatasetEmbeddingDedup(feature_from="video_embedding"))


class RecordingExecutor:
    def __init__(self, *, fail: bool = False) -> None:
        self.executions = 0
        self.publications = 0
        self.fail = fail

    def execute(self, operation, provider, context):
        self.executions += 1
        if self.fail:
            raise RuntimeError("executor failed")
        return operation.converge(provider)

    def publish(self, operation, context):
        self.publications += 1
        operation.publish_dataset(context)


def _context(tmp_path):
    return ConvergeExecutionContext(
        run_id="run-1",
        segment="cv1",
        dataset=DatasetManifest("lerobot_v2.1", "file:///dataset", "file:///index"),
        scratch_root=tmp_path / "scratch",
    )


def _execute(tmp_path, operation, executor=None, context=None):
    return ConvergeRuntime().run(
        run_id="run-1",
        provider_segment="pass1",
        segment="cv1",
        source_fingerprint="source-fingerprint",
        dataset_catalog_digest="catalog-digest",
        episode_index_manifest_digest="index-digest",
        provider=_provider(tmp_path),
        operation=operation,
        operation_identity=ConvergeOperationIdentity(implementation="test.port", options={}),
        output_store=CommittedControlStore(tmp_path / "decisions"),
        worker_executor=executor,
        execution_context=context,
    )


def test_worker_dispatch_commits_and_completed_resume_does_not_execute(tmp_path: Path):
    executor = RecordingExecutor()
    first = _execute(tmp_path, WorkerConverge(), executor, _context(tmp_path))
    second = _execute(tmp_path, WorkerConverge(), executor, _context(tmp_path))
    assert first.decisions_manifest.keep_count == 2
    assert first.decisions_manifest.drop_count == 1
    assert second.resumed
    assert executor.executions == 1


def test_default_driver_ignores_worker_port(tmp_path: Path):
    executor = RecordingExecutor(fail=True)
    assert _execute(tmp_path, _ThresholdConverge(), executor).decisions_manifest.total_count == 3
    assert executor.executions == 0


def test_worker_requires_explicit_adapter_and_matching_context(tmp_path: Path):
    with pytest.raises(ConfigurationError, match="host-provided"):
        _execute(tmp_path, WorkerConverge())
    with pytest.raises(ContractError, match="matching execution context"):
        _execute(
            tmp_path,
            WorkerConverge(),
            RecordingExecutor(),
            replace(_context(tmp_path), run_id="other-run"),
        )
    assert not (tmp_path / "decisions" / "segment-completion.json").exists()


def test_worker_failure_does_not_commit_completion(tmp_path: Path):
    with pytest.raises(RuntimeError, match="executor failed"):
        _execute(tmp_path, WorkerConverge(), RecordingExecutor(fail=True), _context(tmp_path))
    assert not (tmp_path / "decisions" / "segment-completion.json").exists()


def test_registered_dedup_requires_complete_vector_evidence_without_backend_side_effects(tmp_path):
    registry = create_builtin_registry()
    operation = registry.create(
        "dataset_embedding_dedup",
        kind=ComponentKind.CONVERGE_OP,
        parameters={"feature_from": "video_embedding", "similarity_threshold": 0.9},
    )
    assert isinstance(operation, DatasetEmbeddingDedup)
    with pytest.raises(ConfigurationError, match="host-provided"):
        validate_converge_execution(operation, None)
    with pytest.raises(DataInvariantError, match="complete V2"):
        list(operation.converge(_provider(tmp_path)))


@pytest.mark.parametrize("threshold", [True, -1.1, 1.1, float("inf"), float("nan"), "0.9"])
def test_dedup_threshold_validation(threshold):
    with pytest.raises(ConfigurationError, match="similarity_threshold"):
        DatasetEmbeddingDedup.validate_configuration(
            feature_from="video_embedding", similarity_threshold=threshold
        )


def test_projection_representation_preserves_zero_episode_index():
    reference = VectorReference("id", "oss://video", "model", "oss://dataset", 3, "main")
    assert DedupProjection(reference, False, 0).representative_episode_index == 0
    with pytest.raises(ValueError):
        DedupProjection(reference, True, 0)
    with pytest.raises(ValueError):
        DedupProjection(reference, cast(Any, 1), None)


def _publication(tmp_path, *, published=True):
    execution = _context(tmp_path)
    dataset = execution.dataset
    return ConvergePublicationContext(
        execution=execution,
        source=cast(Any, SimpleNamespace(manifests=(dataset,))),
        decisions_root=tmp_path / "decisions",
        decisions=cast(Any, SimpleNamespace(run_id="run-1", segment="cv1")),
        governance=cast(
            Any,
            SimpleNamespace(
                datasets=(
                    SimpleNamespace(
                        dataset_id=dataset.dataset_id,
                        source_dataset_uri=dataset.dataset_uri,
                        run_id="run-1",
                        published=published,
                    ),
                )
            ),
        ),
        stores=cast(Any, None),
    )


class Publisher:
    execution_mode = ConvergeExecutionMode.DATASET_WORKER

    def publish_dataset(self, context):
        if context.stores is None:
            raise RuntimeError("publication failure")


def test_publication_requires_formal_matching_facts_before_dispatch(tmp_path: Path):
    executor = RecordingExecutor()
    with pytest.raises(DataInvariantError, match="matching published"):
        publish_converge_dataset(
            Publisher(), _publication(tmp_path, published=False), worker_executor=executor
        )
    assert executor.publications == 0
    with pytest.raises(DataInvariantError):
        publish_converge_dataset(
            Publisher(),
            replace(
                _publication(tmp_path), execution=replace(_context(tmp_path), run_id="different")
            ),
            worker_executor=executor,
        )
    with pytest.raises(RuntimeError, match="publication failure"):
        publish_converge_dataset(Publisher(), _publication(tmp_path), worker_executor=executor)
    assert executor.publications == 1


def test_existing_operation_without_publication_capability_has_no_side_effect(tmp_path: Path):
    publish_converge_dataset(_ThresholdConverge(), _publication(tmp_path, published=False))


def test_recipe_spec_can_be_imported_in_fresh_process():
    subprocess.run([sys.executable, "-c", "from recipe.govern.spec import GovernSpec"], check=True)


def test_public_runtime_checks_producer_binding_before_source_preparation(tmp_path, monkeypatch):
    from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
    from recipe.govern.pipeline.multipass import dataset_runtime
    from recipe.govern.pipeline.runtime import Runtime
    from recipe.govern.spec import GovernSpec

    def forbidden(*args, **kwargs):
        raise AssertionError("source preparation must follow adapter preflight")

    monkeypatch.setattr(dataset_runtime, "prepare_frozen_source", forbidden)
    recipe = GovernSpec.from_dict(
        {
            "name": "preflight_ports",
            "reader": {"type": "lerobot", "paths": [str(tmp_path / "not-enumerated")]},
            "pipeline": [
                {"example_tag": {"tag": "before"}},
                {
                    "converge": {
                        "op": "dataset_embedding_dedup",
                        "feature_from": "video_embedding",
                        "similarity_threshold": 0.9,
                        "provider": {"type": "inline_evidence", "fields": {"tag": "example_tag"}},
                    }
                },
                {"example_filter": {}},
            ],
            "writer": {"type": "governance_sidecar"},
        }
    )
    with pytest.raises(ConfigurationError, match="feature_from"):
        Runtime(
            environment={
                "EC_RUN_DIR": str(tmp_path),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            governance_scratch_root=tmp_path / "scratch",
        ).run(recipe, run_id="port-preflight")
