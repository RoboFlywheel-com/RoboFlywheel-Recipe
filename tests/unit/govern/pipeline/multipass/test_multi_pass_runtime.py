# ruff: noqa: E402, I001
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from recipe.common.observability.status.input_data import InputDataSummary, InputRootDataSummary

pytest.importorskip("ray")
pytestmark = pytest.mark.ray
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    DemoDedupConverge,
    DemoPass2AuditOperator,
    DemoSignatureOperator,
    create_executable_multi_pass_registry,
    load_runtime_recipe,
)
from tests.candidate_graph_fixtures import (
    candidate_graph_recipe_mapping,
    create_candidate_graph_fixture_registry,
)

from recipe.common.core import ComponentKind, ComponentRegistry, ConfigurationError, ContractError
from recipe.executor.cluster import ClusterClient, ClusterState
from recipe.executor.ray_data import ExecutionResult
from recipe.common.observability.evidence.models import EvidenceBundleManifest, EvidenceCompleteness
from recipe.common.observability.evidence.incidents.models import IncidentRecord
from recipe.common.observability.common.paths import resolve_run_control_paths
from recipe.common.observability.evidence.run_models import RunEvidenceManifest, RunEvidenceSummary
from recipe.govern.pipeline.multipass import ConvergeContract, ProviderKind
from recipe.govern.pipeline.multipass.runtime import (
    MultiPassRuntime,
    MultiPassRuntimeResult,
    _RetainedClusterContext,
    _run_directory,
)
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec
from recipe.govern.registry import create_builtin_registry
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet


def _governance_dependencies(work_dir: Path) -> tuple[StoreSet, Path]:
    return (
        StoreSet(
            {
                "workspace": PosixArtifactStore(
                    work_dir.resolve(),
                    scope=StorageScope.CLUSTER_SHARED,
                )
            }
        ),
        work_dir / "governance-scratch",
    )


class _RecordingCluster(ClusterClient):
    def __init__(self) -> None:
        super().__init__()
        self.start_count = 0
        self.close_count = 0

    def start(self) -> str:
        self.start_count += 1
        self.state = ClusterState.CONNECTED
        return "recording-cluster"

    def close(self) -> None:
        self.close_count += 1
        self.state = ClusterState.CLOSED


def test_retained_cluster_context_starts_once_across_segment_scopes() -> None:
    cluster = _RecordingCluster()
    context = _RetainedClusterContext(cluster)

    with context:
        pass
    with context:
        pass

    assert cluster.state is ClusterState.CONNECTED
    assert cluster.start_count == 1
    assert cluster.close_count == 0


def test_multi_pass_runtime_requires_explicit_run_identity(tmp_path: Path) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="requires an explicit run_id or EC_JOB_ID"):
        MultiPassRuntime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={
                "EC_RUN_DIR": str(tmp_path / "run"),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe)

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_multi_pass_runtime_uses_canonical_run_directory(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"

    assert (
        _run_directory(
            {"EC_RUN_DIR": str(workspace)},
            run_id="multi-pass-run",
        )
        == (workspace / "runs" / "multi-pass-run").resolve()
    )


def test_run_directory_compatibility_adapter_requires_explicit_run_root() -> None:
    with pytest.raises(ConfigurationError, match="requires EC_RUN_DIR"):
        _run_directory({}, run_id="multi-pass-run")


def test_multi_pass_runtime_requires_identity_derived_run_directory(tmp_path: Path) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="requires EC_RUN_DIR"):
        MultiPassRuntime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={"EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints")},
        ).run(recipe, run_id="missing-run-dir")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_public_runtime_routes_multi_pass_plan_to_segment_runtime(tmp_path: Path) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="requires EC_RUN_DIR"):
        Runtime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={"EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints")},
        ).run(recipe, run_id="public-runtime-route")

    assert cluster.start_count == 0


def test_public_runtime_records_complete_multi_pass_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)
    run_root = tmp_path / "runs"
    environment = {
        "EC_RUN_DIR": str(run_root),
        "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "EC_EVIDENCE_SAMPLE_SECONDS": "60",
    }

    def complete_multi_pass(
        self: MultiPassRuntime, *_args: object, **kwargs: object
    ) -> MultiPassRuntimeResult:
        run_id = str(kwargs["run_id"])
        plan = kwargs["plan"]
        evidence = resolve_run_control_paths(run_id, environment=environment).directory / "evidence"
        assert (evidence / "run-manifest.json").is_file()
        return SimpleNamespace(  # type: ignore[return-value]
            run_id=run_id,
            plan=plan,
            execution=ExecutionResult(outputs=(), failures=(), skipped=()),
            output=SimpleNamespace(total_episodes=3),
            cleanup=None,
            input_data_summary=None,
            dataset_results=(),
            pass1=SimpleNamespace(
                input_data_summary=InputDataSummary(
                    (InputRootDataSummary("file:///multi", 1, 3, 3.0),)
                )
            ),
        )

    monkeypatch.setattr(MultiPassRuntime, "_run_compiled", complete_multi_pass)

    result = Runtime(
        registry=create_executable_multi_pass_registry(),
        cluster_client=cluster,
        stores=stores,
        governance_scratch_root=scratch,
        environment=environment,
    ).run(recipe, run_id="multi-pass-evidence")

    evidence = (
        resolve_run_control_paths("multi-pass-evidence", environment=environment).directory
        / "evidence"
    )
    manifest = RunEvidenceManifest.from_dict(
        json.loads((evidence / "run-manifest.json").read_text(encoding="utf-8"))
    )
    summary = RunEvidenceSummary.from_dict(
        json.loads((evidence / "run-summary.json").read_text(encoding="utf-8"))
    )
    bundle = EvidenceBundleManifest.from_dict(
        json.loads((evidence / "bundle-manifest.json").read_text(encoding="utf-8"))
    )
    assert result.run_id == manifest.run_id == summary.run_id == "multi-pass-evidence"
    input_data = json.loads((evidence.parent / "input-data-summary.json").read_text())
    assert input_data["total"]["duration_seconds"] == 3.0
    assert summary.stages[0].input_count == 3
    assert bundle.completeness is EvidenceCompleteness.COMPLETE


def test_public_runtime_records_multi_pass_failure_incident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)
    environment = {
        "EC_RUN_DIR": str(tmp_path / "runs"),
        "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        "EC_EVIDENCE_SAMPLE_SECONDS": "60",
    }

    def fail_multi_pass(*_args: object, **_kwargs: object) -> MultiPassRuntimeResult:
        raise RuntimeError("multi-pass failed token=super-secret")

    monkeypatch.setattr(MultiPassRuntime, "_run_compiled", fail_multi_pass)

    with pytest.raises(RuntimeError, match="multi-pass failed"):
        Runtime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment=environment,
        ).run(recipe, run_id="multi-pass-failure")

    evidence = (
        resolve_run_control_paths("multi-pass-failure", environment=environment).directory
        / "evidence"
    )
    incident_directory = next((evidence / "incidents").iterdir())
    incident = IncidentRecord.from_dict(
        json.loads((incident_directory / "incident.json").read_text(encoding="utf-8"))
    )
    assert incident.failure_signature.category == "runtime_exception"
    assert incident.stage_name == "runtime"
    assert "super-secret" not in incident.message


def test_multi_pass_runtime_rejects_multiple_converges_before_starting_cluster(
    tmp_path: Path,
) -> None:
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["pipeline"].append(
        {
            "converge": {
                "op": "demo_dedup",
                "provider": {
                    "type": "inline_evidence",
                    "fields": {"score": "signature_score"},
                },
                "threshold": 0.8,
            }
        }
    )
    recipe = GovernSpec.from_dict(document)
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="exactly one ConvergeSegment"):
        MultiPassRuntime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={
                "EC_RUN_DIR": str(tmp_path / "run"),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe, run_id="multiple-converges")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_retained_cluster_context_rejects_a_closed_client() -> None:
    cluster = _RecordingCluster()
    cluster.state = ClusterState.CLOSED

    with (
        pytest.raises(ContractError, match="closed before all segments completed"),
        _RetainedClusterContext(cluster),
    ):
        pass

    assert cluster.start_count == 0


def test_small_multi_pass_plan_is_durable_and_reader_freezes_only_once(tmp_path, monkeypatch):
    from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source
    from recipe.govern.pipeline.planning import compile_execution_plan

    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "input-copy" / "output")
    components = recipe.bind(create_executable_multi_pass_registry())
    plan = compile_execution_plan(
        recipe=recipe,
        components=components,
        pipeline=components.compile_stage_inventory(name=recipe.name),
        enable_auto_fusion=True,
    )
    reader = components.reader
    original = reader.freeze_task_plan
    calls = []

    def freeze():
        calls.append(True)
        return original()

    monkeypatch.setattr(reader, "freeze_task_plan", freeze)
    first = prepare_frozen_source(tmp_path / "run", reader, plan)
    second = prepare_frozen_source(tmp_path / "run", reader, plan)
    assert len(calls) == 1
    assert (tmp_path / "run/task-plan/collection.v3.seal.json").is_file()
    assert first.collection.plan_fingerprint == second.collection.plan_fingerprint
    assert first.collection.episode_count == second.collection.episode_count == 208


@pytest.fixture
def remote_multi_pass_source(tmp_path):
    from recipe.deployment import DeploymentProfile
    from recipe.govern.pipeline.planning import compile_execution_plan
    from tests.unit.govern.stages.readers.test_lerobot_remote import (
        _publish_dataset,
        _runtime_storage,
    )

    stores, router, fake = _runtime_storage(tmp_path)
    _publish_dataset(fake, "a", episode_count=2)
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = ["oss://bucket/root/a"]
    recipe = GovernSpec.from_dict(document)
    components = recipe.bind(create_executable_multi_pass_registry())
    components.reader.configure_runtime_storage(
        stores=stores,
        router=router,
        deployment=DeploymentProfile(storage=stores.profile).freeze(),
    )
    plan = compile_execution_plan(
        recipe=recipe,
        components=components,
        pipeline=components.compile_stage_inventory(name=recipe.name),
        enable_auto_fusion=True,
    )
    try:
        yield components.reader, plan, stores, router, fake
    finally:
        stores.close()


@pytest.mark.parametrize("prewarmed", [False, True])
def test_remote_multi_pass_persists_snapshot_before_seal_and_reuses_it(
    tmp_path, remote_multi_pass_source, prewarmed
):
    from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source
    from tests.unit.govern.stages.readers.test_lerobot_remote import _configured_reader

    reader, plan, stores, router, fake = remote_multi_pass_source
    if prewarmed:
        reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "run/reader-metadata.json",
            report_path=tmp_path / "run/metadata-preparation.json",
        )
    root, plan_root = tmp_path / "run", tmp_path / "plans/multipass"
    snapshot_path = plan_root / "reader-metadata.json"
    if prewarmed:
        plan_root.mkdir(parents=True)
        snapshot_path.write_text("{")
    first = prepare_frozen_source(root, reader, plan, plan_root=plan_root)
    assert snapshot_path.is_file()
    assert (plan_root / "collection.v3.seal.json").is_file()
    snapshot_bytes, snapshot_mtime = snapshot_path.read_bytes(), snapshot_path.stat().st_mtime_ns
    reads = len(fake.opened_ranges)
    second = prepare_frozen_source(root, reader, plan, plan_root=plan_root)
    fresh_reader = _configured_reader(["oss://bucket/root/a"], stores=stores, router=router)
    restored = prepare_frozen_source(root, fresh_reader, plan, plan_root=plan_root)
    assert first.collection.plan_fingerprint == second.collection.plan_fingerprint
    assert first.collection.plan_fingerprint == restored.collection.plan_fingerprint
    assert restored.collection.episode_count == 2
    assert snapshot_path.read_bytes() == snapshot_bytes
    assert snapshot_path.stat().st_mtime_ns == snapshot_mtime
    assert len(fake.opened_ranges) == reads


@pytest.mark.parametrize("damage", ["missing", "invalid_json", "different_source"])
def test_remote_multi_pass_recovery_rejects_invalid_snapshot(
    tmp_path, remote_multi_pass_source, damage
):
    from recipe.common.core import DataInvariantError
    from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source
    from tests.unit.govern.stages.readers.test_lerobot_remote import (
        _configured_reader,
        _publish_dataset,
    )

    reader, plan, stores, router, fake = remote_multi_pass_source
    root, plan_root = tmp_path / "run", tmp_path / "plans/multipass"
    prepare_frozen_source(root, reader, plan, plan_root=plan_root)
    snapshot_path = plan_root / "reader-metadata.json"
    expected_error = DataInvariantError
    if damage == "missing":
        snapshot_path.unlink()
        expected_error = FileNotFoundError
    elif damage == "invalid_json":
        snapshot_path.write_text("{")
    else:
        _publish_dataset(fake, "b")
        other_reader = _configured_reader(["oss://bucket/root/b"], stores=stores, router=router)
        other_snapshot = other_reader.prepare_remote_metadata(
            snapshot_path=tmp_path / "other/reader-metadata.json",
            report_path=tmp_path / "other/metadata-preparation.json",
        )
        other_snapshot.write(snapshot_path)
    original = snapshot_path.read_bytes() if snapshot_path.exists() else None
    fresh_reader = _configured_reader(["oss://bucket/root/a"], stores=stores, router=router)
    with pytest.raises(expected_error):
        prepare_frozen_source(root, fresh_reader, plan, plan_root=plan_root)
    assert (snapshot_path.read_bytes() if snapshot_path.exists() else None) == original


def test_remote_multi_pass_snapshot_write_failure_does_not_commit_plan(
    tmp_path, remote_multi_pass_source, monkeypatch
):
    from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source
    from recipe.govern.stages.readers.lerobot_remote import RemoteLeRobotMetadataSnapshot

    reader, plan, _, _, _ = remote_multi_pass_source
    reader.prepare_remote_metadata(
        snapshot_path=tmp_path / "run/reader-metadata.json",
        report_path=tmp_path / "run/metadata-preparation.json",
    )

    def fail_write(self, path):
        raise OSError("snapshot disk full")

    monkeypatch.setattr(RemoteLeRobotMetadataSnapshot, "write", fail_write)
    plan_root = tmp_path / "plans/multipass"
    with pytest.raises(OSError, match="snapshot disk full"):
        prepare_frozen_source(tmp_path / "run", reader, plan, plan_root=plan_root)
    assert not (plan_root / "collection.v3.seal.json").exists()


@pytest.mark.parametrize(
    "binding",
    [
        {"schema_version": "dataset-multipass/v1", "plan_fingerprint": "old"},
        {
            "schema_version": "dataset-multipass/v2",
            "plan_fingerprint": "old",
            "task_state_schema_version": "task-state/v2",
        },
    ],
)
def test_old_run_is_rejected_before_frozen_source_or_dataset_recovery(tmp_path, binding):
    from recipe.govern.pipeline.multipass.dataset_runtime import prepare_frozen_source

    root = tmp_path / "run"
    root.mkdir()
    binding_path = root / "multipass-binding.json"
    binding_path.write_text(json.dumps(binding))
    completed = root / "datasets" / "dataset" / "dataset-completion.json"
    completed.parent.mkdir(parents=True)
    completed.write_text('{"status":"complete"}')
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    with pytest.raises(ConfigurationError, match="unsupported Task state format.*task-state/v3"):
        prepare_frozen_source(root, SimpleNamespace(), SimpleNamespace(fingerprint="old"))
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"EC_RUN_DIR": "", "EC_CHECKPOINT_DIR": "/tmp/checkpoints"}, "must not be empty"),
        (
            {"EC_RUN_DIR": "oss://bucket/run", "EC_CHECKPOINT_DIR": "/tmp/checkpoints"},
            "local or POSIX path",
        ),
    ],
)
def test_multi_pass_runtime_rejects_invalid_run_directory_before_starting_cluster(
    tmp_path: Path,
    environment: dict[str, str],
    message: str,
) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match=message):
        MultiPassRuntime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment=environment,
        ).run(recipe, run_id="invalid-run-dir")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_multi_pass_runtime_requires_checkpoint_directory_before_starting_cluster(
    tmp_path: Path,
) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="requires EC_CHECKPOINT_DIR"):
        MultiPassRuntime(
            registry=create_executable_multi_pass_registry(),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={"EC_RUN_DIR": str(tmp_path / "run")},
        ).run(recipe, run_id="missing-checkpoint-dir")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


class _WrongProviderKindConverge(DemoDedupConverge):
    contract = ConvergeContract(
        provider_kind=ProviderKind.FEATURE_ARTIFACT,
        payload_schema_name="recipe.inline_evidence",
        payload_schema_version="1",
        partitioning="provider_shard",
        max_working_set_bytes=1024,
    )


class _WrongProviderSchemaConverge(DemoDedupConverge):
    contract = ConvergeContract(
        provider_kind=ProviderKind.INLINE_EVIDENCE,
        payload_schema_name="different-schema",
        payload_schema_version="2",
        partitioning="provider_shard",
        max_working_set_bytes=1024,
    )


class _InvalidContractConverge:
    contract = object()

    def __init__(self, *, threshold: float) -> None:
        self.threshold = threshold

    def converge(self, provider: object) -> tuple[()]:
        del provider
        return ()


def _registry_with_converge(factory: type[object]) -> ComponentRegistry:
    registry = create_builtin_registry()
    registry.register(
        name="demo_signature",
        kind=ComponentKind.OPERATOR,
        factory=DemoSignatureOperator,
    )
    registry.register(
        name="demo_dedup",
        kind=ComponentKind.CONVERGE_OP,
        factory=factory,
    )
    registry.register(
        name="demo_pass2_audit",
        kind=ComponentKind.OPERATOR,
        factory=DemoPass2AuditOperator,
    )
    return registry


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (_WrongProviderKindConverge, "provider_kind"),
        (_WrongProviderSchemaConverge, "payload_schema_name.*payload_schema_version"),
        (_InvalidContractConverge, "must be a ConvergeContract"),
    ],
)
def test_multi_pass_runtime_rejects_incompatible_converge_contract_before_pass1(
    tmp_path: Path,
    factory: type[object],
    message: str,
) -> None:
    recipe = load_runtime_recipe(DEFAULT_RECIPE, tmp_path / "output")
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ContractError, match=message):
        MultiPassRuntime(
            registry=_registry_with_converge(factory),
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={
                "EC_RUN_DIR": str(tmp_path / "run"),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe, run_id="contract-mismatch")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_external_candidate_graph_rejects_pass1_operator_before_starting_cluster(
    tmp_path: Path,
) -> None:
    document = candidate_graph_recipe_mapping(
        output_path=tmp_path / "output",
        source_path=tmp_path / "source",
    )
    document["pipeline"].insert(0, {"demo_signature": {"num_hashes": 128}})
    recipe = GovernSpec.from_dict(document)
    registry = create_candidate_graph_fixture_registry()
    registry.register(
        name="demo_signature",
        kind=ComponentKind.OPERATOR,
        factory=DemoSignatureOperator,
    )
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ConfigurationError, match="cannot silently skip Pass 1 operators"):
        MultiPassRuntime(
            registry=registry,
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={
                "EC_RUN_DIR": str(tmp_path / "run"),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe, run_id="candidate-with-pass1-operator")

    assert cluster.start_count == 0
    assert cluster.close_count == 0


def test_external_candidate_graph_rejects_incompatible_contract_before_manifest_io(
    tmp_path: Path,
) -> None:
    document = candidate_graph_recipe_mapping(
        output_path=tmp_path / "output",
        source_path=tmp_path / "source",
    )
    recipe = GovernSpec.from_dict(document)
    registry = create_builtin_registry()
    registry.register(
        name="candidate_graph_fixture_converge",
        kind=ComponentKind.CONVERGE_OP,
        factory=DemoDedupConverge,
    )
    cluster = _RecordingCluster()
    stores, scratch = _governance_dependencies(tmp_path)

    with pytest.raises(ContractError, match="provider_kind"):
        MultiPassRuntime(
            registry=registry,
            cluster_client=cluster,
            stores=stores,
            governance_scratch_root=scratch,
            environment={
                "EC_RUN_DIR": str(tmp_path / "run"),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe, run_id="candidate-contract-mismatch")

    assert cluster.start_count == 0
    assert cluster.close_count == 0
