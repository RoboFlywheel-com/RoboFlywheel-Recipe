"""Implementation of environment, cluster, and pipeline self-checks."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    ArtifactStore,
    ObjectProbeResult,
    PosixArtifactStore,
    QualificationReceipt,
    StorageBackend,
    StorageFactory,
    StoragePlan,
    StorageProviderRegistration,
    StorageProviderRegistry,
    StorageScope,
    StoreSet,
    TomlCredentialResolver,
    create_default_storage_registry,
    load_storage_profile,
)
from recipe.govern.governance import (
    GovernanceDatasetVerification,
    GovernanceDatasetVerifier,
    GovernanceFormat,
    GovernanceStorageProbeResult,
    probe_governance_publication,
)
from recipe.govern.loader import load_govern_recipe
from recipe.govern.pipeline import ExecutionPlan, compile_execution_plan
from recipe.govern.registry import create_registry
from recipe.govern.stages import LeRobotV21Format
from recipe.govern.stages.readers import LeRobotReader
from recipe.stage_extensions import ExtensionSet


@dataclass(frozen=True, slots=True)
class EnvironmentCheck:
    """One observable dependency check and its remediation."""

    name: str
    passed: bool
    detail: str
    remediation: str


@dataclass(frozen=True, slots=True)
class PipelineVerification:
    """Compiled-plan and source-enumeration summary without Ray startup."""

    plan: ExecutionPlan
    datasets: int
    episodes: int
    frames: int
    tasks: int


@dataclass(frozen=True, slots=True)
class StorageVerification:
    """One named object-store qualification result."""

    store_name: str
    root_uri: str
    probe: ObjectProbeResult
    receipt: QualificationReceipt | None = None


@dataclass(frozen=True, slots=True)
class GovernanceStorageVerification:
    """One non-destructive Governance publication probe on a named store."""

    store_name: str
    root_uri: str
    probe: GovernanceStorageProbeResult


@dataclass(frozen=True, slots=True)
class RegisteredStore:
    store: ArtifactStore
    registration: StorageProviderRegistration
    stores: StoreSet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify Curator runtime prerequisites")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("env", help="check Python and required executable dependencies")
    subparsers.add_parser("cluster", help="start/connect to Ray and run a remote probe")
    ecs_cluster = subparsers.add_parser(
        "ecs-cluster",
        help="verify exact static ECS Ray members, resources, and runtime identity",
    )
    ecs_cluster.add_argument(
        "--expectation-base64",
        required=True,
        help="secret-free deployment expectation emitted by the ECS launcher",
    )
    pipeline = subparsers.add_parser(
        "pipeline",
        help="compile a Recipe and enumerate source tasks without starting Ray",
    )
    pipeline.add_argument("--config", required=True, help="path to a Recipe YAML file")
    pipeline.add_argument(
        "--stage-file",
        action="append",
        default=[],
        help="trusted external Stage file; may be repeated",
    )
    pipeline.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override an existing Recipe field; may be repeated",
    )
    dataset = subparsers.add_parser(
        "dataset",
        help="verify one local LeRobot v2.1 dataset and its published Governance Sidecar",
    )
    dataset.add_argument("path", help="path to exactly one local LeRobot v2.1 dataset root")
    dataset.add_argument("--run-id", required=True, help="exact Governance run ID to verify")
    dataset.add_argument(
        "--format",
        choices=[item.value for item in GovernanceFormat],
        default=GovernanceFormat.PARQUET.value,
        help="Governance physical format (default: parquet)",
    )
    storage = subparsers.add_parser(
        "storage",
        help="qualify one named OSS store without deleting any object",
    )
    storage.add_argument("--deployment", required=True, help="deployment YAML path")
    storage.add_argument("--store", required=True, help="named store to qualify")
    storage.add_argument(
        "--credentials-file",
        help=("user-owned TOML credential file; defaults to ROBOFLYWHEEL_CREDENTIALS_FILE"),
    )
    governance_storage = subparsers.add_parser(
        "governance-storage",
        help="publish and verify Governance Sidecars on OSS without deleting any object",
    )
    governance_storage.add_argument("--deployment", required=True, help="deployment YAML path")
    governance_storage.add_argument("--store", required=True, help="named store to qualify")
    governance_storage.add_argument(
        "--credentials-file",
        help=("user-owned TOML credential file; defaults to ROBOFLYWHEEL_CREDENTIALS_FILE"),
    )
    return parser


def inspect_environment() -> tuple[EnvironmentCheck, ...]:
    """Inspect the M0 development/runtime dependencies without mutating state."""

    version = sys.version_info[:3]
    python_ok = (3, 10) <= version[:2] < (3, 14)
    checks = [
        EnvironmentCheck(
            name="python",
            passed=python_ok,
            detail=f"{version[0]}.{version[1]}.{version[2]}",
            remediation="install Python >=3.10,<3.14 and recreate the virtual environment",
        ),
        _module_check(
            name="ray",
            import_name="ray",
            distribution_name="ray",
            remediation="install the Ray extra: pip install -e '.[ray]'",
        ),
        _module_check(
            name="pyarrow",
            import_name="pyarrow",
            distribution_name="pyarrow",
            remediation="install the LeRobot extra: pip install -e '.[lerobot]'",
        ),
        _binary_check(
            name="ffmpeg",
            candidates=("ffmpeg",),
            remediation="install ffmpeg and ensure its executable is on PATH",
        ),
        _binary_check(
            name="ray-cli",
            candidates=(str(Path(sys.executable).with_name("ray")), "ray"),
            remediation="install the Ray extra in the active virtual environment",
        ),
    ]
    return tuple(checks)


def verify_pipeline(
    config_path: str,
    *,
    overrides: Sequence[str] = (),
    stage_files: Sequence[str | Path] = (),
) -> PipelineVerification:
    """Compile and enumerate a Recipe while deliberately avoiding Ray imports/startup."""

    recipe = load_govern_recipe(config_path, overrides)
    extensions = ExtensionSet.from_files(stage_files) if stage_files else None
    components = recipe.bind(create_registry(extensions))
    if not isinstance(components.reader, LeRobotReader):
        raise ConfigurationError("M0 pipeline verification currently requires LeRobotReader")
    pipeline = components.compile_stage_inventory(name=recipe.name)
    plan = compile_execution_plan(recipe=recipe, components=components, pipeline=pipeline)
    dataset_plans = components.reader.build_task_plans()
    refs = tuple(ref for dataset_plan in dataset_plans for ref in dataset_plan.episode_refs)
    return PipelineVerification(
        plan=plan,
        datasets=len(dataset_plans),
        episodes=len(refs),
        frames=sum(ref.frame_count or 0 for ref in refs),
        tasks=sum(len(dataset_plan.tasks) for dataset_plan in dataset_plans),
    )


def verify_storage(
    deployment_path: str | Path,
    *,
    store_name: str,
    credentials_path: str | Path | None,
    storage_registry: StorageProviderRegistry | None = None,
) -> StorageVerification:
    """Qualify one named Store through its frozen provider registration."""

    loaded = _load_registered_store(
        deployment_path,
        store_name=store_name,
        credentials_path=credentials_path,
        storage_registry=storage_registry,
    )
    probe = cast(ObjectProbeResult, loaded.registration.qualify(loaded.store))
    descriptor = StoragePlan.from_stores(loaded.stores, source="verification").stores[store_name]
    receipt = QualificationReceipt.issue(
        descriptor,
        probes={
            "conditional_create": probe.conditional_create,
            "conditional_replace": probe.conditional_replace,
            "multipart_upload": probe.multipart_upload,
            "server_side_copy": probe.server_side_copy,
        },
    )
    return StorageVerification(
        store_name=store_name,
        root_uri=loaded.store.root_uri,
        probe=probe,
        receipt=receipt,
    )


def verify_governance_storage(
    deployment_path: str | Path,
    *,
    store_name: str,
    credentials_path: str | Path | None,
    storage_registry: StorageProviderRegistry | None = None,
) -> GovernanceStorageVerification:
    """Exercise same-run replacement and distinct-run coexistence below a fresh OSS prefix."""

    loaded = _load_registered_store(
        deployment_path,
        store_name=store_name,
        credentials_path=credentials_path,
        storage_registry=storage_registry,
    )
    with tempfile.TemporaryDirectory(prefix="recipe-verify-governance-storage-") as scratch_root:
        probe = probe_governance_publication(loaded.store, scratch_root=scratch_root)
    return GovernanceStorageVerification(
        store_name=store_name,
        root_uri=loaded.store.root_uri,
        probe=probe,
    )


def _load_registered_store(
    deployment_path: str | Path,
    *,
    store_name: str,
    credentials_path: str | Path | None,
    storage_registry: StorageProviderRegistry | None = None,
) -> RegisteredStore:
    profile = load_storage_profile(deployment_path)
    credentials = None if credentials_path is None else TomlCredentialResolver(credentials_path)
    registry = (
        create_default_storage_registry() if storage_registry is None else storage_registry.freeze()
    )
    stores = StorageFactory(
        registry,
        credentials=credentials,
    ).build(profile)
    store = stores.require(store_name)
    if store.backend is not StorageBackend.OBJECT:
        raise ConfigurationError(
            f"storage verification requires an object Store, got {store.root_uri!r}"
        )
    configured = profile.stores.get(store_name)
    if configured is None:
        raise ConfigurationError(f"unknown configured Store {store_name!r}")
    return RegisteredStore(store, registry.require(configured.provider), stores)


def verify_dataset(
    path: str | Path,
    *,
    run_id: str,
    storage_format: GovernanceFormat = GovernanceFormat.PARQUET,
) -> GovernanceDatasetVerification:
    """Verify one exact local LeRobot dataset Governance run file."""

    configured_root = Path(path).expanduser()
    try:
        dataset_root = configured_root.resolve(strict=True)
    except OSError as error:
        raise ConfigurationError(f"dataset path does not exist: {configured_root}") from error
    if not dataset_root.is_dir():
        raise ConfigurationError(f"dataset path is not a directory: {dataset_root}")

    LeRobotV21Format(dataset_root).validate(require_data_files=True)
    plans = LeRobotReader([dataset_root]).build_task_plans()
    if len(plans) != 1 or plans[0].manifest.dataset_uri != dataset_root.as_uri():
        raise ConfigurationError(
            "dataset verification requires path to name exactly one LeRobot v2.1 dataset root"
        )
    plan = plans[0]
    stores = StoreSet(
        {
            "dataset": PosixArtifactStore(
                dataset_root,
                scope=StorageScope.NODE_LOCAL,
            )
        }
    )
    with tempfile.TemporaryDirectory(prefix="recipe-verify-dataset-") as scratch_root:
        return GovernanceDatasetVerifier(stores, scratch_root=scratch_root).verify(
            manifest=plan.manifest,
            expected_episode_refs=plan.episode_refs,
            run_id=run_id,
            storage_format=storage_format,
        )


def verify_cluster() -> dict[str, Any]:
    """Start or connect through ClusterClient and validate Ray object/remote execution."""

    try:
        import ray
    except ImportError as error:  # pragma: no cover - exercised without the optional extra
        raise ConfigurationError(
            "Ray is not installed; run recipe-verify env for remediation"
        ) from error

    from recipe.executor.cluster import ClusterClient

    with ClusterClient() as client:
        payload = {"probe": "object-store-ok"}
        if ray.get(ray.put(payload)) != payload:
            raise RuntimeError("Ray object store round-trip returned unexpected data")
        remote_probe = ray.remote(_cluster_probe)
        remote_result = ray.get(remote_probe.remote())
        if remote_result != "remote-task-ok":
            raise RuntimeError("Ray remote task returned unexpected data")
        nodes_fn = cast(Callable[[], list[dict[str, Any]]], ray.nodes)
        resources_fn = cast(Callable[[], dict[str, float]], ray.cluster_resources)
        nodes = [node for node in nodes_fn() if node.get("Alive")]
        resources = resources_fn()
        return {
            "address": client.address,
            "managed": client.manages_cluster,
            "nodes": len(nodes),
            "cpus": resources.get("CPU", 0.0),
            "gpus": resources.get("GPU", 0.0),
            "object_store_memory": resources.get("object_store_memory", 0.0),
            "probe": remote_result,
        }


def _cluster_probe() -> str:
    return "remote-task-ok"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "env":
            checks = inspect_environment()
            _print_environment(checks)
            return 0 if all(check.passed for check in checks) else 1
        if args.command == "cluster":
            cluster_result = verify_cluster()
            print(
                "PASS cluster: "
                f"address={cluster_result['address']} "
                f"managed={str(cluster_result['managed']).lower()} "
                f"nodes={cluster_result['nodes']} cpus={cluster_result['cpus']:g} "
                f"gpus={cluster_result['gpus']:g} "
                f"object_store_memory={cluster_result['object_store_memory']:g} "
                f"probe={cluster_result['probe']}"
            )
            return 0
        if args.command == "ecs-cluster":
            from recipe.deployment.ecs.verification import (
                decode_ecs_cluster_expectation,
                verify_live_ecs_cluster,
            )

            expectation = decode_ecs_cluster_expectation(args.expectation_base64)
            report, snapshot, shared_paths = verify_live_ecs_cluster(expectation)
            print(
                json.dumps(
                    {
                        "report": report.to_dict(),
                        "snapshot": snapshot.to_dict(),
                        "shared_paths": [item.to_dict() for item in shared_paths],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            return 0
        if args.command == "pipeline":
            pipeline_result = verify_pipeline(
                args.config, overrides=args.overrides, stage_files=args.stage_file
            )
            print("PASS pipeline")
            print(pipeline_result.plan.describe())
            print(f"datasets={pipeline_result.datasets}")
            print(f"episodes={pipeline_result.episodes}")
            print(f"frames={pipeline_result.frames}")
            print(f"tasks={pipeline_result.tasks}")
            return 0
        if args.command == "storage":
            storage_result = verify_storage(
                args.deployment,
                store_name=args.store,
                credentials_path=(
                    args.credentials_file or os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
                ),
            )
            print("PASS storage")
            print(f"store={storage_result.store_name}")
            print(f"root_uri={storage_result.root_uri}")
            print(f"multipart_upload={str(storage_result.probe.multipart_upload).lower()}")
            print(f"conditional_create={str(storage_result.probe.conditional_create).lower()}")
            print(f"conditional_replace={str(storage_result.probe.conditional_replace).lower()}")
            print(f"server_side_copy={str(storage_result.probe.server_side_copy).lower()}")
            print(f"probe_prefix_uri={storage_result.probe.probe_prefix_uri}")
            print(f"retained_objects={storage_result.probe.retained_object_count}")
            if storage_result.receipt is not None:
                print(
                    "qualification_receipt="
                    + json.dumps(
                        storage_result.receipt.to_dict(),
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            print("delete_attempts=0")
            return 0
        if args.command == "governance-storage":
            governance_storage_result = verify_governance_storage(
                args.deployment,
                store_name=args.store,
                credentials_path=(
                    args.credentials_file or os.environ.get("ROBOFLYWHEEL_CREDENTIALS_FILE")
                ),
            )
            probe = governance_storage_result.probe
            print("PASS governance-storage")
            print(f"store={governance_storage_result.store_name}")
            print(f"root_uri={governance_storage_result.root_uri}")
            print(f"dataset_uri={probe.dataset_uri}")
            print(f"first_run_id={probe.first_run_id}")
            print(f"second_run_id={probe.second_run_id}")
            print(f"same_run_overwrite_verified={str(probe.same_run_overwrite_verified).lower()}")
            print(f"distinct_runs_coexist={str(probe.distinct_runs_coexist).lower()}")
            print(f"verified_rows={probe.verified_row_count}")
            print(f"retained_objects={probe.retained_object_count}")
            for uri in probe.retained_object_uris:
                print(f"retained_object_uri={uri}")
            print("delete_attempts=0")
            return 0
        if args.command == "dataset":
            dataset_result = verify_dataset(
                args.path,
                run_id=args.run_id,
                storage_format=GovernanceFormat(args.format),
            )
            print("PASS dataset")
            print(f"dataset_uri={dataset_result.dataset_uri}")
            print(f"dataset_id={dataset_result.dataset_id}")
            print(f"run_id={dataset_result.run_id}")
            print(f"format={dataset_result.storage_format.value}")
            print(f"episodes={dataset_result.episode_count}")
            print(f"rows={dataset_result.row_count}")
            print(f"active={dataset_result.counts.active}")
            print(f"filtered={dataset_result.counts.filtered}")
            print(f"failed={dataset_result.counts.failed}")
            if dataset_result.counts.skipped:
                print(f"skipped={dataset_result.counts.skipped}")
            print(f"size_bytes={dataset_result.size_bytes}")
            print(f"sha256={dataset_result.sha256}")
            return 0
        raise AssertionError(f"unhandled command: {args.command}")
    except Exception as error:
        print(f"FAIL {args.command}: {error}", file=sys.stderr)
        return 1


def _module_check(
    *,
    name: str,
    import_name: str,
    distribution_name: str,
    remediation: str,
) -> EnvironmentCheck:
    if importlib.util.find_spec(import_name) is None:
        return EnvironmentCheck(name, False, "not importable", remediation)
    try:
        version = importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        version = "version unavailable"
    return EnvironmentCheck(name, True, version, remediation)


def _binary_check(
    *,
    name: str,
    candidates: tuple[str, ...],
    remediation: str,
) -> EnvironmentCheck:
    for candidate in candidates:
        path = Path(candidate)
        if path.is_absolute() and path.is_file():
            return EnvironmentCheck(name, True, str(path), remediation)
        found = shutil.which(candidate)
        if found is not None:
            return EnvironmentCheck(name, True, found, remediation)
    return EnvironmentCheck(name, False, "not found on PATH", remediation)


def _print_environment(checks: Sequence[EnvironmentCheck]) -> None:
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"{status} {check.name}: {check.detail}")
        if not check.passed:
            print(f"  fix: {check.remediation}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
