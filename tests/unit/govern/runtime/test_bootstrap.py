from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.storage_fakes import FakeOssTransport

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    AliyunOss2Transport,
    MappingCredentialResolver,
    OutputRouter,
    PublicationMode,
    StorageProfile,
    StoreSet,
)
from recipe.deployment import DeploymentProfile
from recipe.govern.runtime import RuntimeBootstrapCompiler, RuntimeContextCompiler


def _deployment(tmp_path: Path) -> DeploymentProfile:
    return DeploymentProfile(
        storage=StorageProfile.from_dict(
            {
                "stores": {
                    "datasets": {
                        "provider": "posix",
                        "root_uri": (tmp_path / "datasets").resolve().as_uri(),
                        "scope": "cluster_shared",
                        "options": {"create": True},
                    }
                },
                "cache": {"local_root": str((tmp_path / "cache").resolve()), "scope": "node_local"},
            }
        )
    )


def test_bootstrap_compiles_one_bound_driver_context(tmp_path: Path) -> None:
    cluster = object()
    executor = object()

    bootstrap = RuntimeBootstrapCompiler(
        {"EC_RUN_DIR": str(tmp_path / "workspace")},
        deployment=_deployment(tmp_path),
        publication_mode=PublicationMode.UNIFIED,
        publication_root=(tmp_path / "publication").resolve().as_uri(),
        cluster_client=cluster,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
    ).compile("run-1", generate=False)

    assert bootstrap.context.run_id == "run-1"
    assert bootstrap.cluster_client is cluster
    assert bootstrap.executor is executor
    assert bootstrap.stores is not None
    assert bootstrap.output_router is not None
    assert bootstrap.storage_plan is not None
    assert bootstrap.storage_plan.source == "deployment+override"
    assert bootstrap.stores.profile is not None
    assert bootstrap.stores.profile.cache is not None
    assert bootstrap.stores.profile.publication is not None
    assert bootstrap.stores.profile.publication.mode is PublicationMode.UNIFIED
    assert (
        bootstrap.storage_plan.stores["run_publication"].root_uri
        == (tmp_path / "publication").resolve().as_uri()
    )


def test_shared_workspace_keeps_admission_scratch_on_driver_local_root(tmp_path: Path) -> None:
    from tests.deployment_fixtures import deployment_document

    raw = deployment_document(tmp_path / "local", source=(tmp_path / "datasets").as_uri())
    raw["paths"].update(
        local_root=str(tmp_path / "local"),
        worker_root=str(tmp_path / "worker"),
        shared_root=str(tmp_path / "shared"),
        workspace="shared",
        dataset_cache="shared",
    )
    sources = tmp_path / "datasets"
    sources.mkdir()
    raw["storage"]["sources"][0]["root_uri"] = sources.as_uri()
    raw["storage"]["publication"]["root_uri"] = (tmp_path / "publication").as_uri()
    bootstrap = RuntimeBootstrapCompiler({}, deployment=DeploymentProfile.from_dict(raw)).compile(
        "run-local-scratch", generate=False
    )
    assert bootstrap.context.layout.root == tmp_path / "shared"
    assert bootstrap.executor.driver_scratch_root == (
        tmp_path / "local/runs/run-local-scratch/scratch"
    )
    assert bootstrap.executor.oom_flow_controller.path.is_relative_to(tmp_path / "shared")


def test_bootstrap_binds_storage_template_from_recipe_dataset_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        AliyunOss2Transport,
        "from_credentials",
        classmethod(lambda cls, **kwargs: FakeOssTransport()),
    )
    deployment = DeploymentProfile(
        storage=StorageProfile.from_dict(
            {
                "stores": {
                    "datasets": {
                        "provider": "aliyun_oss",
                        "credential_profile": "oss-reader",
                        "options": {
                            "endpoint": "https://oss.example.invalid",
                            "conditional_replace": True,
                            "multipart_checkpoint_root": str(tmp_path / "oss-checkpoints"),
                            "write_prefix_mode": "dataset_relative",
                            "write_prefixes": ["meta/roboflywheel/governance"],
                        },
                    }
                },
                "datasets": [
                    {"publish_root_uri": "oss://artifact-bucket/application-dataset/governance"}
                ],
            }
        )
    )

    bootstrap = RuntimeBootstrapCompiler(
        {"EC_RUN_DIR": str(tmp_path / "workspace")},
        deployment=deployment,
        credentials=MappingCredentialResolver(
            {
                "oss-reader": {
                    "access_key_id": "test-id",
                    "access_key_secret": "test-secret",
                }
            }
        ),
        dataset_input_uris=["oss://artifact-bucket/application-dataset"],
        cluster_client=object(),  # type: ignore[arg-type]
        executor=object(),  # type: ignore[arg-type]
    ).compile("run-1", generate=False)

    assert bootstrap.stores is not None
    assert bootstrap.stores.profile is not None
    assert bootstrap.stores.profile.stores["datasets"].root_uri == (
        "oss://artifact-bucket/application-dataset"
    )
    assert bootstrap.stores.profile.datasets[0].source_root_uri == (
        "oss://artifact-bucket/application-dataset"
    )
    assert bootstrap.stores.profile.datasets[0].publish_root_uri == (
        "oss://artifact-bucket/application-dataset/governance"
    )
    assert bootstrap.storage_plan is not None
    assert bootstrap.storage_plan.stores["datasets"].root_uri == (
        "oss://artifact-bucket/application-dataset"
    )


def test_bootstrap_reuses_caller_output_router(tmp_path: Path) -> None:
    stores = StoreSet({})
    router = OutputRouter(stores)

    bootstrap = RuntimeBootstrapCompiler(
        {"EC_RUN_DIR": str(tmp_path / "workspace")},
        stores=stores,
        output_router=router,
        cluster_client=object(),  # type: ignore[arg-type]
        executor=object(),  # type: ignore[arg-type]
    ).compile("run-1", generate=False)

    assert bootstrap.stores is stores
    assert bootstrap.output_router is router
    assert bootstrap.storage_plan is not None
    assert bootstrap.storage_plan.source == "caller"


def test_bootstrap_rejects_storage_override_without_deployment(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="storage overrides require deployment.storage"):
        RuntimeBootstrapCompiler(
            {"EC_RUN_DIR": str(tmp_path)},
            publication_mode=PublicationMode.UNIFIED,
            cluster_client=object(),  # type: ignore[arg-type]
            executor=object(),  # type: ignore[arg-type]
        ).compile("run-1", generate=False)


def test_bootstrap_enriches_bound_context_without_rebinding(tmp_path: Path) -> None:
    base_context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "workspace")})
        .compile()
        .bind("run-1", generate=False)
    )

    enriched = RuntimeBootstrapCompiler(
        runtime_context=base_context,
        deployment=_deployment(tmp_path),
    ).compile("run-1", generate=True)

    assert enriched.context.plan is base_context.plan
    assert enriched.context.layout is base_context.layout
    assert enriched.context.run_id_source is base_context.run_id_source
    assert enriched.stores is not None
    assert enriched.storage_plan is not None
    assert enriched.output_router is not None
    assert enriched.cluster_client is not None
    assert enriched.executor is not None


def test_bootstrap_places_task_ownership_on_driver_local_root(tmp_path: Path) -> None:
    base = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "shared")}).compile()
    plan = replace(base, driver_work_root=tmp_path / "head-local")
    context = plan.bind("run-1", generate=False)

    bootstrap = RuntimeBootstrapCompiler(
        runtime_context=context,
        deployment=_deployment(tmp_path),
    ).compile("run-1", generate=False)

    assert bootstrap.executor.driver_scratch_root == (
        tmp_path / "head-local" / "runs" / "run-1" / "scratch"
    )


def test_bootstrap_reuses_bound_live_resources_without_deployment(tmp_path: Path) -> None:
    stores = StoreSet({})
    cluster = object()
    executor = object()
    bound = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "workspace")})
        .compile()
        .bind("run-1", generate=False)
    )
    prepared = RuntimeBootstrapCompiler(
        runtime_context=bound,
        stores=stores,
        cluster_client=cluster,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
    ).compile("run-1", generate=False)
    reused = RuntimeBootstrapCompiler(runtime_bootstrap=prepared).compile("run-1", generate=False)

    assert reused.stores is stores
    assert reused.storage_plan is prepared.storage_plan
    assert reused.output_router is prepared.output_router
    assert reused.cluster_client is cluster
    assert reused.executor is executor


def test_bootstrap_rejects_bound_context_run_id_mismatch(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path / "workspace")})
        .compile()
        .bind("run-1", generate=False)
    )

    with pytest.raises(
        ConfigurationError, match="runtime_context run_id differs from requested run_id"
    ):
        RuntimeBootstrapCompiler(runtime_context=context).compile("run-2", generate=False)
