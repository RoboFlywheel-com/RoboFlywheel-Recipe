from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from recipe.common.core.errors import ConfigurationError
from recipe.common.storage import (
    OutputRouter,
    PosixArtifactStore,
    ResolvedDatasetOutputs,
    ResolvedOutputPlan,
    StoragePlan,
    StorageProfile,
    StorageScope,
    StoreSet,
)
from recipe.govern.runtime import EffectiveValueSource, RuntimeContextCompiler, RuntimeOverrides


def test_compiler_applies_override_precedence_and_tracks_sources(tmp_path: Path) -> None:
    environment_root = tmp_path / "environment"
    override_root = tmp_path / "override"
    checkpoint_root = tmp_path / "checkpoint"

    plan = RuntimeContextCompiler(
        {
            "EC_RUN_DIR": str(environment_root),
            "EC_CHECKPOINT_DIR": str(checkpoint_root),
            "EC_JOB_ID": "job-1",
            "EC_STATUS_REFRESH_SECONDS": "2.5",
        },
        overrides=RuntimeOverrides(run_root=override_root),
    ).compile()

    assert plan.run_root == override_root.resolve()
    assert plan.checkpoint.path == checkpoint_root.resolve()
    assert plan.configured_run_id == "job-1"
    assert plan.status_refresh_seconds == 2.5
    assert plan.plan_store is not None
    assert plan.plan_store.path == override_root.resolve() / "plans"
    assert plan.plan_store.scope.value == "node_local"
    assert plan.plan_store.plan_memory_budget_bytes == 1
    assert plan.value_sources["run_root"].source == "override"
    assert plan.value_sources["checkpoint.path"].source == "environment"
    assert plan.value_sources["run_root"] == EffectiveValueSource(
        owner="runtime.compiler",
        source="override",
        overridden=True,
    )
    assert isinstance(plan.value_sources, MappingProxyType)


def test_compiler_tracks_every_runtime_checkpoint_and_evidence_value(tmp_path: Path) -> None:
    plan = RuntimeContextCompiler(
        {
            "EC_RUN_DIR": str(tmp_path),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoint"),
            "EC_EVIDENCE_ENABLED": "0",
            "EC_EVIDENCE_SAMPLE_SECONDS": "1.5",
        }
    ).compile()

    assert plan.status_refresh_seconds == 15.0

    expected_fields = {
        "run_root",
        "run_root_configured",
        "configured_run_id",
        "run_id",
        "status_refresh_seconds",
        "plan_store.scope",
        "plan_store.path",
        "driver_work_root",
        "planning_scratch_root",
        "plan_store.plan_memory_budget_bytes",
        "plan_store.schema_version",
        "plan_store.contract_digest",
        "checkpoint.path",
        "checkpoint.lmdb_map_size_bytes",
        "evidence.enabled",
        "evidence.sample_interval_seconds",
        "evidence.post_event_window_seconds",
        "evidence.ring_slots",
        "evidence.slot_bytes",
        "evidence.max_incidents",
        "evidence.max_episode_samples",
        "metrics.enabled",
        "metrics.prometheus.bind_host",
        "metrics.prometheus.port",
        "metrics.prometheus.terminal_ttl_seconds",
        "metrics.prometheus.max_terminal_runs",
        "multipass_state.local_root",
        "multipass_state.nas_root",
        "multipass_state.local_max_bytes",
        "multipass_state.reserve_free_bytes",
        "multipass_state.read_batch_rows",
    }
    assert set(plan.value_sources) == expected_fields
    assert plan.value_sources["evidence.enabled"].source == "environment"
    assert plan.value_sources["evidence.ring_slots"].source == "default"


def test_bound_run_id_source_records_caller_override(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_JOB_ID": "environment-run"}, default_root=tmp_path)
        .compile()
        .bind("caller-run", generate=False)
    )

    assert context.run_id == "caller-run"
    assert context.value_sources["run_id"] == EffectiveValueSource(
        owner="runtime.compiler",
        source="caller",
        overridden=True,
    )


def test_layout_keeps_logical_run_key_stable_across_physical_roots(tmp_path: Path) -> None:
    first = (
        RuntimeContextCompiler({}, default_root=tmp_path / "source")
        .compile()
        .bind("run-1", generate=False)
    )
    second = (
        RuntimeContextCompiler({}, default_root=tmp_path / "docker")
        .compile()
        .bind("run-1", generate=False)
    )

    assert first.layout.relative_run_key == second.layout.relative_run_key
    assert first.layout.directory != second.layout.directory
    assert first.layout.artifacts_directory.relative_to(first.plan.run_root).as_posix() == (
        "runs/run-1/artifacts"
    )


def test_context_persists_secret_free_effective_plan(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path), "EC_JOB_ID": "job-1"})
        .compile()
        .bind(None, generate=False)
    )

    target = context.persist_effective_plan()
    payload = json.loads(target.read_text(encoding="utf-8"))

    assert target == context.layout.effective_plan_file
    assert payload["run_id"] == "job-1"
    assert payload["relative_run_key"] == "runs/job-1"
    assert payload["plan"]["value_sources"]["run_root"]["source"] == "environment"
    assert payload["plan"]["plan_store"]["scope"] == "node_local"
    assert payload["plan"]["plan_store"]["path"] == str(tmp_path / "plans")
    assert payload["plan"]["plan_store"]["plan_memory_budget_bytes"] == 1
    assert len(payload["plan"]["plan_store"]["contract_digest"]) == 64
    assert payload["effective_value_sources"]["run_id"]["source"] == "environment"
    assert "sources" not in payload["plan"]
    assert "input_name" not in payload["effective_value_sources"]["run_id"]


def test_effective_plan_write_is_atomic_and_idempotent(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path), "EC_JOB_ID": "job-1"})
        .compile()
        .bind(None, generate=False)
    )
    storage_plan = StoragePlan(
        stores={},
        profile=None,
        profile_fingerprint=None,
        source="default",
    )
    output_plan = ResolvedOutputPlan(
        datasets=(
            ResolvedDatasetOutputs(
                dataset_uri="file:///datasets/example",
                targets={},
                cache=None,
            ),
        )
    )

    target = context.persist_effective_plan(
        storage_plan=storage_plan,
        output_plan=output_plan,
    )
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["storage_plan"]["source"] == "default"
    assert payload["resolved_output_plan"]["datasets"][0]["dataset_uri"] == (
        "file:///datasets/example"
    )
    assert (
        context.persist_effective_plan(
            storage_plan=storage_plan,
            output_plan=output_plan,
        )
        == target
    )
    assert not tuple(target.parent.glob(f".{target.name}.*.tmp"))


def test_effective_plan_drift_reports_changed_fields(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path), "EC_JOB_ID": "job-1"})
        .compile()
        .bind(None, generate=False)
    )
    first = StoragePlan(stores={}, profile=None, profile_fingerprint=None, source="default")
    changed = StoragePlan(stores={}, profile=None, profile_fingerprint=None, source="deployment")

    target = context.persist_effective_plan(storage_plan=first)
    assert context.persist_effective_plan(storage_plan=first) == target
    with pytest.raises(
        ConfigurationError,
        match=r"storage_plan\.source: existing=\"default\", requested=\"deployment\"",
    ):
        context.persist_effective_plan(storage_plan=changed)


@pytest.mark.parametrize("legacy_layout", ["shared_run_root", "dataset_basename"])
def test_legacy_shared_dataset_root_requires_new_run_id(tmp_path: Path, legacy_layout: str) -> None:
    source = tmp_path / "source"
    publication = tmp_path / "publication"
    dataset = source / "dataset"
    dataset.mkdir(parents=True)
    publication.mkdir()
    profile = StorageProfile.from_dict(
        {
            "stores": {
                "source": {
                    "provider": "posix",
                    "root_uri": source.as_uri(),
                    "scope": "cluster_shared",
                },
                "publication": {
                    "provider": "posix",
                    "root_uri": publication.as_uri(),
                    "scope": "cluster_shared",
                },
            },
            "datasets": [{"source_root_uri": source.as_uri()}],
            "publication": {"mode": "unified", "store": "publication"},
        }
    )
    stores = StoreSet(
        {
            "source": PosixArtifactStore(source, scope=StorageScope.CLUSTER_SHARED),
            "publication": PosixArtifactStore(publication, scope=StorageScope.CLUSTER_SHARED),
        },
        profile=profile,
    )
    output_plan = OutputRouter(stores).compile_for_datasets(
        (dataset.as_uri(),), include_dataset=True, run_id="job-1"
    )
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path), "EC_JOB_ID": "job-1"})
        .compile()
        .bind(None, generate=False)
    )
    target = context.persist_effective_plan(output_plan=output_plan)
    old_payload = json.loads(target.read_text(encoding="utf-8"))
    for resolved in old_payload["resolved_output_plan"]["datasets"][0]["targets"].values():
        if legacy_layout == "shared_run_root":
            resolved["root_uri"] = resolved["root_uri"].removesuffix("/job-1")
        else:
            resolved["root_uri"] = (publication / "datasets/dataset/job-1").as_uri()
    target.write_text(json.dumps(old_payload), encoding="utf-8")
    frozen_bytes = target.read_bytes()

    with pytest.raises(ConfigurationError, match="resolved_output_plan"):
        context.persist_effective_plan(output_plan=output_plan)
    assert target.read_bytes() == frozen_bytes


def test_old_effective_plan_is_rejected_without_rewriting(tmp_path: Path) -> None:
    context = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)}).compile().bind("old", generate=False)
    )
    target = context.persist_effective_plan()
    payload = json.loads(target.read_text())
    payload.pop("contract_versions")
    original = json.dumps(payload)
    target.write_text(original)
    with pytest.raises(ConfigurationError, match="old Run"):
        context.persist_effective_plan()
    assert target.read_text() == original


def test_generated_run_id_resumes_with_explicit_run_id(tmp_path: Path) -> None:
    generated = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)}).compile().bind(None, generate=True)
    )
    target = generated.persist_effective_plan()
    assert (
        json.loads(target.read_text(encoding="utf-8"))["effective_value_sources"]["run_id"][
            "source"
        ]
        == "generated"
    )

    resumed = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)})
        .compile()
        .bind(generated.run_id, generate=True)
    )
    assert resumed.persist_effective_plan() == target

    other = (
        RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)}).compile().bind("other", generate=True)
    )
    assert other.layout.effective_plan_file != target


def test_compiler_rejects_invalid_environment_at_boundary(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="EC_STATUS_REFRESH_SECONDS"):
        RuntimeContextCompiler(
            {"EC_RUN_DIR": str(tmp_path), "EC_STATUS_REFRESH_SECONDS": "nan"}
        ).compile()


def test_multipass_schedule_is_attempt_policy_not_committed_identity(tmp_path: Path) -> None:
    from dataclasses import replace

    plan = RuntimeContextCompiler({"EC_RUN_DIR": str(tmp_path)}).compile()
    first = plan.bind("schedule-resume", generate=False)
    target = first.persist_effective_plan()
    original = target.read_bytes()
    resumed = replace(plan, multipass_schedule="all_pass1").bind("schedule-resume", generate=False)
    assert resumed.persist_effective_plan() == target
    assert target.read_bytes() == original
    assert resumed.plan.multipass_schedule == "all_pass1"
