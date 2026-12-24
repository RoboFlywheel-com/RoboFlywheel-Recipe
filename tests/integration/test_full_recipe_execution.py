"""Real two-Dataset full Recipe finalization and Receipt recovery."""

from __future__ import annotations

import json
import socket
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pytest
import yaml  # type: ignore[import-untyped]
from tests.collection_fixtures import (
    load_deployment_fixture,
    load_full_recipe_fixture,
    load_test_collection,
)
from tests.lerobot_test_data import write_lerobot_dataset
from tests.storage_fakes import FakeOssTransport

from recipe import run
from recipe.common.observability.metrics.prometheus import PrometheusMetricController
from recipe.common.storage import (
    OssArtifactStore,
    StorageProviderRegistry,
    create_default_storage_registry,
)
from recipe.common.storage.sources import ArtifactStoreDatasetSource
from recipe.deployment import load_deployment_profile
from recipe.execution import run_recipe
from recipe.execution_bootstrap import compile_execution_bootstrap
from recipe.govern.driver import GovernExecutionDriver
from recipe.govern.governance import AnnotationFormat, AnnotationPublisher
from recipe.govern.observability.observer import RunStatusObserver
from recipe.govern.pipeline.result_handoff import ResultHandoff
from recipe.govern.runner import run_govern_pipeline
from recipe.govern.spec import GovernSpec
from recipe.govern.stages.writers import GovernanceFinalizationSession
from recipe.loader import load_recipe

pytest.importorskip("ray")
pytestmark = [pytest.mark.ray, pytest.mark.usefixtures("example_stage_registry")]


def test_runner_releases_prometheus_port_between_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    document = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    document["paths"]["local_root"] = str(tmp_path / "workspace")
    document["runtime"]["metrics"] = {"enabled": True, "port": port}
    document["runtime"]["evidence"]["enabled"] = False
    document["paths"]["worker_root"] = str(Path(str(tmp_path / "cache")).parent)
    for name in ("publication",):
        document["storage"][name]["root_uri"] = (tmp_path / name).as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(document))
    recipe = load_recipe(str(load_full_recipe_fixture()))
    bootstrap = compile_execution_bootstrap(recipe, deployment_path)
    original_start = PrometheusMetricController.start
    starts = []

    def record_start(controller):
        started = original_start(controller)
        starts.append(started)
        return started

    monkeypatch.setattr(PrometheusMetricController, "start", record_start)
    counts = {}
    try:
        for module, leaf in recipe.govern:
            profile = bootstrap.deployment_for_govern(module, recipe)
            result = run_govern_pipeline(
                leaf,
                runtime_plan=profile.runtime.to_runtime_plan(),
                stores=bootstrap.stores[module],
                governance_scratch_root=tmp_path / module / "governance-scratch",
                annotation_scratch_root=tmp_path / module / "annotation-scratch",
                run_id=f"runner-port.{module}",
            )
            counts[module] = result.total_episodes
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
    finally:
        bootstrap.close()
    assert starts == [True, True]
    assert counts == {"pusht": 206, "sample": 2}
    (tmp_path / "runner-port.json").write_text(
        json.dumps({"starts": starts, "episodes": counts, "port_released": True}, indent=2)
    )


@pytest.mark.parametrize("injected_failures", [0, 1])
def test_full_recipe_retries_parquet_publication_and_recomputes_new_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected_failures: int
) -> None:
    source = Path(str(load_deployment_fixture()))
    deployment = load_deployment_profile(source).to_dict()
    deployment["paths"]["local_root"] = str(tmp_path / "workspace")
    deployment["paths"]["worker_root"] = str(Path(str(tmp_path / "cache")).parent)
    stores = {
        "publication": deployment["storage"]["publication"],
        "datasets": deployment["storage"]["sources"][0],
    }
    dataset_root = load_test_collection().as_uri()
    stores["datasets"]["root_uri"] = dataset_root
    stores["publication"]["root_uri"] = (tmp_path / "publication").as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")

    original_replace = AnnotationPublisher._replace
    failed_attempts = 0

    def fail_first_parquet(*args: object, **kwargs: object) -> object:
        nonlocal failed_attempts
        if (
            kwargs.get("storage_format") is AnnotationFormat.PARQUET
            and failed_attempts < injected_failures
        ):
            failed_attempts += 1
            raise RuntimeError("injected Parquet publication failure")
        return original_replace(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(AnnotationPublisher, "_replace", staticmethod(fail_first_parquet))
    recipe = yaml.safe_load(Path(str(load_full_recipe_fixture())).read_text(encoding="utf-8"))
    recipe.pop("mixes")
    for leaf in recipe["govern"].values():
        leaf["reader"]["paths"] = [
            str((load_test_collection() / Path(value).name).resolve())
            for value in leaf["reader"]["paths"]
        ]
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    first = run(recipe_path, deployment_path, execution_id="repair")
    assert failed_attempts == injected_failures
    assert first.status == ("failed" if injected_failures else "executed")
    assert first.modules["govern.sample"] == "executed"
    receipt_root = tmp_path / "publication" / "receipts" / "govern"
    assert not (receipt_root / "compute").exists()
    second = run(recipe_path, deployment_path, execution_id="reuse")
    assert second.status == "executed"
    assert set(second.modules.values()) == {"executed"}
    assert second.summary is not None
    episodes = second.summary["episodes"]
    assert episodes["total"] == 208
    assert episodes["succeeded"] + episodes["failed"] == 208
    assert second.summary["counted_governs"] == 2
    assert second.summary["counts_complete"] is True
    assert second.summary["timed_governs"] == 2
    governs = second.summary["govern"]
    assert sorted(item["episodes"]["total"] for item in governs.values()) == [2, 206]
    assert all(item["timing"]["complete"] for item in governs.values())
    assert all(item["timing"]["stages"] for item in governs.values())
    receipts = [
        json.loads((receipt_root / f"{digest}.json").read_text(encoding="utf-8"))
        for digest in second.receipts.values()
    ]
    assert sorted(item["coverage"] for item in receipts) == [2, 206]
    assert all(len(item["catalogs"]) == 1 for item in receipts)
    assert all(item["annotations"][0]["jsonl_status"] == "not_requested" for item in receipts)
    for receipt in receipts:
        assert Counter(ref["kind"] for ref in receipt["artifacts"]) == {
            "governance-catalog-shard": 1,
            "governance-catalog-manifest": 1,
            "annotation": 1,
            "governance_sidecar": 1,
            "training": 2,
        }

    assert second.receipts != first.receipts


def test_full_recipe_fake_oss_is_execution_scoped(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_lerobot_dataset(source, episode_count=1)
    fake = FakeOssTransport()
    for path in source.rglob("*"):
        if path.is_file():
            fake.put_bytes(
                bucket="bucket",
                key=f"root/dataset/{path.relative_to(source).as_posix()}",
                payload=path.read_bytes(),
                metadata={},
                forbid_overwrite=True,
                expected_etag=None,
            )

    deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    deployment["paths"]["local_root"] = str(tmp_path / "workspace")
    deployment["paths"]["worker_root"] = str(Path(str(tmp_path / "cache")).parent)
    deployment["storage"]["cache"]["mode"] = "reusable"
    stores = {
        "publication": deployment["storage"]["publication"],
        "datasets": deployment["storage"]["sources"][0],
    }
    deployment["storage"]["sources"] = [
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://bucket/root",
            "options": {"endpoint": "https://oss.example.invalid"},
        }
    ]
    for name in ("publication",):
        stores[name]["root_uri"] = (tmp_path / name).as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    recipe = {
        "recipe": {"name": "fake_oss", "schema_version": "1.0"},
        "govern": {
            "one": {
                "reader": {"type": "lerobot", "paths": ["oss://bucket/root/dataset"]},
                "pipeline": [
                    {
                        "example_tag": {"tag": "reviewed"},
                        "outputs": {"tags": [{"key": "reviewed", "catalog_visible": True}]},
                    }
                ],
                "writer": {"type": "governance_sidecar", "catalog": {"enabled": True}},
            }
        },
    }
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(defaults.require("posix"))
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda _profile: None,
            validate_credential_strategy=lambda _profile, _credentials: None,
            build_source=lambda profile, _credentials, _budget: ArtifactStoreDatasetSource(
                OssArtifactStore(
                    profile.root_uri or "oss://bucket/root", transport=fake, write_prefixes=()
                ),
                owned=True,
            ),
            build=lambda profile, _credentials, _budget: OssArtifactStore(
                profile.root_uri or "oss://bucket/root", transport=fake, write_prefixes=()
            ),
        )
    )
    registry.freeze()

    first = run_recipe(
        recipe_path, deployment_path, execution_id="first", storage_registry=registry
    )
    assert first.status == "executed"
    assert first.modules == {"govern.one": "executed"}
    resumed = run_recipe(
        recipe_path, deployment_path, execution_id="first", storage_registry=registry
    )
    assert resumed.receipts == first.receipts
    second = run_recipe(
        recipe_path, deployment_path, execution_id="second", storage_registry=registry
    )
    assert second.status == "executed"
    assert second.modules == {"govern.one": "executed"}
    assert second.receipts != first.receipts


@pytest.mark.parametrize(
    "interruption", ("before_finalization", "after_private_run", "after_first_dataset")
)
def test_same_execution_resumes_with_run_scoped_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interruption: str
) -> None:
    fake = FakeOssTransport()
    names = ("first", "second")
    for name in names:
        source = tmp_path / "source" / name
        write_lerobot_dataset(source, episode_count=1)
        for path in source.rglob("*"):
            if path.is_file():
                fake.put_bytes(
                    bucket="bucket",
                    key=f"root/{name}/{path.relative_to(source).as_posix()}",
                    payload=path.read_bytes(),
                    metadata={},
                    forbid_overwrite=True,
                    expected_etag=None,
                )
    source_count = len(fake.objects)

    deployment = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    workspace = tmp_path / "workspace"
    deployment["paths"]["local_root"] = str(workspace)
    deployment["paths"]["worker_root"] = str(workspace / "workers")
    cache_root = workspace / "workers/cache"
    for name in names:
        relative = "data/chunk-000/episode_000000.parquet"
        payload = (tmp_path / "source" / name / relative).read_bytes()
        cached = cache_root / quote(f"oss://bucket/root/{name}", safe="") / relative
        cached.parent.mkdir(parents=True)
        cached.write_bytes(payload)
        cached.with_name(f"{cached.name}.complete.json").write_text(
            json.dumps(
                {
                    "schema_version": "4",
                    "relative_key": relative,
                    "size_bytes": len(payload),
                    "source_identity": "existing-real-parquet-fixture",
                }
            )
        )
    deployment["storage"]["cache"].update(
        {
            "mode": "run_scoped" if interruption == "after_first_dataset" else "reusable",
        }
    )
    stores = {
        "publication": deployment["storage"]["publication"],
        "datasets": deployment["storage"]["sources"][0],
    }
    deployment["storage"]["sources"] = [
        {
            "provider": "aliyun_oss",
            "root_uri": "oss://bucket/root",
            "options": {"endpoint": "https://oss.example.invalid"},
        }
    ]
    for name in ("publication",):
        stores[name]["root_uri"] = (workspace / name).as_uri()
    deployment_path = tmp_path / "deployment.yaml"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")

    recipe = yaml.safe_load(Path(str(load_full_recipe_fixture())).read_text(encoding="utf-8"))
    # Exercise governance/cache recovery, independently of DROID training fields and media.
    recipe.pop("mixes", None)
    recipe.pop("training", None)
    recipe["govern"] = {"hundred_columns": recipe["govern"]["pusht"]}
    recipe["govern"]["hundred_columns"]["pipeline"] = recipe["govern"]["hundred_columns"][
        "pipeline"
    ][:2]
    recipe["govern"]["hundred_columns"].pop("materialization", None)
    recipe["govern"]["hundred_columns"]["reader"]["paths"] = [
        f"oss://bucket/root/{name}" for name in names
    ]
    # Materialize the lazy Parquet payload so this exercises deletion, not just metadata cleanup.
    recipe["govern"]["hundred_columns"]["pipeline"].insert(0, {"example_parquet": {}})
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    defaults = create_default_storage_registry()
    registry = StorageProviderRegistry()
    registry.register(defaults.require("posix"))
    registry.register(
        replace(
            defaults.require("aliyun_oss"),
            validate_profile=lambda _profile: None,
            validate_credential_strategy=lambda _profile, _credentials: None,
            build_source=lambda profile, _credentials, _budget: ArtifactStoreDatasetSource(
                OssArtifactStore(
                    profile.root_uri or "oss://bucket/root", transport=fake, write_prefixes=()
                ),
                owned=True,
            ),
            build=lambda profile, _credentials, _budget: OssArtifactStore(
                profile.root_uri or "oss://bucket/root", transport=fake, write_prefixes=()
            ),
        )
    )
    registry.freeze()

    if interruption == "after_private_run":
        real_execute = GovernExecutionDriver.execute

        def fail_after_private_run(
            self: GovernExecutionDriver, module_address: str, leaf: GovernSpec, run_id: str
        ) -> None:
            self.adapter.run(self.adapter.prepare(module_address, leaf, run_id))
            raise RuntimeError("interrupt after private Run finalization")

        monkeypatch.setattr(GovernExecutionDriver, "execute", fail_after_private_run)
    elif interruption == "after_first_dataset":
        from recipe.executor.ray_data.cache_deletion import CacheDeletionCoordinator

        real_submit = CacheDeletionCoordinator.offer_task

        def fail_cache_dispatch(self: CacheDeletionCoordinator, *_args: object) -> None:
            self.record_error("interrupt first attempt cache dispatch")

        monkeypatch.setattr(CacheDeletionCoordinator, "offer_task", fail_cache_dispatch)
        real_poll = GovernanceFinalizationSession.poll_dataset_publication

        def fail_after_first_dataset(
            self: GovernanceFinalizationSession, dataset_id_or_uri: str
        ) -> bool:
            published = real_poll(self, dataset_id_or_uri)
            if published:
                raise RuntimeError("interrupt after first Dataset commit")
            return False

        monkeypatch.setattr(
            GovernanceFinalizationSession, "poll_dataset_publication", fail_after_first_dataset
        )
    else:
        real_finish = GovernanceFinalizationSession.finish

        def fail_before_finalization(self: GovernanceFinalizationSession) -> None:
            raise RuntimeError("interrupt before private Run finalization")

        monkeypatch.setattr(GovernanceFinalizationSession, "finish", fail_before_finalization)
    first = run_recipe(
        recipe_path, deployment_path, execution_id="recover-cache", storage_registry=registry
    )
    assert first.status == "failed"
    assert all(
        (cache_root / quote(f"oss://bucket/root/{name}", safe="")).exists() for name in names
    )
    committed_episodes = 2
    if interruption == "after_first_dataset":
        from recipe.govern.checkpoint.result_shards import iter_result_shards_from_copy

        # Publication is nonblocking: other Tasks may commit before the injected failure.
        # The stopped Run's durable records, rather than publication timing, define recovery.
        committed_episodes = sum(
            coverage.episode_count
            for shard in iter_result_shards_from_copy(
                workspace / "checkpoints/recover-cache.hundred_columns/checkpoint.mdb"
            )
            for coverage in shard.coverage
        )
        assert 1 <= committed_episodes <= 2

    if interruption == "after_private_run":
        monkeypatch.setattr(GovernExecutionDriver, "execute", real_execute)
    elif interruption == "after_first_dataset":
        monkeypatch.setattr(GovernanceFinalizationSession, "poll_dataset_publication", real_poll)
        monkeypatch.setattr(CacheDeletionCoordinator, "offer_task", real_submit)
        assert len(tuple(cache_root.glob("*/data/**/*.parquet"))) == 2
    else:
        monkeypatch.setattr(GovernanceFinalizationSession, "finish", real_finish)
    deployment["storage"]["cache"]["mode"] = "run_scoped"
    deployment_path.write_text(yaml.safe_dump(deployment), encoding="utf-8")
    resumed = run_recipe(
        recipe_path, deployment_path, execution_id="recover-cache", storage_registry=registry
    )

    assert resumed.status == "executed"
    run = workspace / "runs/recover-cache.hundred_columns"
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    cleanup = json.loads((run / "cache-cleanup.json").read_text(encoding="utf-8"))
    assert status["progress"]["restored_episodes"] == committed_episodes
    assert status["progress"]["processed_episodes"] == 2 - committed_episodes
    if interruption in {"after_first_dataset", "before_finalization"}:
        deletion = json.loads((run / "cache-runtime-deletion.json").read_text(encoding="utf-8"))
        assert deletion["replay_skipped"] is False
        assert deletion["dispatched_tasks"] == 2
        assert deletion["completed_tasks"] == 2
        assert deletion["deleted_files"] == 4
        assert all(item["stop_confirmed"] for item in deletion["actors"])
        assert cleanup["status"] == "pending"
        assert all(
            not tuple(
                (cache_root / quote(f"oss://bucket/root/{name}", safe="")).glob("data/**/*.parquet")
            )
            for name in names
        )
        assert len(deletion["residual_ranges"]) == 2
    else:
        assert cleanup["status"] == "pending"
        assert all(
            (cache_root / quote(f"oss://bucket/root/{name}", safe="")).exists() for name in names
        )
    assert len(fake.objects) == source_count
    assert yaml.safe_load((run / "deployment.yaml").read_text())["storage"]["cache"]["mode"] == (
        "run_scoped" if interruption == "after_first_dataset" else "reusable"
    )
    current_deployment = run / "deployment-current.yaml"
    if interruption == "after_first_dataset":
        assert not current_deployment.exists()
    else:
        assert yaml.safe_load(current_deployment.read_text())["storage"]["cache"]["mode"] == (
            "run_scoped"
        )


def test_cpu_change_and_removal_resume_committed_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pyarrow.parquet as pq

    recipe = Path(str(load_full_recipe_fixture()))
    document = load_deployment_profile(str(load_deployment_fixture())).to_dict()
    document["paths"]["local_root"] = str(tmp_path / "workspace")
    document["runtime"]["metrics"] = {"enabled": False}
    document["runtime"]["evidence"]["enabled"] = False
    document["paths"]["worker_root"] = str(Path(str(tmp_path / "cache")).parent)
    for name in ("publication",):
        document["storage"][name]["root_uri"] = (tmp_path / name).as_uri()
    document["execution"]["stage_overrides"] = {
        f"govern.{module}/{stage}": {"cpus": cpus}
        for module, derivation_cpus in (("pusht", 4), ("sample", 2))
        for stage, cpus in (
            ("lerobot_v21.read", 2),
            ("pipeline.example_derivation", derivation_cpus),
            ("pipeline.example_tag", 0.5),
            ("governance_writer", 1),
        )
    }
    deployment = tmp_path / "deployment.yaml"
    run_root = tmp_path / "workspace/runs/cpu-resume.pusht"
    selectors = document["execution"]["stage_overrides"]
    original_prepare = ResultHandoff.prepare
    original_record = RunStatusObserver.record_resume_accounting
    committed = threading.Event()
    records = []
    reports = []
    accepted_tasks: dict[str, list[str]] = {"split": [], "changed": []}

    def record_committed(self, accounting, **kwargs):
        original_record(self, accounting, **kwargs)
        if (
            self.run_id == "cpu-resume.pusht"
            and kwargs.get("stage_name") == "checkpoint.task"
            and accounting.processed_episodes > 0
        ):
            committed.set()

    for phase, cpu in (("split", 4), ("changed", 2), ("default", 1)):
        if phase == "changed":
            selectors["govern.pusht/pipeline.example_derivation"]["cpus"] = cpu
        elif phase == "default":
            selectors.clear()
        deployment.write_text(yaml.safe_dump(document))
        if phase != "default":
            committed.clear()
            received_count = 0

            def interrupt_after_commit(self, item, *, current_phase=phase):
                nonlocal received_count
                if self.run_id == "cpu-resume.pusht":
                    received_count += 1
                    if received_count == 2:
                        assert committed.wait(timeout=20), "First shard was not durably accounted"
                        raise RuntimeError("CPU resume test: injected interruption")
                prepared = original_prepare(self, item)
                if self.run_id == "cpu-resume.pusht":
                    accepted_tasks[current_phase].append(item.task_id)
                return prepared

            with monkeypatch.context() as injected:
                injected.setattr(RunStatusObserver, "record_resume_accounting", record_committed)
                injected.setattr(ResultHandoff, "prepare", interrupt_after_commit)
                result = run(
                    recipe,
                    deployment,
                    execution_id="cpu-resume",
                    modules=("govern.pusht", "govern.sample"),
                )
            assert result.modules["govern.pusht"] == "failed"
            assert result.modules["govern.sample"] == "executed"
        else:
            result = run(
                recipe,
                deployment,
                execution_id="cpu-resume",
                modules=("govern.pusht", "govern.sample"),
            )
            assert result.status == "executed"
        status = json.loads((run_root / "status.json").read_text())
        report = json.loads((run_root / "stage-resources.json").read_text())
        records.append({"phase": phase, "progress": status["progress"]})
        reports.append({row["stage_address"]: row for row in report["stages"]})
        (tmp_path / f"{phase}-status.json").write_text(json.dumps(status, indent=2))
        (tmp_path / f"{phase}-resources.json").write_text(json.dumps(report, indent=2))
        left = reports[-1]["govern.pusht/pipeline.0.example_derivation"]
        right = reports[-1]["govern.pusht/pipeline.1.example_tag"]
        assert left["effective_cpus"] == cpu
        # Derivation's frozen barrier must survive CPU changes and removal.
        assert left["physical_group"] != right["physical_group"]

    split, changed, final = (record["progress"] for record in records)
    assert 0 < split["processed_episodes"] < 206
    # Durable Tasks are skipped before Dataset finalization replays their shards.
    # An interrupted attempt need not have ingested its restored rows into status.
    assert 0 <= changed["restored_episodes"] <= split["processed_episodes"]
    assert accepted_tasks["split"] and accepted_tasks["changed"]
    assert set(accepted_tasks["split"]).isdisjoint(accepted_tasks["changed"])
    assert changed["processed_episodes"] > 0
    assert final["restored_episodes"] == (
        split["processed_episodes"] + changed["processed_episodes"]
    )
    assert final["restored_episodes"] + final["processed_episodes"] == 206
    assert final["unresolved_episodes"] == 0
    assert result.summary["episodes"]["total"] == 208
    (tmp_path / "recovery.json").write_text(json.dumps(records, indent=2))

    baseline = run(
        recipe, deployment, execution_id="cpu-baseline", modules=("govern.pusht", "govern.sample")
    )
    assert baseline.status == "executed"
    comparison = {}
    for module, dataset, count in (
        ("pusht", "lerobot_pusht", 206),
        ("sample", "lerobot_sample_dataset", 2),
    ):
        rows = []
        for execution in ("cpu-resume", "cpu-baseline"):
            path = (
                tmp_path
                / "publication/datasets"
                / quote((load_test_collection() / dataset).resolve().as_uri(), safe="")
                / "meta/roboflywheel/governance"
                / f"{execution}.{module}.parquet"
            )
            data = pq.read_table(path).to_pylist()
            for row in data:
                row.pop("run_id")
            rows.append(sorted(data, key=lambda row: row["episode_uid"]))
        assert len(rows[0]) == count and rows[0] == rows[1]
        comparison[module] = {"rows": count, "business_output_equivalent": True}
    (tmp_path / "business-comparison.json").write_text(json.dumps(comparison, indent=2))
