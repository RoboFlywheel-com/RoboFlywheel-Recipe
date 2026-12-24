# ruff: noqa: E402
"""Exercise helper admission through public single-pass and multi-pass entry points.

Uses two copied repository datasets, a private local Ray server, real operators
and formal output readback. Delays only make helper activity observable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

import lmdb
import pyarrow.parquet as pq
import ray
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.collection_fixtures import (
    load_deployment_fixture,
    load_full_recipe_fixture,
    load_multipass_fixture,
    load_test_collection,
)
from tests.multipass_fixtures import create_executable_multi_pass_registry
from tests.stage_fixtures.example_tag import ExampleTagOperator

from recipe import run
from recipe.common.core import ComponentKind
from recipe.common.storage import (
    StorageFactory,
    bind_storage_profile_dataset_inputs,
    create_default_storage_registry,
)
from recipe.deployment import load_deployment_profile
from recipe.executor.cluster import ClusterClient
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.checkpoint.result_shards import ResultShardFiles, iter_result_shards_from_copy
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec


def before_tag(*, tag, delay_seconds):
    stage = ExampleTagOperator(tag=tag, delay_seconds=delay_seconds)
    stage.name = "helper_before_tag"
    return stage


def runtime_registry():
    registry = create_executable_multi_pass_registry()
    registry.register_declared(ExampleTagOperator)
    registry.register(name="helper_before_tag", kind=ComponentKind.OPERATOR, factory=before_tag)
    return registry


def source_identity():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "recipe").rglob("*.py"))
    }


@ray.remote(num_cpus=0)
def worker_identity():
    from recipe.executor.ray_data import cooperative_tail, executor, run_resources

    return {
        module.__name__: {
            "path": module.__file__,
            "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        }
        for module in (cooperative_tail, executor, run_resources)
    }


def local_path(uri):
    parsed = urlsplit(uri)
    if parsed.scheme not in {"", "file"}:
        raise ValueError(f"this local demo cannot read {uri}")
    return Path(unquote(parsed.path))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def staged_inputs(root):
    paths = []
    for name in ("lerobot_pusht", "lerobot_sample_dataset"):
        target = root / "inputs" / name
        shutil.copytree(load_test_collection() / name, target)
        paths.append(str(target))
    return paths


def deployment_file(root):
    deployment = load_deployment_profile(load_deployment_fixture()).to_dict()
    deployment["paths"]["local_root"] = str(root / "workspace")
    deployment["paths"]["worker_root"] = str(root / "workers")
    deployment["storage"]["sources"][0]["root_uri"] = (root / "inputs").as_uri()
    deployment["storage"]["publication"]["root_uri"] = (root / "publication").as_uri()
    deployment["execution"] = {"max_episodes_per_task": 50}
    path = root / "deployment.yaml"
    path.write_text(yaml.safe_dump(deployment))
    return path


def check_refs(value, verified=None):
    verified = {} if verified is None else verified
    if isinstance(value, dict):
        if {"location", "size_bytes", "sha256"} <= value.keys():
            path = local_path(value["location"]["uri"])
            payload = path.read_bytes()
            assert len(payload) == value["size_bytes"], path
            assert hashlib.sha256(payload).hexdigest() == value["sha256"], path
            verified[str(path)] = value["kind"]
        for item in value.values():
            check_refs(item, verified)
    elif isinstance(value, list):
        for item in value:
            check_refs(item, verified)
    return verified


def check_governance(datasets, expected_records):
    uids, sources, record_count = set(), set(), 0
    for dataset in datasets:
        path = local_path(dataset["artifact_ref"]["location"]["uri"])
        metadata, rows = read_governance_file(path, storage_format=GovernanceFormat.PARQUET)
        assert metadata.row_count == dataset["row_count"]
        orders = [row.source_ref.source_order for row in rows]
        assert orders == sorted(orders) and len(orders) == len(set(orders))
        for row in rows:
            assert row.episode_uid not in uids
            uids.add(row.episode_uid)
            sources.add(row.source_ref.dataset_uri)
            assert row.episode_state.value == "active"
            assert len(row.records) == expected_records, row
            assert all(record.outcome.value == "passed" for record in row.records)
            record_count += len(row.records)
    assert len(sources) == 2 and len(uids) == 208
    return {
        "episodes": len(uids),
        "datasets": len(sources),
        "stage_records": record_count,
        "episode_uid_sha256": hashlib.sha256(json.dumps(sorted(uids)).encode()).hexdigest(),
    }


def check_tabular_refs(refs, expected_uid_digest, *, annotations):
    catalog_rows, annotation_rows = [], []
    for path, kind in refs.items():
        if kind == "governance-catalog-shard":
            catalog_rows.extend(pq.read_table(path).to_pylist())
        if kind == "annotation":
            annotation_rows.extend(pq.read_table(path).to_pylist())
    assert len(catalog_rows) == 208
    uids = [row["episode_uid"] for row in catalog_rows]
    assert len(set(uids)) == 208
    assert hashlib.sha256(json.dumps(sorted(uids)).encode()).hexdigest() == expected_uid_digest
    assert all(row["episode_state"] == "active" for row in catalog_rows)
    for row in catalog_rows:
        if "stress_int_00" in row:
            assert row["stress_int_00"] == row["source_order"] * 10
            assert row["stress_string_00"] == f"bucket_{row['source_order'] % 97:02d}"
    if annotations:
        assert len(annotation_rows) == 208
        parents = [row["parent_episode_uid"] for row in annotation_rows]
        assert (
            hashlib.sha256(json.dumps(sorted(parents)).encode()).hexdigest() == expected_uid_digest
        )


def diagnostics(root):
    result = []
    for path in sorted(root.rglob("cooperative-tail.json")):
        document = json.loads(path.read_text())
        assert document["active_helpers"] == document["reserved_bytes"] == 0, path
        assert document["resource_admission"] is not None, path
        result.append({"path": str(path), "completed_helpers": document["completed_helpers"]})
    assert result and sum(item["completed_helpers"] for item in result) > 0, result
    return result


def prepare_single(root, delay):
    paths = staged_inputs(root)
    source = yaml.safe_load(load_full_recipe_fixture().read_text())
    leaf = source["govern"]["pusht"]
    leaf["reader"]["paths"] = paths
    leaf["pipeline"][1]["example_tag"]["delay_seconds"] = delay
    document = {"recipe": source["recipe"], "govern": {"two_datasets": leaf}}
    recipe_path = root / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(document))
    deployment_path = deployment_file(root)
    deployment = yaml.safe_load(deployment_path.read_text())
    deployment["runtime"]["stage_extensions"] = {
        "contract_version": 1,
        "files": [
            {"path": str(ROOT / "tests" / "stage_fixtures" / name)}
            for name in ("example_tag.py", "example_derivation.py")
        ],
    }
    deployment_path.write_text(yaml.safe_dump(deployment))
    return recipe_path, deployment_path


def single(root, delay):
    recipe_path, deployment_path = prepare_single(root, delay)
    first = run(recipe_path, deployment_path, execution_id="helper-single")
    assert first.status == "executed", first
    receipt_path = (
        root / "publication/receipts/govern" / (first.receipts["govern.two_datasets"] + ".json")
    )
    receipt = json.loads(receipt_path.read_text())
    counts = check_governance(receipt["datasets"], 2)
    assert receipt["coverage"] == 208
    refs = check_refs(receipt)
    check_tabular_refs(refs, counts["episode_uid_sha256"], annotations=True)
    activity = diagnostics(root / "workspace")
    second = run(recipe_path, deployment_path, execution_id="helper-single")
    assert second.status == "executed" and second.receipts == first.receipts
    assert json.loads(receipt_path.read_text()) == receipt
    return {
        "method": "recipe.run",
        **counts,
        "receipt": str(receipt_path),
        "verified_artifacts": refs,
        "helper_activity": activity,
        "completed_reuse": True,
    }


def partial(root, delay):
    recipe_path, deployment_path = prepare_single(root, delay)
    run_id = "helper-single.two_datasets"
    checkpoint = root / "workspace/checkpoints" / run_id
    database = checkpoint / "checkpoint.mdb"
    command = [
        sys.executable,
        "-c",
        "from recipe import run; import sys; "
        "r = run(sys.argv[1], sys.argv[2], execution_id='helper-single'); "
        "assert r.status == 'executed', r",
        str(recipe_path),
        str(deployment_path),
    ]
    with (root / "interrupted.log").open("wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        committed = 0
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and process.poll() is None:
                if database.is_file():
                    with lmdb.open(
                        str(database),
                        subdir=False,
                        readonly=True,
                        lock=False,
                        create=False,
                        max_dbs=3,
                    ) as environment:
                        try:
                            tasks = environment.open_db(b"task_commits", create=False)
                        except lmdb.NotFoundError:
                            pass
                        else:
                            with environment.begin() as transaction:
                                committed = transaction.stat(tasks)["entries"]
                if committed:
                    process.send_signal(signal.SIGINT)
                    break
                time.sleep(0.05)
            assert committed, "no durable Task observed before the first execution ended"
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
    assert process.returncode != 0, "the first execution must be interrupted"
    seed = root / "seed" / run_id
    seed.mkdir(parents=True)
    snapshot = seed / "checkpoint.mdb"
    with lmdb.open(
        str(database),
        subdir=False,
        readonly=True,
        lock=False,
        create=False,
        max_dbs=3,
    ) as environment:
        environment.copy(str(snapshot), compact=True)
    descriptors = list(iter_result_shards_from_copy(snapshot))
    seed_rows = {}
    shard_hashes = {}
    for descriptor in descriptors:
        source = checkpoint / descriptor.relative_path
        target = seed / descriptor.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        shard_hashes[str(target)] = hashlib.sha256(target.read_bytes()).hexdigest()
        for result in ResultShardFiles(root / "seed", run_id=run_id).iter_results(descriptor):
            seed_rows.update({row.episode_uid: row.to_dict() for row in result.rows})
    assert 0 < len(seed_rows) < 208, len(seed_rows)
    resumed = run(recipe_path, deployment_path, execution_id="helper-single")
    assert resumed.status == "executed", resumed
    status = json.loads((root / "workspace/runs" / run_id / "status.json").read_text())
    assert status["progress"]["restored_episodes"] == len(seed_rows)
    assert status["progress"]["processed_episodes"] == 208 - len(seed_rows)
    receipt_path = (
        root / "publication/receipts/govern" / (resumed.receipts["govern.two_datasets"] + ".json")
    )
    receipt = json.loads(receipt_path.read_text())
    counts = check_governance(receipt["datasets"], 2)
    refs = check_refs(receipt)
    check_tabular_refs(refs, counts["episode_uid_sha256"], annotations=True)
    for dataset in receipt["datasets"]:
        _, rows = read_governance_file(
            local_path(dataset["artifact_ref"]["location"]["uri"]),
            storage_format=GovernanceFormat.PARQUET,
        )
        for row in rows:
            if row.episode_uid in seed_rows:
                assert row.to_dict() == seed_rows[row.episode_uid]
    assert all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in shard_hashes.items()
    )
    return {
        "method": "interrupt own recipe.run process after durable commit, then recipe.run resume",
        **counts,
        "restored_episodes": len(seed_rows),
        "receipt": str(receipt_path),
        "seed_checkpoint": str(snapshot),
        "seed_shards_sha256": shard_hashes,
        "verified_artifacts": refs,
    }


def multi(root, delay):
    paths = staged_inputs(root)
    document = yaml.safe_load(load_multipass_fixture().read_text())
    document["reader"]["paths"] = paths
    document["pipeline"][1]["converge"]["threshold"] = 0.0
    document["pipeline"][1]["converge"]["provider"]["state_metadata_keys"].append("example_tag")
    document["pipeline"].insert(
        0,
        {
            "helper_before_tag": {"tag": "before", "delay_seconds": delay},
            "outputs": {"tags": [{"key": "before", "catalog_visible": True}]},
        },
    )
    document["pipeline"].extend(
        [
            {
                "example_tag": {"tag": "after", "delay_seconds": delay},
                "outputs": {"tags": [{"key": "after", "catalog_visible": True}]},
            },
            {
                "example_derivation": {
                    "label_en": "whole episode",
                    "track_name": "subtask",
                    "fps": 30,
                },
                "outputs": {"tags": [{"key": "derived"}]},
            },
        ]
    )
    document["writer"]["catalog"] = {"enabled": True}
    spec = GovernSpec.from_dict(document)
    spec.to_yaml(root / "recipe.yaml")
    profile = load_deployment_profile(deployment_file(root)).storage
    stores = StorageFactory(create_default_storage_registry()).build(
        bind_storage_profile_dataset_inputs(profile, paths)
    )

    def execute():
        return Runtime(
            registry=runtime_registry(),
            cluster_client=ClusterClient(),
            executor=RayDataExecutor(driver_scratch_root=root / "scratch"),
            stores=stores,
            governance_scratch_root=root / "governance-scratch",
            environment={"EC_RUN_DIR": str(root), "EC_CHECKPOINT_DIR": str(root / "checkpoints")},
        ).run(spec, run_id="helper-multi")

    first = execute()
    assert first.processed_episodes == 208 and first.restored_episodes == 0
    counts = check_governance([item.to_dict() for item in first.output.datasets], 6)
    assert first.output.catalogs[0].row_count == 208
    refs = check_refs(
        [
            *[item.to_dict() for item in first.output.datasets],
            *[item.to_dict() for item in first.output.catalogs],
        ]
    )
    check_tabular_refs(refs, counts["episode_uid_sha256"], annotations=False)
    activity = diagnostics(root)
    second = execute()
    assert second.processed_episodes == 0 and second.restored_episodes == 208
    assert [item.artifact_ref for item in second.output.datasets] == [
        item.artifact_ref for item in first.output.datasets
    ]
    check_refs([item.to_dict() for item in second.output.datasets])
    return {
        "method": "Runtime.run using the existing multi-pass test registry",
        **counts,
        "catalog_rows": first.output.catalogs[0].row_count,
        "verified_artifacts": refs,
        "helper_activity": activity,
        "completed_reuse": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=("single", "multi", "partial", "all"), default="all")
    parser.add_argument("--cpus", type=int, default=6)
    parser.add_argument("--delay-seconds", type=float, default=0.05)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    owned = ClusterClient(
        num_cpus=args.cpus, environment={}, object_store_memory_bytes=512 * 1024**2
    )
    previous = os.environ.get("RAY_ADDRESS")
    source_hashes = source_identity()
    report = {"passed": False, "source_sha256": source_hashes, "scenarios": {}}
    try:
        address = owned.start()
        report["worker_source"] = ray.get(worker_identity.remote())
        for item in report["worker_source"].values():
            assert Path(item["path"]).resolve().is_relative_to(ROOT)
            relative = str(Path(item["path"]).resolve().relative_to(ROOT))
            assert item["sha256"] == source_hashes[relative]
        ray.shutdown()
        os.environ["RAY_ADDRESS"] = address
        for name in ("single", "multi", "partial") if args.scenario == "all" else (args.scenario,):
            directory = root / name
            directory.mkdir()
            execute = {"single": single, "multi": multi, "partial": partial}[name]
            report["scenarios"][name] = execute(directory, args.delay_seconds)
        assert source_identity() == source_hashes, "product sources changed during execution"
        report["passed"] = True
    finally:
        if previous is None:
            os.environ.pop("RAY_ADDRESS", None)
        else:
            os.environ["RAY_ADDRESS"] = previous
        owned.close()
        write_json(root / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
