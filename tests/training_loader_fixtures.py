"""Generate small, heterogeneous raw deliveries through the existing encoding path."""

from copy import deepcopy

import pyarrow as pa
import pyarrow.parquet as pq

from recipe.common.checkpoint.lmdb_store import LmdbCompletionStore
from recipe.common.checkpoint.records import CompletionCommit, CompletionIdentity
from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.storage import StorageScope, StoreSet
from recipe.common.storage.artifacts import TrainingArtifacts
from recipe.common.storage.providers.posix import PosixArtifactStore
from recipe.training.prepare_evo import prepare_delivery
from recipe.training.sample_config import TrainingSampleSpec
from recipe.training.sample_encoding import encode_episode
from recipe.training.sample_library import finalize_library
from tests.training_fixtures import v2_sample_library
from tests.unit.training.test_samples import VIEW, sample_spec, write_sample_dataset


def make_loader_delivery(root, version=3, *, output_store=None):
    root.mkdir(parents=True, exist_ok=True)
    stores = StoreSet(
        {
            "inputs": PosixArtifactStore(root, scope=StorageScope.CLUSTER_SHARED),
            "output": output_store
            if output_store is not None
            else PosixArtifactStore(root / "store", create=True, scope=StorageScope.CLUSTER_SHARED),
        }
    )
    artifacts = TrainingArtifacts(stores, "output", root / "scratch")
    config = sample_spec()
    config["bindings"] = {
        name: {"state": "observation.state", "action": "action", "views": views}
        for name, views in (("z_first", [VIEW]), ("a_second", [VIEW, "side"]))
    }
    spec = TrainingSampleSpec.from_dict(config)
    sources = []
    for ordinal, name in enumerate(config["bindings"]):
        frames, dim = 3 + ordinal * 2, 1 + ordinal
        source_root = root / name
        write_sample_dataset(source_root, count=1, frames=frames)
        data = source_root / "data/chunk-000/episode_000000.parquet"
        table = pq.read_table(data)
        for field in ("observation.state", "action"):
            values = [[float(i + j * 100) for j in range(dim)] for i in range(frames)]
            table = table.set_column(table.column_names.index(field), field, pa.array(values))
        pq.write_table(table, data)
        job = {
            "ordinal": 0,
            "row": {
                "source_id": name,
                "episode_uid": name,
                "dataset_id": name,
                "frame_count": frames,
                "episode_key": "0",
                "dataset_ordinal": 0,
                "source_order": 0,
            },
            "dataset": {
                "metadata": [{"uri": (source_root / "meta/tasks.jsonl").as_uri()}],
                "info": {"total_episodes": 1, "total_frames": frames},
                "fields": {
                    field: {
                        "components": [{"name": f"x{j}", "unit": "test_only"} for j in range(dim)],
                        "transform_digest": "test",
                    }
                    for field in ("observation.state", "action")
                },
            },
            "files": {
                "data": {"uri": data.as_uri()},
                "media": {
                    view: {
                        "uri": (
                            source_root / f"videos/chunk-000/{VIEW}/episode_000000.mp4"
                        ).as_uri()
                    }
                    for view in spec.bindings[name]["views"]
                },
            },
        }
        jobs = root / f"{name}.jsonl"
        jobs.write_bytes(canonical_bytes(job) + b"\n")
        identity = CompletionIdentity.from_hex(
            plan_fingerprint=digest(name), source_fingerprint=digest(job)
        )
        result = encode_episode(job, spec, artifacts, prefix=name, shard_bytes=4096)
        with LmdbCompletionStore(root / f"checkpoint-{name}", run_id="fixture") as checkpoint:
            checkpoint.put_commits(
                (
                    CompletionCommit(
                        episode_uid=name,
                        dataset_id=name,
                        artifacts=(),
                        governance_row_digest=bytes.fromhex(digest(result)),
                        restore_payload=result,
                    ),
                ),
                identity=identity,
            )
            payload = finalize_library(
                jobs, checkpoint, identity, artifacts, spec, name, name, 1, frames, {}
            )
        library = artifacts.commit_receipt(name + "/receipt.json", payload)
        if version == 2:
            library = v2_sample_library(artifacts, library, "v2/" + name)
        sources.append(
            {
                "source_id": name,
                "weight": [0.25, 0.75][ordinal],
                "selection_digest": library["selection_digest"],
                "govern_digest": digest(name),
                "binding": spec.encoding_dict()["bindings"][name],
                "stats": library["stats"],
                "library": artifacts.commit_json(f"reader-v{version}/{name}.json", library),
            }
        )
    receipt = {
        "schema_version": "1",
        "kind": "training_samples",
        "sample_contract": version,
        "identity": digest({"fixture": str(root), "version": version}),
        "name": "training.fixture",
        "mix_receipt_digest": digest("fixture-mix"),
        "sources": sources,
        "config": spec.to_dict(),
        "implementation": {},
        "trainable": True,
        "embodiment_map": {name: i for i, name in enumerate(sorted(config["bindings"]))},
    }
    receipt["receipt_digest"] = digest(receipt)
    try:
        path = prepare_delivery(receipt, artifacts, root / "delivery")
    finally:
        artifacts.stores.close()
    return path, deepcopy(receipt)
