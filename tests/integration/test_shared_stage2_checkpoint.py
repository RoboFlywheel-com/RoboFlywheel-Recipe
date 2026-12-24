"""Shared Stage2 persistence through the public Runtime and real Ray workers."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
from tests.lerobot_test_data import write_lerobot_dataset
from tests.multipass_fixtures import (
    DEFAULT_RECIPE,
    DemoDedupConverge,
    DemoPass2AuditOperator,
    DemoSignatureOperator,
    create_executable_multi_pass_registry,
)

from recipe.common.core import ComponentKind
from recipe.common.core.stage import StageResources
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.executor.cluster import ClusterClient
from recipe.executor.flow_control import ActorPoolProfile, RayDataExecutionProfile
from recipe.executor.ray_data import RayDataExecutor
from recipe.govern.governance import GovernanceFormat, read_governance_file
from recipe.govern.pipeline.runtime import Runtime
from recipe.govern.spec import GovernSpec

pytestmark = pytest.mark.ray


class _WaitForIndependentCompletion(DemoDedupConverge):
    def __init__(self, *, threshold: float, control_root: str) -> None:
        super().__init__(threshold=threshold)
        self.control_root = Path(control_root)

    def converge(self, provider):
        # A user Converge may wait independently. The first Dataset must finish
        # while the second has not even returned its decisions yet.
        marker = self.control_root / "block-second"
        if marker.is_file() and provider.manifest.dataset_catalog_digest != marker.read_text():
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                completions = list(
                    self.control_root.glob("runs/*/datasets/*/dataset-completion.json")
                )
                cleanups = list(self.control_root.glob("runs/*/datasets/*/cleanup.json"))
                if completions and any(
                    json.loads(path.read_bytes())["status"] == "complete" for path in cleanups
                ):
                    run_files = list((self.control_root / "checkpoints/stage2").glob("*/run.json"))
                    assert len(run_files) == 1
                    assert json.loads(run_files[0].read_bytes())["status"] == "running"
                    raise RuntimeError("cut after first Dataset completion and cleanup")
                time.sleep(0.02)
            raise AssertionError("first Dataset completion waited for the second Dataset")
        yield from super().converge(provider)


class _BatchedAudit(DemoPass2AuditOperator):
    def __init__(self, *, label: str):
        super().__init__(label=label)
        self.name = "batched_audit"
        self.batch_size = 4


class _ActorSignature(DemoSignatureOperator):
    def __init__(self, *, num_hashes: int):
        super().__init__(num_hashes=num_hashes)
        self.name = "actor_signature"
        self.resources = StageResources(cpus=0.25)
        self.ready = False

    def setup(self):
        self.ready = True

    def process_episode(self, episode):
        assert self.ready
        super().process_episode(episode)


class _ActorAudit(DemoPass2AuditOperator):
    def __init__(self, *, label: str):
        super().__init__(label=label)
        self.name = "actor_audit"
        self.resources = StageResources(cpus=0.25)
        self.ready = False

    def setup(self):
        self.ready = True

    def process_episode(self, episode):
        assert self.ready
        super().process_episode(episode)


class _SlowUntilPublication(DemoSignatureOperator):
    def __init__(self, *, num_hashes: int, control_root: str, large_uri: str):
        super().__init__(num_hashes=num_hashes)
        self.name = "slow_until_publication"
        self.control_root, self.large_uri = Path(control_root), large_uri

    def process_episode(self, episode):
        if episode.source_ref.dataset_uri == self.large_uri and not list(
            self.control_root.glob("runs/*/datasets/*/dataset-completion.json")
        ):
            time.sleep(0.05)
        super().process_episode(episode)


class _AssertEarlierPublication(DemoDedupConverge):
    def __init__(self, *, threshold: float, control_root: str, large_digest: str):
        super().__init__(threshold=threshold)
        self.control_root, self.large_digest = Path(control_root), large_digest

    def converge(self, provider):
        if provider.manifest.dataset_catalog_digest == self.large_digest:
            completions = list(self.control_root.glob("runs/*/datasets/*/dataset-completion.json"))
            cleanups = list(self.control_root.glob("runs/*/datasets/*/cleanup.json"))
            assert len(completions) == 1, "Stage2 publication waited for the Stage1 graph EOF"
            assert any(json.loads(path.read_bytes())["status"] == "complete" for path in cleanups)
            (self.control_root / "published-before-stage1-eof").write_text(str(time.time_ns()))
        yield from super().converge(provider)


def _cuda_probe(control_root: Path, stage: str):
    import ray
    import torch

    assert torch.cuda.is_available(), "GPU workers must execute actual CUDA work"
    probe = torch.ones(4 * 1024**2, device="cuda", dtype=torch.float32)
    probe.mul_(2)
    torch.cuda.synchronize()
    proof = {
        "stage": stage,
        "pid": os.getpid(),
        "ray_gpu_ids": ray.get_gpu_ids(),
        "device": torch.cuda.get_device_name(),
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
    }
    (control_root / f"gpu-proof-{stage}-{os.getpid()}.json").write_text(json.dumps(proof))
    return probe


class _ResidentSlowUntilPublication(_SlowUntilPublication):
    def __init__(self, *, gpu: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.gpu = gpu
        self.resources = StageResources(cpus=0.25, gpus=0.5 if gpu else 0)

    def setup(self):
        self.ready = True
        if self.gpu:
            self.probe = _cuda_probe(self.control_root, "stage1")

    def process_episode(self, episode):
        assert self.ready
        super().process_episode(episode)


class _GpuAudit(_ActorAudit):
    def __init__(self, *, label: str, control_root: str):
        super().__init__(label=label)
        self.name = "gpu_audit"
        self.control_root = Path(control_root)
        self.resources = StageResources(cpus=0.25, gpus=0.5)

    def setup(self):
        super().setup()
        self.probe = _cuda_probe(self.control_root, "stage2")


@pytest.mark.parametrize("mode", ["tasks", "cpu_actor", "gpu_actor"])
def test_stage2_commits_publishes_and_cleans_while_stage1_is_busy(
    tmp_path: Path, mode: str
) -> None:
    if mode == "gpu_actor":
        torch = pytest.importorskip("torch", reason="real GPU gate requires CUDA PyTorch")
        if not torch.cuda.is_available():
            pytest.skip("real CUDA GPU unavailable; CPU/mock results do not satisfy this gate")
    from recipe.govern.pipeline.multipass.models import digest_json

    sources = [tmp_path / "input/a", tmp_path / "input/b"]
    for source in sources:
        write_lerobot_dataset(source, episode_count=2, frames_per_episode=1)
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(source) for source in sources]
    document["reader"]["max_episodes_per_task"] = 10
    registry = create_executable_multi_pass_registry()
    manifests = sorted(
        (
            plan.manifest
            for plan in GovernSpec.from_dict(document).bind(registry).reader.build_task_plans()
        ),
        key=lambda manifest: manifest.dataset_id,
    )
    from urllib.parse import unquote, urlsplit

    large_path = Path(unquote(urlsplit(manifests[-1].dataset_uri).path))
    write_lerobot_dataset(tmp_path / "large-fixture", episode_count=1000, frames_per_episode=1)
    shutil.copytree(tmp_path / "large-fixture", large_path, dirs_exist_ok=True)
    large = max(
        (
            plan.manifest
            for plan in GovernSpec.from_dict(document).bind(registry).reader.build_task_plans()
        ),
        key=lambda manifest: manifest.dataset_id,
    )
    registry.register(
        name="slow_until_publication",
        kind=ComponentKind.OPERATOR,
        factory=_SlowUntilPublication if mode == "tasks" else _ResidentSlowUntilPublication,
    )
    registry.register(
        name="assert_earlier_publication",
        kind=ComponentKind.CONVERGE_OP,
        factory=_AssertEarlierPublication,
    )
    document["pipeline"][0] = {
        "slow_until_publication": {
            "num_hashes": 128,
            "control_root": str(tmp_path),
            "large_uri": large.dataset_uri,
        }
    }
    if mode != "tasks":
        document["pipeline"][0]["slow_until_publication"]["gpu"] = mode == "gpu_actor"
    if mode == "gpu_actor":
        registry.register(name="gpu_audit", kind=ComponentKind.OPERATOR, factory=_GpuAudit)
        document["pipeline"][2] = {
            "gpu_audit": {
                **document["pipeline"][2]["demo_pass2_audit"],
                "control_root": str(tmp_path),
            }
        }
    elif mode == "cpu_actor":
        registry.register(name="actor_audit", kind=ComponentKind.OPERATOR, factory=_ActorAudit)
        document["pipeline"][2] = {"actor_audit": document["pipeline"][2]["demo_pass2_audit"]}
    document["pipeline"][1]["converge"].update(
        {
            "op": "assert_earlier_publication",
            "control_root": str(tmp_path),
            "large_digest": digest_json({"datasets": [large.to_dict()], "schema_version": "1"}),
        }
    )
    result = Runtime(
        registry=registry,
        cluster_client=ClusterClient(num_cpus=2),
        executor=RayDataExecutor(
            ray_data_profile=RayDataExecutionProfile(
                task_pool_max_workers=2,
                actor_pool=ActorPoolProfile(min_workers=1, max_workers=2),
            )
        ),
        stores=StoreSet(
            {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
        ),
        governance_scratch_root=tmp_path / "scratch",
        environment={
            "EC_RUN_DIR": str(tmp_path),
            "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
        },
    ).run(GovernSpec.from_dict(document), run_id="normal-fairness")
    assert result.processed_episodes == 1002
    assert (tmp_path / "published-before-stage1-eof").is_file()
    if mode == "gpu_actor":
        proofs = [json.loads(path.read_bytes()) for path in tmp_path.glob("gpu-proof-*.json")]
        assert {proof["stage"] for proof in proofs} == {"stage1", "stage2"}
        assert all(proof["ray_gpu_ids"] and proof["allocated_bytes"] > 0 for proof in proofs)


@pytest.mark.parametrize("mode", ["default", "partial_batch", "actors"])
def test_shared_checkpoint_recovers_completed_dataset_without_its_stage1(
    tmp_path: Path, mode: str
) -> None:
    from recipe.govern.pipeline.multipass.models import digest_json
    from recipe.govern.stages.readers import LeRobotReader

    sources = [tmp_path / "input/a", tmp_path / "input/b"]
    for source in sources:
        write_lerobot_dataset(source, episode_count=2, frames_per_episode=3)
    document = GovernSpec.from_yaml(DEFAULT_RECIPE).to_dict()
    document["reader"]["paths"] = [str(source) for source in sources]
    document["pipeline"][1]["converge"]["op"] = "wait_for_independent_completion"
    document["pipeline"][1]["converge"]["control_root"] = str(tmp_path)
    registry = create_executable_multi_pass_registry()
    registry.register(
        name="wait_for_independent_completion",
        kind=ComponentKind.CONVERGE_OP,
        factory=_WaitForIndependentCompletion,
    )
    expected_stages = ["demo_signature", "cv1", "demo_pass2_audit"]
    if mode == "partial_batch":
        registry.register(name="batched_audit", kind=ComponentKind.OPERATOR, factory=_BatchedAudit)
        document["pipeline"][2] = {"batched_audit": document["pipeline"][2]["demo_pass2_audit"]}
        expected_stages[-1] = "batched_audit"
    elif mode == "actors":
        registry.register(
            name="actor_signature", kind=ComponentKind.OPERATOR, factory=_ActorSignature
        )
        registry.register(name="actor_audit", kind=ComponentKind.OPERATOR, factory=_ActorAudit)
        document["pipeline"][0] = {"actor_signature": document["pipeline"][0]["demo_signature"]}
        document["pipeline"][2] = {"actor_audit": document["pipeline"][2]["demo_pass2_audit"]}
        expected_stages = ["actor_signature", "cv1", "actor_audit"]
    recipe = GovernSpec.from_dict(document)
    reader = recipe.bind(registry).reader
    assert isinstance(reader, LeRobotReader)
    manifest = min(reader.build_task_plans(), key=lambda item: item.manifest.dataset_id).manifest
    (tmp_path / "block-second").write_text(
        digest_json({"datasets": [manifest.to_dict()], "schema_version": "1"})
    )

    def run():
        return Runtime(
            registry=registry,
            cluster_client=ClusterClient(num_cpus=2),
            executor=RayDataExecutor(
                ray_data_profile=RayDataExecutionProfile(
                    actor_pool=ActorPoolProfile.fixed(1), task_pool_max_workers=2
                )
            ),
            stores=StoreSet(
                {"workspace": PosixArtifactStore(tmp_path, scope=StorageScope.CLUSTER_SHARED)}
            ),
            governance_scratch_root=tmp_path / "scratch",
            environment={
                "EC_RUN_DIR": str(tmp_path),
                "EC_CHECKPOINT_DIR": str(tmp_path / "checkpoints"),
            },
        ).run(recipe, run_id="shared-recovery")

    with pytest.raises(RuntimeError, match="cut after first Dataset"):
        run()
    completed = list(tmp_path.glob("runs/shared-recovery/datasets/*/dataset-completion.json"))
    assert len(completed) == 1
    previous = completed[0].read_bytes(), completed[0].stat().st_mtime_ns
    assert len(list((tmp_path / "checkpoints").rglob("checkpoint.mdb"))) == 1
    assert not list((tmp_path / "checkpoints/datasets").rglob("run.json"))
    (tmp_path / "block-second").unlink()
    result = run()
    assert result.restored_episodes == 2
    assert result.processed_episodes == 2
    assert (completed[0].read_bytes(), completed[0].stat().st_mtime_ns) == previous
    assert len(result.output.datasets) == 2
    for output in result.output.datasets:
        from urllib.parse import unquote, urlsplit

        _, rows = read_governance_file(
            Path(unquote(urlsplit(output.artifact_ref.location.uri).path)),
            storage_format=GovernanceFormat.PARQUET,
        )
        assert len(rows) == 2
        assert [row.source_ref.source_order for row in rows] == [0, 1]
        assert all([fact.stage_name for fact in row.records] == expected_stages for row in rows)
    assert not list(
        tmp_path.glob(
            "runs/shared-recovery/multipass-state/provider/*/task-state/tasks/**/*.parquet"
        )
    )
