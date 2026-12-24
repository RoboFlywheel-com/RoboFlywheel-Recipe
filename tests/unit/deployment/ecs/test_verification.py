from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from tests.ecs_deployment_fakes import generic_ecs_dict, valid_ecs_dict

from recipe.deployment.ecs import (
    EcsClusterExpectation,
    EcsClusterSnapshot,
    EcsClusterVerificationContext,
    EcsClusterVerificationError,
    EcsDeploymentProfile,
    EcsRayNodeSnapshot,
    EcsRayRuntimeProbe,
    build_ecs_cluster_expectation,
    decode_ecs_cluster_expectation,
    encode_ecs_cluster_expectation,
    generate_cluster_launcher_config,
    run_ecs_cluster_verifier,
    verify_ecs_cluster_snapshot,
)
from recipe.deployment.ecs.config import EcsDeploymentConfig


def _profile_config() -> EcsDeploymentConfig:
    policy = EcsDeploymentProfile(
        name="example",
        complete=lambda raw: raw,
        validate=lambda config: None,
        checks=lambda config, target: (),
        worker_gpu_model="ExampleGPU",
    )
    return EcsDeploymentConfig.from_dict(
        {**valid_ecs_dict(), "profile": policy.name}, profile_policy=policy
    )


def _snapshot(config: EcsDeploymentConfig) -> EcsClusterSnapshot:
    nodes: list[EcsRayNodeSnapshot] = []
    for index, expected in enumerate(build_ecs_cluster_expectation(config).nodes):
        resources = {
            "CPU": float(expected.cpus),
            "GPU": float(expected.gpus),
            "object_store_memory": float(expected.object_store_bytes),
            f"node:{expected.ip}": 1.0,
            **dict(expected.custom_resources),
        }
        models = ("NVIDIA ExampleGPU",) if expected.gpus else ()
        node_id = f"node-{index}"
        nodes.append(
            EcsRayNodeSnapshot(
                node_id=node_id,
                ip=expected.ip,
                resources=tuple(sorted(resources.items())),
                runtime=EcsRayRuntimeProbe(
                    node_id=node_id,
                    ip=expected.ip,
                    python_version=config.software.python_version,
                    ray_version=config.software.ray_version,
                    recipe_version=config.software.recipe_version,
                    image_reference=config.image.reference,
                    shm_total_bytes=expected.shm_bytes,
                    gpu_models=models,
                ),
            )
        )
    return EcsClusterSnapshot(tuple(nodes))


def test_expectation_round_trip_is_secret_free_and_stable() -> None:
    config = _profile_config()
    expected = build_ecs_cluster_expectation(config)

    encoded = encode_ecs_cluster_expectation(expected)

    assert decode_ecs_cluster_expectation(encoded) == expected
    verify_ecs_cluster_snapshot(decode_ecs_cluster_expectation(encoded), _snapshot(config))
    assert expected.schema_version == "2"
    legacy = {**expected.to_dict(), "schema_version": "1"}
    legacy.pop("worker_gpu_model")
    with pytest.raises(ValueError, match="missing worker_gpu_model"):
        EcsClusterExpectation.from_dict(legacy)
    assert "AK" not in encoded
    assert [node.role for node in expected.nodes] == ["head", "worker", "worker"]


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_generic_snapshot_accepts_exact_one_head_plus_n_workers(worker_count: int) -> None:
    raw = generic_ecs_dict(worker_count=worker_count)
    config = EcsDeploymentConfig.from_dict(raw)
    expectation = build_ecs_cluster_expectation(config)

    report = verify_ecs_cluster_snapshot(expectation, _snapshot(config))

    assert report.expected_node_count == worker_count + 1
    assert report.observed_node_count == worker_count + 1


def test_missing_and_unexpected_nodes_fail_exact_ip_membership() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    snapshot = _snapshot(config)
    unexpected = snapshot.nodes[-1]
    changed = EcsRayNodeSnapshot(
        node_id=unexpected.node_id,
        ip="10.0.0.99",
        resources=unexpected.resources,
        runtime=EcsRayRuntimeProbe(
            node_id=unexpected.runtime.node_id,
            ip="10.0.0.99",
            python_version=unexpected.runtime.python_version,
            ray_version=unexpected.runtime.ray_version,
            recipe_version=unexpected.runtime.recipe_version,
            image_reference=unexpected.runtime.image_reference,
            shm_total_bytes=unexpected.runtime.shm_total_bytes,
            gpu_models=unexpected.runtime.gpu_models,
        ),
    )

    with pytest.raises(EcsClusterVerificationError) as captured:
        verify_ecs_cluster_snapshot(
            build_ecs_cluster_expectation(config),
            EcsClusterSnapshot((*snapshot.nodes[:-1], changed)),
        )

    assert any("missing alive" in item for item in captured.value.failures)
    assert any("unexpected alive" in item for item in captured.value.failures)


def test_resource_runtime_and_profile_violations_are_aggregated() -> None:
    config = _profile_config()
    snapshot = _snapshot(config)
    worker = snapshot.nodes[1]
    resources = dict(worker.resources)
    resources["GPU"] = 0.0
    resources["checkpoint_head"] = 1.0
    broken = EcsRayNodeSnapshot(
        node_id=worker.node_id,
        ip=worker.ip,
        resources=tuple(sorted(resources.items())),
        runtime=EcsRayRuntimeProbe(
            node_id=worker.node_id,
            ip=worker.ip,
            python_version="3.11",
            ray_version="2.57.0",
            recipe_version="other",
            image_reference="registry.invalid/image@sha256:" + "0" * 64,
            shm_total_bytes=1,
            gpu_models=("NVIDIA Other",),
        ),
    )

    with pytest.raises(EcsClusterVerificationError) as captured:
        verify_ecs_cluster_snapshot(
            build_ecs_cluster_expectation(config),
            EcsClusterSnapshot((snapshot.nodes[0], broken, snapshot.nodes[2])),
        )

    detail = "\n".join(captured.value.failures)
    assert "Ray resource GPU" in detail
    assert "checkpoint_head resource must exist only on Head" in detail
    assert "Python" in detail
    assert "Ray '2.57.0'" in detail
    assert "image reference" in detail
    assert "/dev/shm" in detail
    assert "matching ExampleGPU" in detail


def test_default_verifier_runs_json_expectation_in_head() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())
    launcher = generate_cluster_launcher_config(config, token="0123456789ab")
    observed: list[tuple[str, ...]] = []

    def runner(command: tuple[str, ...], timeout: float | None) -> subprocess.CompletedProcess[str]:
        assert timeout == 12
        observed.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    context = EcsClusterVerificationContext(
        deployment=config,
        launcher=launcher,
        cluster_config_path=Path("/tmp/cluster.yaml"),
        command_runner=runner,
        timeout_seconds=12,
    )

    result = run_ecs_cluster_verifier(context)

    assert result.returncode == 0
    assert observed[0][0:2] == ("ray", "exec")
    assert "recipe-verify ecs-cluster --expectation-base64" in observed[0][-1]


def test_default_verifier_waits_for_static_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.deployment.ecs import verification as verification_module

    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    launcher = generate_cluster_launcher_config(config, token="0123456789ab")
    clock = 0.0
    observed_timeouts: list[float | None] = []

    def monotonic() -> float:
        return clock

    def sleep(seconds: float) -> None:
        nonlocal clock
        clock += seconds

    def runner(command: tuple[str, ...], timeout: float | None) -> subprocess.CompletedProcess[str]:
        observed_timeouts.append(timeout)
        if len(observed_timeouts) == 1:
            return subprocess.CompletedProcess(
                command,
                1,
                stdout="",
                stderr=(
                    "FAIL ecs-cluster: ECS cluster verification failed: "
                    "missing alive Ray node IPs: 10.20.0.11, 10.20.0.12"
                ),
            )
        return subprocess.CompletedProcess(command, 0, stdout="{}", stderr="")

    monkeypatch.setattr(verification_module.time, "monotonic", monotonic)
    monkeypatch.setattr(verification_module.time, "sleep", sleep)
    context = EcsClusterVerificationContext(
        deployment=config,
        launcher=launcher,
        cluster_config_path=Path("/tmp/cluster.yaml"),
        command_runner=runner,
        timeout_seconds=12,
    )

    result = run_ecs_cluster_verifier(context)

    assert result.returncode == 0
    assert observed_timeouts == [12, 10]


def test_default_verifier_does_not_retry_permanent_violation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from recipe.deployment.ecs import verification as verification_module

    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    launcher = generate_cluster_launcher_config(config, token="0123456789ab")
    calls = 0

    def runner(command: tuple[str, ...], timeout: float | None) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        return subprocess.CompletedProcess(
            command,
            1,
            stdout="",
            stderr="FAIL ecs-cluster: 10.20.0.11: Ray resource GPU=0, expected 1",
        )

    def unexpected_sleep(seconds: float) -> None:
        raise AssertionError(f"unexpected retry sleep: {seconds}")

    monkeypatch.setattr(verification_module.time, "sleep", unexpected_sleep)
    context = EcsClusterVerificationContext(
        deployment=config,
        launcher=launcher,
        cluster_config_path=Path("/tmp/cluster.yaml"),
        command_runner=runner,
        timeout_seconds=12,
    )

    result = run_ecs_cluster_verifier(context)

    assert result.returncode == 1
    assert calls == 1


@pytest.mark.parametrize("gpu_model", ["NVIDIA ExampleGPU0", "NVIDIA ExampleGPUPlus"])
def test_profile_rejects_non_exact_model(gpu_model: str) -> None:
    config = _profile_config()
    snapshot = _snapshot(config)
    worker = snapshot.nodes[1]
    wrong_model = EcsRayNodeSnapshot(
        node_id=worker.node_id,
        ip=worker.ip,
        resources=worker.resources,
        runtime=EcsRayRuntimeProbe(
            node_id=worker.runtime.node_id,
            ip=worker.runtime.ip,
            python_version=worker.runtime.python_version,
            ray_version=worker.runtime.ray_version,
            recipe_version=worker.runtime.recipe_version,
            image_reference=worker.runtime.image_reference,
            shm_total_bytes=worker.runtime.shm_total_bytes,
            gpu_models=(gpu_model,),
        ),
    )

    with pytest.raises(EcsClusterVerificationError, match="matching ExampleGPU"):
        verify_ecs_cluster_snapshot(
            build_ecs_cluster_expectation(config),
            EcsClusterSnapshot((snapshot.nodes[0], wrong_model, snapshot.nodes[2])),
        )


@pytest.mark.parametrize(
    "violation,detail",
    [
        ("duplicate_ip", "duplicate alive Ray node IP"),
        ("duplicate_id", "duplicate alive Ray node ID"),
        ("probe_id", "Ray state node ID differs from pinned runtime probe"),
        ("probe_ip", "pinned runtime probe reported IP"),
    ],
)
def test_nebula_topology_extension_preserves_ecs_worker_identity_checks(violation, detail):
    from dataclasses import replace

    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    snapshot = _snapshot(config)
    nodes = list(snapshot.nodes)
    worker = nodes[2]
    if violation == "duplicate_ip":
        nodes[2] = replace(worker, ip=nodes[1].ip)
    elif violation == "duplicate_id":
        nodes[2] = replace(
            worker,
            node_id=nodes[1].node_id,
            runtime=replace(worker.runtime, node_id=nodes[1].node_id),
        )
    elif violation == "probe_id":
        nodes[2] = replace(worker, runtime=replace(worker.runtime, node_id="other-worker"))
    else:
        nodes[2] = replace(worker, runtime=replace(worker.runtime, ip=nodes[1].ip))
    with pytest.raises(EcsClusterVerificationError) as captured:
        verify_ecs_cluster_snapshot(
            build_ecs_cluster_expectation(config), EcsClusterSnapshot(tuple(nodes))
        )
    assert detail in "\n".join(captured.value.failures)
