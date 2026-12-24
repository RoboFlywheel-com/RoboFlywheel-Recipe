from __future__ import annotations

import pytest
import yaml  # type: ignore[import-untyped]
from tests.ecs_deployment_fakes import generic_ecs_dict, valid_ecs_dict

from recipe.deployment.ecs import (
    EcsDeploymentConfig,
    EcsDeploymentError,
    create_cluster_identity,
    generate_cluster_launcher_config,
)


@pytest.mark.parametrize("omitted", [True, False])
def test_no_nas_cluster_has_local_mounts_and_no_shared_storage_probes(omitted: bool) -> None:
    from recipe.deployment.ecs import build_ecs_cluster_expectation, build_ecs_preflight_plan

    raw = generic_ecs_dict(worker_count=2)
    if omitted:
        raw["mounts"].pop("nas_root")
    else:
        raw["mounts"]["nas_root"] = None
    raw.pop("shared_paths", None)
    config = EcsDeploymentConfig.from_dict(raw)
    assert config.mounts.nas_root is None
    docker = generate_cluster_launcher_config(config, token="abcdef123456").document["docker"]
    assert not any(
        "None" in value
        for key in ("run_options", "head_run_options", "worker_run_options")
        for value in docker[key]
    )
    assert any(config.mounts.worker_data_root in value for value in docker["worker_run_options"])
    assert build_ecs_cluster_expectation(config).shared_paths == ()
    checks = build_ecs_preflight_plan(config)
    assert not any(
        check.check_id
        in {"filesystem.nas_access", "filesystem.local_not_nas", "filesystem.catalog_not_nas"}
        for check in checks
    )


def test_cluster_launcher_generation_uses_gpu_configuration_values() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    generated = generate_cluster_launcher_config(config, token="0123456789ab")
    document = generated.document

    assert generated.identity.cluster_name == "example-0123456789ab"
    assert generated.identity.container_name == "example-0123456789ab-ray"
    assert document["cluster_name"] == generated.identity.cluster_name
    assert document["max_workers"] == 2
    assert document["min_workers"] == 2
    assert document["provider"] == {
        "type": "local",
        "head_ip": "10.20.0.10",
        "worker_ips": ["10.20.0.11", "10.20.0.12"],
        "use_internal_ips": True,
    }
    assert document["auth"] == {
        "ssh_user": "clusterops",
        "ssh_private_key": "/home/clusterops/.ssh/id_ed25519",
    }

    docker = document["docker"]
    assert isinstance(docker, dict)
    assert docker["image"].endswith("@sha256:" + "a" * 64)
    assert docker["pull_before_run"] is True
    assert docker["disable_automatic_runtime_detection"] is True
    assert not any(option.startswith(("--net", "--network")) for option in docker["run_options"])
    assert not any(option.startswith("--env=TZ=") for option in docker["run_options"])
    assert "--gpus=all" in docker["worker_run_options"]
    assert all("--gpus" not in option for option in docker["head_run_options"])
    assert "--env=EC_RUN_DIR=/mnt/shared/workspace" in docker["run_options"]
    assert (
        "--env=ROBOFLYWHEEL_REQUIRED_WRITABLE_PATHS="
        "/mnt/shared:/data/head/checkpoints:/data/head/catalogs" in docker["head_run_options"]
    )
    assert (
        "--env=ROBOFLYWHEEL_REQUIRED_WRITABLE_PATHS="
        "/mnt/shared:/data/worker" in docker["worker_run_options"]
    )
    assert any(
        "/data/head/catalogs" in option and "type=bind" in option
        for option in docker["head_run_options"]
    )
    assert "--env=RAY_ADDRESS=10.20.0.10:6379" in docker["head_run_options"]
    assert not any(
        option.startswith("--env=EC_CHECKPOINT_SNAPSHOT_URI=")
        for option in docker["head_run_options"]
    )
    assert (
        "--env=ROBOFLYWHEEL_CREDENTIALS_FILE=/run/secrets/example/credentials.toml"
        in docker["run_options"]
    )
    assert any(
        "credentials.toml" in option and "readonly" in option for option in docker["run_options"]
    )

    assert document["initialization_commands"] == []
    assert document["setup_commands"] == []
    assert document["head_setup_commands"] == []
    assert document["worker_setup_commands"] == []

    head_commands = document["head_start_ray_commands"]
    worker_commands = document["worker_start_ray_commands"]
    assert isinstance(head_commands, list)
    assert isinstance(worker_commands, list)
    assert "--node-ip-address=10.20.0.10" in head_commands[1]
    assert "--dashboard-host=10.20.0.10" in head_commands[1]
    assert "$RAY_HEAD_IP" not in head_commands[1]
    assert "--num-cpus=2" in head_commands[1]
    assert "--num-gpus=0" in head_commands[1]
    assert "--resources='{\"checkpoint_head\":1}'" in head_commands[1]
    assert "--address=$RAY_HEAD_IP:6379" in worker_commands[1]
    assert "--num-cpus=4" in worker_commands[1]
    assert "--num-gpus=1" in worker_commands[1]
    assert "/data/worker/ray-spill" in worker_commands[1]


def test_cluster_launcher_uses_preloaded_local_image_without_pull() -> None:
    raw = generic_ecs_dict()
    raw["image"] = {
        "reference": "sha256:" + "b" * 64,
        "pull_before_run": False,
    }
    config = EcsDeploymentConfig.from_dict(raw)

    document = generate_cluster_launcher_config(config, token="0123456789ab").document

    assert document["docker"]["image"] == "sha256:" + "b" * 64
    assert document["docker"]["pull_before_run"] is False


def test_cluster_launcher_mounts_model_api_key_file_without_value() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_api_key_host_path"] = "/etc/example/model-api-key"
    raw["mounts"]["model_api_key_container_path"] = "/run/secrets/example/model-api-key"
    config = EcsDeploymentConfig.from_dict(raw)

    options = generate_cluster_launcher_config(config, token="0123456789ab").document["docker"][
        "run_options"
    ]

    assert "--env=DASHSCOPE_API_KEY_FILE=/run/secrets/example/model-api-key" in options
    assert any(
        "/etc/example/model-api-key" in option and "readonly" in option for option in options
    )


def test_cluster_launcher_injects_torch_and_hf_home_from_model_cache_root() -> None:
    raw = valid_ecs_dict()
    raw["mounts"]["model_cache_root"] = "/mnt/shared/models/vipe"
    config = EcsDeploymentConfig.from_dict(raw)

    options = generate_cluster_launcher_config(config, token="0123456789ab").document["docker"][
        "run_options"
    ]

    assert "--env=TORCH_HOME=/mnt/shared/models/vipe/torch" in options
    assert "--env=HF_HOME=/mnt/shared/models/vipe/hf" in options
    assert "--env=MPLCONFIGDIR=/tmp/matplotlib" in options


def test_cluster_launcher_omits_model_cache_envs_when_unset() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    options = generate_cluster_launcher_config(config, token="0123456789ab").document["docker"][
        "run_options"
    ]

    assert not any(option.startswith("--env=TORCH_HOME=") for option in options)
    assert not any(option.startswith("--env=HF_HOME=") for option in options)


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_generic_cluster_launcher_uses_configured_worker_count(worker_count: int) -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=worker_count))

    document = generate_cluster_launcher_config(config, token="0123456789ab").document

    assert document["min_workers"] == worker_count
    assert document["max_workers"] == worker_count
    assert len(document["provider"]["worker_ips"]) == worker_count


def test_cpu_only_generic_cluster_omits_docker_gpu_runtime_and_custom_resources() -> None:
    config = EcsDeploymentConfig.from_dict(generic_ecs_dict())

    document = generate_cluster_launcher_config(config, token="0123456789ab").document
    docker = document["docker"]
    head_command = document["head_start_ray_commands"][1]

    assert not any(option.startswith("--env=TZ=") for option in docker["run_options"])
    assert all("--gpus" not in option for option in docker["head_run_options"])
    assert all("--gpus" not in option for option in docker["worker_run_options"])
    assert "--num-gpus=0" in head_command
    assert "--resources=" not in head_command


def test_cluster_launcher_yaml_is_deterministic_for_selected_identity_and_round_trips() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    first = generate_cluster_launcher_config(config, token="0123456789ab")
    second = generate_cluster_launcher_config(config, token="0123456789ab")

    assert first.to_yaml() == second.to_yaml()
    assert yaml.safe_load(first.to_yaml()) == first.document


def test_cluster_launcher_default_generation_selects_unique_job_identities() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    first = generate_cluster_launcher_config(config)
    second = generate_cluster_launcher_config(config)

    assert first.identity != second.identity
    assert first.document["cluster_name"] != second.document["cluster_name"]


def test_generated_yaml_contains_paths_but_no_embedded_credentials() -> None:
    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())

    rendered = generate_cluster_launcher_config(config, token="0123456789ab").to_yaml()

    assert "/etc/example/credentials.toml" in rendered
    assert "access_key:" not in rendered
    assert "secret_access_key:" not in rendered
    assert "registry_password:" not in rendered


@pytest.mark.parametrize("worker_count", [1, 2, 3])
def test_generated_document_is_accepted_by_pinned_ray_schema(worker_count: int) -> None:
    from ray.autoscaler._private.util import prepare_config, validate_config

    config = EcsDeploymentConfig.from_dict(generic_ecs_dict(worker_count=worker_count))
    document = generate_cluster_launcher_config(config, token="0123456789ab").document

    prepared = prepare_config(document)
    validate_config(prepared)

    assert prepared["provider"]["type"] == "local"
    assert prepared["max_workers"] == worker_count


@pytest.mark.parametrize("role", ["head", "worker"])
def test_pinned_ray_adds_exactly_one_host_network_option(role: str) -> None:
    from ray.autoscaler._private.docker import docker_start_cmds

    config = EcsDeploymentConfig.from_dict(valid_ecs_dict())
    generated = generate_cluster_launcher_config(config, token="0123456789ab")
    docker = generated.document["docker"]
    run_options = [*docker["run_options"], *docker[f"{role}_run_options"]]

    command = docker_start_cmds(
        config.ssh.user,
        docker["image"],
        {},
        docker["container_name"],
        run_options,
        generated.identity.cluster_name,
        "/home/clusterops",
        "docker",
    )

    assert "--network=host" not in command
    assert command.count("--net=host") == 1


def test_cluster_identity_rejects_unsafe_prefix_and_token() -> None:
    with pytest.raises(EcsDeploymentError, match="identity prefix"):
        create_cluster_identity("Invalid Prefix", token="0123456789ab")
    with pytest.raises(EcsDeploymentError, match="12 lowercase hex"):
        create_cluster_identity("roboflywheel", token="not-a-token!")
