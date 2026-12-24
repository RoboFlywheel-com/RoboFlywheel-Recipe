# Static Ray clusters on ECS

The ECS entry point generates Ray Cluster Launcher configuration for one Head and at least one homogeneous Worker. It can run preflight checks and a complete up/verify/exec/down lifecycle. It uses existing ECS hosts. Cloud node creation and autoscaling are outside its scope.

Use the same business Recipe. Pass ECS configuration to its separate loader and use a runtime Deployment as described in the [field reference](../reference/deployment.md). Keep `ecs` out of that Deployment.

## 1. Minimal configuration

Create a separate `ecs.yaml`. Use the structure below and replace addresses, key paths, the image digest, and software versions with actual values. The example itself creates no hosts or connections.

```yaml
ecs:
  schema_version: '2'
  cluster_name_prefix: recipe-demo
  ssh:
    user: clusterops
    private_key_path: /home/clusterops/.ssh/id_ed25519
  nodes:
    head_ip: 10.20.0.10
    worker_ips: [10.20.0.11]
  image:
    reference: registry.example.com/recipe/core@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    pull_before_run: true
  software:
    architecture: x86_64
    python_version: '3.12'
    ray_version: 2.58.0
    recipe_version: 0.1.0.dev1
  mounts:
    nas_root: /mnt/shared
    head_checkpoint_root: /data/recipe-demo
    head_catalog_root: /data/recipe-demo-catalogs
    worker_data_root: /data/recipe-demo/worker
  shared_paths:
    run_root: /mnt/shared/workspace
    diagnostics_root: /mnt/shared/diagnostics
  ray:
    head_cpus: 4
    worker_cpus: 8
    head_object_store_mib: 2048
    worker_object_store_mib: 2048
    head_shm_mib: 3072
    worker_shm_mib: 3072
```

Set `worker_data_root` to a child of `head_checkpoint_root`. The Head container mounts only the checkpoint and Catalog roots. The Driver must see the Worker directory through the parent mount, or the run fails with PermissionError. See [section 6](#6-mount-worker_root-so-the-driver-can-see-it).

The loader also accepts a standalone mapping without the outer `ecs:` key. With that key, it reads only the `ecs` section. `recipe-run` still needs the separate runtime Deployment.

### Deployment policies

Recipe ships without built-in production profiles. For existing named deployments, move the profile definition and its validation into the consuming application. Pass a trusted `EcsDeploymentProfile` as `profile_policy=` to `load_ecs_deployment_config` or `EcsDeploymentConfig.from_dict`. A missing or mismatched policy for a named deployment fails at load time. An unnamed deployment ignores the supplied policy.

The policy's `complete(raw)` returns a mapping with the same profile name before schema decoding. Its `validate(config)` rejects invalid normalized values with `EcsDeploymentError`. Both callbacks must be free of external side effects. The launcher appends `checks(config, target)` to each host's preflight plan. These are trusted SSH commands supplied by Python code. Keep secrets out of commands. Optional `container_timezone` sets the container's IANA timezone and `worker_gpu_model` requires exactly the configured number of Worker GPUs, each matching the literal model at whitespace or string boundaries.

Named deployments default to cluster expectation schema 2. Upgrade the launcher and Head verifier together. Set `expectation_schema_version="1"` only for a legacy Head that already enforces the same named policy internally. Older verifiers ignore the extra model field. The current verifier rejects named payloads missing that field. Only the profile name and model constraint travel with the generic expectation. Unnamed deployments retain schema 1. Lifecycle progress timestamps use UTC.

## 2. Fields and constraints

Every section rejects unknown fields. Paths must be normalized absolute POSIX paths without `..`, whitespace, or commas.

| Field | Required | Constraints and defaults |
| --- | --- | --- |
| `schema_version` | Yes | String `'1'` or `'2'`. Use `'2'` for new configurations |
| `cluster_name_prefix` | Yes | Starts with a lowercase letter and matches `[a-z][a-z0-9-]{0,31}` |
| `ssh.user` | Yes | Dedicated lowercase, non-root POSIX user |
| `ssh.private_key_path` | Yes | Absolute path to the key on the launcher host. Include only the path |
| `nodes.head_ip/worker_ips` | Yes | Distinct RFC1918 private IPv4 addresses. At least one Worker |
| `image.reference` | Yes | A registry image must use a lowercase `@sha256:<64-character-digest>`. A preloaded local `sha256:<64-character-id>` also works |
| `image.pull_before_run` | No | Defaults to `true`. Set to `false` for a local image ID |
| `software` | Yes | `architecture=x86_64\|aarch64`, with explicit `python_version`, `ray_version`, and `recipe_version` |
| `profile` | No | Name of a caller-supplied policy. Omit for a generic configuration |
| `mounts`, `shared_paths`, `ray` | See below | Storage, shared paths, and Ray resources |

### Mounts and shared paths

| Field | Required or default | Constraints |
| --- | --- | --- |
| `mounts.nas_root` | `null` | Actual shared NAS root. Cannot be `/` |
| `mounts.head_checkpoint_root` | Yes | Head-local disk with no NAS overlap |
| `mounts.head_catalog_root` | `catalogs` next to the checkpoint root | Head-local disk with no overlap with NAS or the checkpoint root |
| `mounts.worker_data_root` | Yes | Worker-local disk with no NAS overlap. Must be under `head_checkpoint_root` (see section 6) |
| `credentials_host_path` | `/etc/roboflywheel/credentials.toml` | Host credential file. Keep it off NAS |
| `credentials_container_path` | `/run/secrets/roboflywheel/credentials.toml` | Container credential path. Keep it outside the data mounts |
| `model_api_key_host_path/container_path` | `null` | Set both paths together, outside data mounts and separate from OSS credential paths |
| `model_cache_root` | `null` | Must be under `nas_root` when NAS is configured. Keep credentials inaccessible from it |
| `shared_paths.run_root/diagnostics_root` | Derived from NAS or the Head-local root | Two distinct absolute paths. When NAS is configured, both must be under it and visible on every node |

Use local storage for Head checkpoints, Catalogs, and Worker data. For multi-pass Task state that needs NAS spill, configure `runtime.multipass_state` separately in the runtime Deployment. See [resource sizing](resource-sizing.md#multi-pass-task-state-and-nas-spill).

### Ray resources

| Field | Default | Constraints |
| --- | --- | --- |
| `head_cpus/worker_cpus` | `4/1` | Positive integers |
| `head_gpus/worker_gpus` | `0/0` | Non-negative integers. Hosts and containers must have the corresponding GPUs |
| `head/worker_object_store_mib` | `2048` | Positive integer MiB values for schema `'2'` |
| `head/worker_shm_mib` | `3072` | Positive integer MiB values for schema `'2'`, greater than the corresponding object store sizes |
| `gcs_port/dashboard_port` | `6379/8265` | Valid and distinct ports |
| `min_worker_port/max_worker_port` | `10002/19999` | Range must exclude the GCS and dashboard ports |
| `head_resources` | `{}` | Positive custom resource values. Ray reserved names and the `node:` prefix are unavailable |

Schema `'1'` uses `head/worker_object_store_bytes` and `head/worker_shm_bytes`. Schema `'2'` uses the corresponding `_mib` fields. Use only the fields for your schema.

## 3. Credentials

ECS configuration rejects common credential fields recursively, including access keys, secrets, passwords, and tokens. Supply OSS credentials through the file mounts above and model API keys through a separate pair of paths. Keep credential values out of YAML, images, command arguments, and logs. See the [storage and credentials guide](storage.md) for the file format.

## 4. Generate, preflight, and run

```python
from recipe.deployment.ecs import (
    generate_cluster_launcher_config,
    load_ecs_deployment_config,
)

config = load_ecs_deployment_config("ecs.yaml")
launcher = generate_cluster_launcher_config(config)
print(launcher.to_yaml())
```

Loading and generation establish no SSH, Docker, or Ray connections. The later entry points have different side effects.

- `build_ecs_preflight_plan(config)` only generates a check plan. `execute_ecs_preflight(config)` connects to real nodes over SSH and checks architecture, Docker, rsync, filesystems, image software identity, GPUs, and other requirements. It may pull the image.
- `run_ecs_job(config, application_command, verifier=run_ecs_cluster_verifier)` runs PREFLIGHT → WRITE_CONFIG → UP → VERIFY → EXEC → DOWN. The application command runs through `ray exec` and uses container paths. Keep credentials out of its arguments.
- After UP, a SIGINT, SIGTERM, or execution failure triggers an attempt to clean up with DOWN. `result.application_returncode` stores the application exit code. Check structured lifecycle exceptions for deployment, verification, or cleanup failures even if the process has exited.

You can also verify the real cluster with `recipe-verify ecs-cluster --expectation-base64 <value>`. Generate `<value>` from the same configuration.

```python
from recipe.deployment.ecs import (
    build_ecs_cluster_expectation,
    encode_ecs_cluster_expectation,
)

value = encode_ecs_cluster_expectation(build_ecs_cluster_expectation(config))
```

Configuration parsing, preflight, cluster verification, and business artifact readback establish different facts. Report ECS acceptance only after actual execution and artifact readback. Use `EcsLifecycleTimeouts` to set timeouts by phase. See [section 8](#8-run-end-to-end-and-read-back-results) for the verification window on larger clusters.

## 5. Before running

Check the following before launch. These are common causes of first-run failures.

| Item | Requirement | How to verify |
| --- | --- | --- |
| Launcher host | Must have passwordless SSH access to the **private IP addresses** of the Head and all Workers. If your machine can reach only the public entry point, run the launcher on the Head | Run `ssh -o BatchMode=yes -i <key> <user>@<private-ip>` for every node |
| Launcher environment | The launcher host needs the Ray CLI matching the installed Ray package and Recipe. If the Head host lacks packages, use a separate venv and leave system Python intact | Run `ray --version`. On Debian or Ubuntu without `python3-venv`, create the environment with `python3 -m venv --without-pip`, then bootstrap with host `python3 -m pip --python <venv>/bin/python install pip` |
| SSH key | The key from Head to Worker may differ from the key from your machine to Head. Set `ssh.private_key_path` to the key available on the launcher host | Test the candidate key on each Worker |
| Image distribution | The same image must exist on **every** node. For a preloaded image, use the full `sha256:<image-id>` and `pull_before_run: false` | Check the ID with `docker images --no-trunc` on each node |
| Software identity | `software` declarations must match versions inside the image. Use Python major.minor | Run `python3 -c "import importlib.metadata as m; ..."` inside the image |
| Credential file | `credentials_host_path` must exist on all nodes and be readable by the container UID | Run `ls -l` on each node and match the container UID (`docker inspect … User`) to the host owner |
| Directories and permissions | Create writable Head checkpoint and Catalog and Worker data directories in advance. **The NAS root must be writable by the container UID**. If needed, use a writable child as `nas_root` | Test writes with `touch` as the runtime user. Check that `shared_paths` are under `nas_root` |

## 6. Mount worker_root so the Driver can see it

The Driver runs in the Head container and accesses `paths.worker_root`. The Head container mounts only the checkpoint and Catalog roots. If the Worker directory is outside those mounts, the run fails with PermissionError. Use a parent directory for the Head checkpoint mount, put Worker data below it, and put the Catalog in a sibling directory to avoid overlap.

```yaml
mounts:
  head_checkpoint_root: /data/<work>          # Parent of checkpoints/ and worker/
  head_catalog_root: /data/<work>-catalogs    # Sibling outside the checkpoint and NAS roots
  worker_data_root: /data/<work>/worker       # Worker-local disk, visible on Head through the parent mount
```

In the runtime Deployment, put `paths.local_root` under `head_checkpoint_root` (for example, `/data/<work>/checkpoints/driver`), and set `paths.worker_root` to `worker_data_root`. **Worker scratch must be node-local.** The framework rejects NAS scratch with "Work media requires node-local scratch". Fix visibility with the mount layout above.

## 7. Run alongside an existing Ray cluster

If the nodes already host a Ray cluster, you can change `ray.gcs_port` and `ray.dashboard_port` and exclude both from the Worker port range. **Other port conflicts are still possible.** Ray's dashboard agent also listens on 52365 by default. The current ECS schema and generated command do not override it. If 52365 is occupied, use different nodes or isolate processes or network namespaces. Use `ss -ltn` to check all listening ports first. Running two clusters together has not been validated.

## 8. Run end to end and read back results

1. **Put data and configuration on NAS.** Store the input Dataset, Recipe, and Deployment on NAS paths visible inside the Head container. Use absolute paths in the Recipe reader's `paths`. You can copy the public `examples/run_minimal_pipeline.py` to the same NAS directory. The image may contain a different version of the code and examples. Verify that the version inside the image can parse the configuration first. Import `from recipe.loader import load_recipe` and `from recipe.deployment.configuration import DeploymentProfile`, then call `load_recipe(...)` and `DeploymentProfile.from_dict(...)`.
2. **Run preflight on its own first.** Start the lifecycle only after all checks pass. `run_ecs_job` runs preflight again. Duration depends on node count, networking, image, and cold start.
3. **Measure on the actual cluster and set timeouts.** `verify_seconds` must allow all Workers to join and complete probes. The default may be too short. Sample settings are `up_seconds=1800`, `verify_seconds=600`, and `down_seconds=600`. Use actual measurements for sizing.

```python
from recipe.deployment.ecs import (
    EcsLifecycleTimeouts,
    load_ecs_deployment_config,
    run_ecs_cluster_verifier,
    run_ecs_job,
)

config = load_ecs_deployment_config("ecs.yaml")
result = run_ecs_job(
    config,
    ["python3", "/mnt/<nas>/<work>/run_pipeline.py",
     "--recipe", "/mnt/<nas>/<work>/recipe.yaml",
     "--deployment", "/mnt/<nas>/<work>/deployment.yaml",
     "--execution-id", "cluster-demo-v1"],
    verifier=run_ecs_cluster_verifier,
    timeouts=EcsLifecycleTimeouts(up_seconds=1800.0, verify_seconds=600.0, down_seconds=600.0),
)
print(result.application_returncode, result.cleanup_returncode)
```

4. **Run the application command inside the Head container.** Use container paths that match the host mounts. If it fails, check application output first to distinguish configuration and cluster errors.
5. **Read back artifacts.** Follow official references from each module's `result.json` (see the [operation guide](operation.md#3-read-back-artifacts-and-diagnose-failures)) to inspect Governance, Catalog, Manifest, and Training samples. Use the consumer API supported by Recipe inside the image, such as `LocalTrainingSamples` (`from recipe.training.local_samples import LocalTrainingSamples`).
6. **Use the right identity when rerunning.** `paths.*` and other fields outside the resume allowlist require a new execution ID after a change. See the [operation guide](operation.md#deployment-fields-you-can-change-when-resuming) for the full list. The lifecycle handles DOWN cleanup after failed attempts. Check for leftover containers with the same name before rerunning.
