# Config examples

Two runnable public examples share this directory: the Basic 208 end-to-end demo and the remote Dataset input probe. Both run through the public CLI or `recipe.run()`; the synthetic path needs no private repository, credentials, model weights or cloud services.

## Basic 208 end-to-end

Two checked-in synthetic LeRobot datasets (206 + 2 Episodes) exercise the real `video_quality` and `action_trajectory_quality` Operators, Governance/Catalog publication, Mix, Evo Training delivery and same-execution reuse. From the repository root with the [locked development environment](../../README.md#development-setup):

```bash
.venv/bin/python -m recipe.cli.run \
  --config examples/config/basic_208_recipe.yaml \
  --deployment examples/config/basic_208_deployment.yaml \
  --execution-id basic-208
```

Leave `RAY_ADDRESS` unset for a local runtime. Expect `status=executed` with 208 succeeded, 0 failed, 0 filtered. Published artifacts under `outputs/basic_208/publication/`:

- `datasets/*/meta/roboflywheel/governance/*.parquet`: 206 + 2 Governance rows with real video/trajectory quality outputs.
- `collections/*/roboflywheel/catalogs/*/generations/*/catalog-*.parquet`: 206 + 2 Catalog rows with quality scores and frame counts.
- `manifests/roboflywheel/manifests/by-digest/*/manifest.parquet`: 208 unique Episodes, source ordinals 206 / 2, weights 0.7 / 0.3 in the adjacent receipt.
- `training_samples/consumer/deliveries/*/delivery.json` and its referenced Evo library: 2,288 samples; action windows `(3, 2)` and `(3, 7)`.

Repeat the identical command to verify finalized reuse: `training.preview=reused`, same receipts, unchanged artifacts. The maintained acceptance test runs the CLI and Python entry points twice in isolated directories and reads back every artifact:

```bash
.venv/bin/python -m pytest -m ray tests/integration/test_public_basic_208.py -q
```

See [the data description](../data/synthetic_208/README.md) for provenance and dimensions. Other operator, multi-pass, RFW/Trace, model and external-storage paths are not implied by this example.

## Compare three mixtures

After Basic 208 finishes, keep the same execution ID. Save these two additional Mix definitions as `mixtures.yaml` at the repository root. They read the existing Catalogs, so only Mix needs to run.

```yaml
recipe:
  name: basic_208
  schema_version: "1.0"
mixes:
  pusht_only:
    sources:
      - use: pusht
        where: {column: frame_count, op: ge, value: 1}
        weight: 1.0
  balanced:
    sources:
      - use: pusht
        where: {column: frame_count, op: ge, value: 1}
        weight: 0.5
      - use: sample
        where: {column: frame_count, op: ge, value: 1}
        weight: 0.5
```

```bash
.venv/bin/recipe-run \
  --config mixtures.yaml \
  --deployment examples/config/basic_208_deployment.yaml \
  --execution-id basic-208 --modules mix.balanced mix.pusht_only
```

Read the [Manifests and Receipts](../../docs/guides/mix.md#3-read-back-the-manifest-and-receipt) under the same execution. Expect the following results.

| Mix | Episodes from `pusht` | Episodes from `sample` | Sampling weights |
| --- | ---: | ---: | --- |
| `pretrain_base` | 206 | 2 | 70% / 30% |
| `pusht_only` | 206 | 0 | 100% / 0% |
| `balanced` | 206 | 2 | 50% / 50% |

`balanced` retains the same members as `pretrain_base`. The training sampler applies the new weights. To prepare another delivery, give Training a new name and bind it to the new Mix. See [execution and recovery](../../docs/guides/operation.md) for changes that require a new execution ID.

### Read the original delivery in Python

Run this from the repository root with `.venv/bin/python`.

```python
from contextlib import closing

from recipe import run
from recipe.training.local_samples import LocalTrainingSamples

result = run(
    recipe="examples/config/basic_208_recipe.yaml",
    deployment="examples/config/basic_208_deployment.yaml",
    execution_id="basic-208",
)
delivery = result.training["training.preview"]["consumer_delivery"]
with closing(LocalTrainingSamples(delivery["manifest_path"])) as samples:
    print(len(samples), samples[0]["dataset_key"])  # 2288 pusht
```

The three-frame action windows have shapes `(3, 2)` for `pusht` and `(3, 7)` for `sample`. See [Training bindings](../../docs/reference/recipe.md#trainingname) and [delivery formats](../../docs/reference/training-delivery.md) for the field mappings and storage layout.

## Remote Dataset input: OSS and ModelScope

Proves remote LeRobot v2.1 input end to end: discovery, metadata and per-Episode Parquet download through the storage layer, Govern by an external Operator, publication and a Mix manifest. The Operator [`remote_input_probe.py`](../operators/remote_input_probe.py) (submitted with `--stage-file`) reads one real Parquet column per Episode (default `timestamp`), records `probe_frame_count` / `probe_duration_seconds` and adds the `remote_input_probed` tag. It never decodes video and loads no models, so per-Episode cost stays at one small Parquet file. There is no Training module: sample delivery at remote-Dataset scale is a separate, deliberately sized decision.

ModelScope reads the public `RoboFlywheel/DROID` Dataset (~95,600 Episodes, no credentials):

```bash
.venv/bin/python -m recipe.cli.run \
  --config examples/config/remote_input_modelscope_recipe.yaml \
  --deployment examples/config/remote_input_modelscope_deployment.yaml \
  --stage-file examples/operators/remote_input_probe.py \
  --execution-id remote-input-modelscope-v1
```

A full-DROID run downloads every Episode Parquet (tens of GB in aggregate); run it on a cluster or point the Reader `paths` at a smaller Dataset first. Mutable revision resolution needs git on the Driver; pin `options.commit` for reproducibility or when git is unavailable.

OSS: [`remote_input_oss_recipe.yaml`](remote_input_oss_recipe.yaml) and [`remote_input_oss_deployment.yaml`](remote_input_oss_deployment.yaml) are templates — replace `oss://your-bucket/path/to/lerobot-dataset` in both files, set `options.endpoint` to your bucket's region, install the OSS extra (`pip install '.[oss]'`), and create the `oss_dev` credential profile per the [storage guide](../../docs/guides/storage.md) (`ROBOFLYWHEEL_CREDENTIALS_FILE`). The source is read-only; publication stays on local POSIX storage. Every Worker must resolve the same credential profile.

Read back through the module `result.json` references ([operation guide](../../docs/guides/operation.md)): Governance must contain both `probe_frame_count` and `probe_duration_seconds`; Catalog contains `probe_frame_count` (the duration is not Catalog-visible by default). The Mix manifest must cover the same Episode set. The maintained contract test runs the same operator and Recipe shape on the synthetic Dataset:

```bash
.venv/bin/python -m pytest -m ray tests/integration/test_remote_input_probe.py -q
```

Real OSS/ModelScope acceptance requires the actual service environment and is not part of the default test gate.

## Python script: choose a Recipe and a Deployment

[run_minimal_pipeline.py](../run_minimal_pipeline.py) calls the public `recipe.run()` API; both arguments are required:

```bash
python examples/run_minimal_pipeline.py \
  --recipe examples/config/basic_208_recipe.yaml \
  --deployment examples/config/basic_208_deployment.yaml \
  --execution-id basic-208
```

It also accepts HTTP/HTTPS YAML URLs, `--modules govern.NAME mix.NAME training.NAME`, repeated `--stage-file`, and `--configuration-timeout`. Local YAML paths inside each configuration resolve relative to that file; script arguments relative to the working directory. The final stdout line is a JSON object with `execution_id`, `status`, `modules`, `receipts`, `manifests`, `training` and `summary`; success exits 0, execution/configuration errors exit 1, invalid arguments exit 2. The script runs by absolute path outside the repository with Recipe installed. Read back the artifacts before declaring the task complete. To customize `training.preview`, follow the [Training fields](../../docs/reference/recipe.md), align bindings with the data, and select a new Training module only after its upstream Mix has committed. Read deliveries with the [Training guide](../../docs/guides/training.md) and [delivery reference](../../docs/reference/training-delivery.md).

## Docker: build and run the same Python script

Requires a running local Docker daemon and network access. [docker.yaml](docker.yaml) builds the environment; [basic_208_docker_deployment.yaml](basic_208_docker_deployment.yaml) binds container paths at execution time. From the repository root with the development environment activated:

```bash
recipe-docker create --config examples/config/docker.yaml --build-wheel \
  --output outputs/basic_208_docker_context
docker build --tag recipe-basic:local outputs/basic_208_docker_context
```

The context output must be empty or absent. `--build-wheel` builds the current source into a wheel; use `--wheel /path/to/package.whl` for an already built one, or `recipe-docker build` to combine generation and construction. [docker-constraints.txt](docker-constraints.txt) pins Ray 2.58.0, required by the Run resource-admission contract; the latest version is not sufficient.

```bash
docker volume create recipe-basic-208
docker run --rm --shm-size=1g \
  -v "$PWD/examples:/workspace/examples:ro" \
  -v recipe-basic-208:/var/lib/roboflywheel/workspace \
  recipe-basic:local python examples/run_minimal_pipeline.py \
  --recipe examples/config/basic_208_recipe.yaml \
  --deployment examples/config/basic_208_docker_deployment.yaml \
  --execution-id basic-208-docker
```

The image runs as UID/GID 10001. Driver work state/checkpoints require a persistent local filesystem: use the named volume (Docker Desktop/Colima host-directory shares such as virtiofs do not qualify) and keep it for recovery. Do not pass a host `RAY_ADDRESS`; the example starts local Ray inside the container. Expected results match the 208 example: publication under `/var/lib/roboflywheel/workspace/publication/`, module results under `.../executions/basic-208-docker/`. Repeat the identical command with the same volume to check finalized reuse; compare business content and source counts across environments rather than Receipt digests.

For a host-side preview, export to a new directory through a temporary non-running container (`docker create` with the volume, `docker cp` of `publication/` and `executions/`, then `docker rm`). The export is a preview copy: formal references still use container paths, and `LocalTrainingSamples` readback runs in a container with the same mounts. Mount additional input/model/credential directories as needed for another task; every configured path must exist inside the container. Container image builds, actual container runs, and ECS/GPU/multi-node runs are separate validation scopes.
