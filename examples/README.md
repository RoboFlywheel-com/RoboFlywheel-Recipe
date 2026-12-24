# Examples

The public examples call `recipe.run()` through [run_minimal_pipeline.py](run_minimal_pipeline.py). You can use the same Recipe with different Deployments. The examples run independently of private repositories and test helpers.

## 1. Run an example

From the repository root, use the [locked development environment](../README.md#development-setup).

```bash
.venv/bin/python examples/run_minimal_pipeline.py \
  --recipe examples/config/<recipe>.yaml \
  --deployment examples/config/<deployment>.yaml \
  --execution-id <execution-id>
```

| Argument | Purpose |
| --- | --- |
| `--recipe` / `--deployment` | Required. Accepts local YAML files or HTTP/HTTPS URLs |
| `--execution-id` | Sets a stable execution identity. Run the same command again to resume or reuse results |
| `--modules` | Optional. Selects `govern.NAME`, `mix.NAME`, or `training.NAME`. Missing upstream modules are not run automatically |
| `--stage-file` | Repeatable. Passes a trusted external Stage file |
| `--configuration-timeout` | Timeout in seconds for reading HTTP configuration |

The script prints JSON on its last line with `execution_id`, `status`, `modules`, `receipts`, `manifests`, `training`, and `summary`. The exit code is 0 for success, 1 for execution or configuration errors, and 2 for argument errors. Read back artifacts using their official references.

## 2. Recipe and Deployment pairs

### Basic 208 with local Govern → Mix → Training

```bash
.venv/bin/python examples/run_minimal_pipeline.py \
  --recipe examples/config/basic_208_recipe.yaml \
  --deployment examples/config/basic_208_deployment.yaml \
  --execution-id basic-208
```

Leave `RAY_ADDRESS` unset for a local run. Expect 208 successful Episodes, 0 failures, 0 filtered Episodes, and 2,288 Training samples. Run the same command again and check for `training.preview=reused`, the same Receipt, and unchanged official artifacts. See the [Basic 208 configuration guide](config/README.md#basic-208-end-to-end).

### Remote Dataset input：ModelScope

```bash
.venv/bin/python examples/run_minimal_pipeline.py \
  --recipe examples/config/remote_input_modelscope_recipe.yaml \
  --deployment examples/config/remote_input_modelscope_deployment.yaml \
  --stage-file examples/operators/remote_input_probe.py \
  --execution-id remote-input-modelscope-v1
```

The public DROID data requires no credentials. A full run downloads many Episode Parquet files, so test with a smaller Dataset first. This example runs Govern and Mix only. See [Remote Dataset input](config/README.md#remote-dataset-input-oss-and-modelscope).

### Remote Dataset input：OSS

Before running, follow the [OSS configuration guide](config/README.md#remote-dataset-input-oss-and-modelscope) to replace the input URI, regional endpoint, and credential profile in the two YAML files. Install the OSS extra.

```bash
.venv/bin/python examples/run_minimal_pipeline.py \
  --recipe examples/config/remote_input_oss_recipe.yaml \
  --deployment examples/config/remote_input_oss_deployment.yaml \
  --stage-file examples/operators/remote_input_probe.py \
  --execution-id remote-input-oss-v1
```

All Workers must resolve the same external credential profile. The input is read-only, and artifacts are published to local POSIX storage by default.

### Docker with the same Basic Recipe and a container Deployment

See the [full Docker instructions](config/README.md#docker-build-and-run-the-same-python-script) for building the image and setting up persistent storage. Run this command once the `recipe-basic:local` image and `recipe-basic-208` volume are ready.

```bash
docker run --rm --shm-size=1g \
  -v "$PWD/examples:/workspace/examples:ro" \
  -v recipe-basic-208:/var/lib/roboflywheel/workspace \
  recipe-basic:local python examples/run_minimal_pipeline.py \
  --recipe examples/config/basic_208_recipe.yaml \
  --deployment examples/config/basic_208_docker_deployment.yaml \
  --execution-id basic-208-docker
```

Keep the same volume and rerun the command to verify reuse. A shared host directory may lack the local filesystem behavior that checkpoints require. Use a named volume as described in the full instructions.

## 3. Example test cases

### Basic 208

```bash
.venv/bin/python -m pytest -m ray tests/integration/test_public_basic_208.py -q
```

| Test case | What it checks |
| --- | --- |
| `test_public_208_example_publishes_and_reuses_all_artifacts[cli]` | Runs the CLI twice and reads back Governance, Catalog, Mix, and Training. Verifies 208 Episodes, 2,288 samples, reuse, and artifact identities |
| `test_public_208_example_publishes_and_reuses_all_artifacts[python]` | Performs the same checks with `run_minimal_pipeline.py` and calls the script from a separate working directory |

### Remote input probe

```bash
.venv/bin/python -m pytest -m ray tests/integration/test_remote_input_probe.py -q
```

| Test case | What it checks |
| --- | --- |
| `test_remote_input_probe_publishes_attributes_and_tag` | Runs the same external operator on two synthetic Episodes. Verifies actual Parquet columns, governance attributes and tags, visible Catalog columns, and Mix members |
| `test_remote_input_probe_rejects_empty_field_at_load` | Rejects an empty `field` at load time, exits with code 1, and reports that a non-empty string is required |

These tests verify the public contract on local synthetic data. **Real OSS and ModelScope require separate acceptance checks.**

### Docker CLI

```bash
.venv/bin/python -m pytest tests/unit/cli/test_docker.py -q
```

`test_create_cli_prints_explicit_commands` checks argument passing for `create` and the printed context, build, and run commands. The test stops before image build or container execution. To validate Docker, use an available daemon, run the commands in the previous section, and read back the artifacts from the container.

See the [model assets guide](../docs/guides/model-assets.md) and [operator catalog](../docs/reference/operators.md) for model and GPU settings. ECS, GPUs, multiple nodes, and real external storage each require separate acceptance checks in their target environments.
