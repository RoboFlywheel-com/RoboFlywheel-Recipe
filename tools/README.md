# CLI and development tools

Start with the [operations guide](../docs/guides/operation.md), then choose one of the seven registered commands below. Run each command or subcommand with `--help` for the full list of options and their default values. Only commands that explicitly support `--json` accept it. Selecting JSON output does not make a command read-only or enable a dry run.

| CLI | What it does | Inputs and outputs |
| --- | --- | --- |
| `recipe-run` | Runs a full Recipe or selected Govern, Mix, and Training modules. Resumes work and reuses results when the rules allow. | Recipe + Deployment → Execution status, Receipts, and artifact references |
| `recipe-verify` | Checks the environment, pipeline, cluster, Dataset, or storage. | Subcommand configuration or target → check results or a qualification receipt |
| `recipe-status` | Reports or watches a Run's progress, health, and error summary. | Run ID + work root or status file → status in text or JSON |
| `recipe-logs` | Displays, filters, or follows structured logs for a Run. | Run ID + work root or log manifest → one JSON record per line |
| `recipe-diagnose` | Inspects and locates evidence, freezes snapshots, collects archives, compares Runs, creates replay manifests, and records diagnoses. | Run, Incident, or report → evidence summary, manifest, or files |
| `recipe-repro` | Replays a bounded set of Episodes from a replay manifest. | ReproManifest + new Run ID → environment differences and replay results |
| `recipe-docker` | Creates a Docker build context and optionally builds an image. | Docker configuration + wheel or source code → context, build and run commands, and image name when applicable |

Use `recipe-run --help` for top-level options and `recipe-verify storage --help` for a subcommand. Check which flags each command accepts. The [Recipe](../docs/reference/recipe.md) and [Deployment](../docs/reference/deployment.md) references describe the configuration fields. This guide covers invocation, outputs, and side effects.

## 1. Run a Recipe

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml --execution-id demo-v1
```

Supply a complete Recipe and Deployment. Each can be a local YAML file or an HTTP or HTTPS URL that serves YAML directly. The CLI prints the `execution_id`, status, module results and Receipts, and any Manifest or Training references. It exits with 0 on success and a nonzero code on failure. Execution writes workspace files and artifacts, prepares the declared models, and starts or connects to the backend specified in the Deployment.

| Option | Purpose |
| --- | --- |
| `--config recipe.yaml --deployment deployment.yaml` | Both are required. The first specifies the workload and the second specifies the execution environment. |
| `--execution-id demo-v1` | Set the ID for a new Execution or resume an existing one. Omitting it generates a new ID. |
| `--modules govern.<name> mix.<name> training.<name>` | Run only the listed modules. Missing upstream results are not recomputed automatically. |
| `--set path=value` | Override an existing Recipe field. Repeat for multiple overrides. You cannot add fields with this option. |
| `--stage-file user_score.py` | Supply a trusted single-file Operator. Repeat for additional files. |
| `--configuration-timeout 60` | Set the socket timeout in seconds for HTTP configuration reads. The job itself has no time limit from this option. |

In Python, import the same service with `from recipe import run` and call `run("recipe.yaml", "deployment.yaml", execution_id="demo-v1", modules=["mix.variant"])`. If the configuration changes, follow the module freezing rules and use a new module name or Execution. Successful results cannot be overwritten.

You can also run the [general-purpose Python script](../examples/run_minimal_pipeline.py) with `python examples/run_minimal_pipeline.py --recipe recipe.yaml --deployment deployment.yaml --execution-id demo-v1`. The script takes an explicit Recipe and Deployment, accepts `--modules`, repeated `--stage-file` options, and `--configuration-timeout`, and prints the result as JSON on the last line. See the [example instructions](../examples/config/README.md) for running from source or in Docker. The script does not accept the CLI's `--set` option.

## 2. Check prerequisites and artifacts with recipe-verify

| Subcommand and main options | Output and scope | Side effects and limits |
| --- | --- | --- |
| `env` | Reports PASS or FAIL for Python, Ray, PyArrow, ffmpeg, and the Ray CLI. | Installs nothing. It does not check every model dependency or certify the Ray patch version for a Run. The example pins Ray 2.58.0 through build constraints. |
| `pipeline --config govern.yaml` | Compiles the plan and reports Dataset, Episode, frame, and Task counts. Accepts repeated `--stage-file` and `--set` options. | Takes a single Govern configuration, binds components, and enumerates LeRobot inputs without starting Ray. It reads input data and does not perform a full Recipe or Mix preflight. |
| `cluster` | Reports the connected cluster's identity, nodes, resources, and remote probe results. | Starts or connects to Ray. |
| `ecs-cluster --expectation-base64 <value>` | Checks cluster membership, resources, and software identity. | The ECS launcher generates the expected values. This check contacts the live cluster. |
| `dataset <dataset-directory> --run-id <ID>` | Checks a local LeRobot v2.1 Dataset and the Run's Governance Sidecar. Choose `--format parquet` (default) or `--format jsonl`. | Checks only the specified Dataset and artifacts. It does not measure algorithm accuracy. |
| `storage --deployment deployment.yaml --store <name>` | Reports the Store's qualification result, probe location, and qualification receipt. | Requires a registered qualifier. Writes and retains probe objects. |
| `governance-storage --deployment deployment.yaml --store <name>` | Publishes and reads back a Sidecar, checks replacement, and verifies that multiple Runs can coexist. | Writes probe artifacts. The check covers storage only, so the full Recipe still needs verification. |

For remote storage, supply a user-owned TOML file with `--credentials-file` or set `ROBOFLYWHEEL_CREDENTIALS_FILE`. A failed command returns a nonzero exit code and reports the reason. After the configuration parses, verify execution and the resulting artifacts separately. See the [implementation](../recipe/cli/verify.py).

## 3. Inspect Run status and logs

```bash
recipe-status --run-id <Run-ID> --run-root <work-root> --json
recipe-logs --run-id <Run-ID> --run-root <work-root> --tail 50
```

Both commands read only the specified Run. Use the Run ID from the execution output. It usually identifies a Govern Run and differs from the outer Execution ID. Use `recipe-status --watch` for live status or `recipe-logs --follow` to follow logs. Filter logs by `--stage`, `--task-id`, or `--failure-signature`. The log reader limits how much it scans, so the output may omit native Worker logs.

| Command | Other common options and output |
| --- | --- |
| `recipe-status` | `--status-file` selects the status file. `--interval` sets the refresh interval in seconds. `--stalled-after` sets how many seconds without workload progress count as a stall. `--json` includes status and recent errors. |
| `recipe-logs` | `--manifest-file` selects the log manifest. `--tail` sets the record count. `--max-scan-bytes` limits the data scanned. `--interval` sets the polling interval in seconds when following logs. Output is always JSON Lines, so there is no `--json` flag. |

An exit code of 0 from `recipe-status` means the status read succeeded. The job may still be running or may have failed. Check `outcome`, `health`, and any errors. The `--watch` command stops when it observes a terminal Run state.

Once a multi-pass Run partitioned by Dataset freezes its inputs, `recipe-status` shows separate progress lines for Pass 1, Converge, and Pass 2. JSON output includes the optional `multipass_progress` field. Each phase distinguishes restored Episodes (`restored_episodes`) from Episodes processed during this attempt (`processed_episodes`). Phases can overlap, so do not add their counts. Top-level `progress` tracks only the final Pass 2. Verify publication separately. If you see only a module's `running` status, check that you are reading `runs/<Run-ID>/status.json` instead of the Execution status file.

## 4. Diagnose and replay a Run

All seven `recipe-diagnose` subcommands accept `--run-root`. All except `record` accept `--json`. The diagnostic tool itself makes no model calls.

| Subcommand | Required options | Behavior and limits |
| --- | --- | --- |
| `inspect` | `--run-id <ID>` | Reads evidence status, Incidents, and missing items without writing files. |
| `locate` | `--run-id <ID>` | Reads and prints a bounded diagnostic slice. Select an Incident with `--incident-id` and set the time window with `--pre-seconds` and `--post-seconds`. Limit reads with `--max-log-bytes`, `--max-log-records`, `--max-log-sources`, and `--max-error-records`. |
| `snapshot` | `--run-id <ID>` | Freezes persisted evidence in an Incident file. Use `--incident-id` to set the ID and `--max-window-bytes` to limit the size. |
| `collect` | `--run-id <ID> --output evidence.tar.gz` | Writes a portable evidence archive. Use `--max-total-bytes` to limit the combined size of source files. |
| `compare` | `--baseline-run <old-ID> --candidate-run <new-ID>` | Performs a read-only comparison of environments, Stages, resources, and failure evidence. It does not compare Mix manifest membership. |
| `slice` | `--run-id <ID> --incident-id <Incident>` | Writes a ReproManifest. Supply `--recipe govern.yaml` to include an executable recipe. Use `--output` to save an additional copy. Check `replayable` and any missing items before replay. |
| `record` | `--slice-manifest slice.json --report report.json` | Validates a diagnostic slice and report, then appends the report as a non-authoritative assessment. The original Run facts remain intact. |

The following minimal replay command executes the workload and writes new artifacts. Choose a Run ID different from the original.

```bash
recipe-repro --manifest repro-manifest.json --run-id replay-v1 --deployment deployment.yaml
```

Both `--manifest` and `--run-id` are required. Use `--deployment` to supply the execution policy, `--extension-root` to locate the external Stage package frozen in the original Execution, `--governance-scratch-root` to set the Driver's local scratch directory, and `--credentials-file` to specify an external credentials file.

`recipe-repro --json` changes only the preflight report format. The replay still runs. A replay timeout returns exit code 124. Other failures return a nonzero code. Record missing evidence or unavailable sources as gaps and leave the root cause unconfirmed. See the [diagnostics](../recipe/cli/diagnose.py) and [replay](../recipe/cli/repro.py) implementations.

## 5. Docker and extensions

The built-in generator accepts schema v1 and the schema v2 `cpu` variant.
To use an existing `variant: gpu` configuration, run the generator supplied
by the environment owner. Recipe no longer ships a GPU toolchain or the
`GpuDockerConfig` and `SourceChannels` classes. GPU scheduling and Operator
runtime declarations remain available.

CPU configurations may omit `sources` or pass `sources: {}`. Remove nonempty
legacy `sources` from CPU templates. For Python and Hugging Face mirrors use
the top-level `pip_index_url` and `huggingface_endpoint` fields. Keep settings
such as `github_proxy` and wheel download URLs in a variant that handles them.

Python integrations can pass a `variants` mapping to `load_docker_context_config`,
`create_docker_context`, or `build_docker_image`. A trusted factory receives
the validated common configuration and the YAML mapping. It validates its
variant section and optional `sources`, then returns a `DockerBuildPlan`.
Set `gpu_runtime=True` to select GPU Stage requirements. The YAML file cannot
load Python factories. Unregistered variants fail before context creation.

In a schema v2 build plan, `environment["python"]` selects the builder's
`pythonX.Y` executable. Use a string from `"3.10"` through `"3.13"`. Omitting
the key selects `python3.12`. Supply matching Python installations in the
builder and runtime images. The runtime stage applies `runtime_copies`
before extension validation and model prewarming, so `prepare()` can read
files copied from the builder.

| Subcommand | Example | Output and side effects |
| --- | --- | --- |
| `create` | `recipe-docker create --config docker.yaml --wheel package.whl --output context` | Writes the build context and prints `context`, `build_command`, and `run_command` without invoking a Docker build. |
| `build` | `recipe-docker build --config docker.yaml --wheel package.whl --output context` | Creates the context, invokes Docker to build the image, and also prints `image`. It leaves the generated run command for you to execute. |

Both subcommands require `--config` and `--output`. The output directory must be empty. Use either `--build-wheel` to build a wheel from the current source tree or `--wheel` to supply one. Repeat `--stage-file` to explicitly package trusted external Operators. See the [operations guide](../docs/guides/operation.md#5-docker-and-ecs) for configuration and runtime requirements.

See [Operator extensions](../docs/extensions/operators.md) for the Operator interface and verification steps. To supply a custom storage registry, use `recipe.execution.run_recipe(..., storage_registry=...)` as described in [storage extensions](../docs/extensions/storage.md). The top-level `recipe.run()` function and the CLI do not accept this argument.

## 6. Read back and verify artifacts

Get the authoritative Receipt and Artifact references from each Execution module's `result.json`. Check Governance, Annotation, and Catalog outputs, Mix membership, and training samples. The public [two-Dataset example](../examples/config/README.md) lists the locations and expected results. Use `recipe.training.local_samples.LocalTrainingSamples` to read a local Training delivery.

Failed commands generally return a nonzero exit code. Argument parsing errors usually return 2, and a `recipe-repro` timeout returns 124. The exit code of a read or diagnostic command describes that command's success. To determine whether the workload succeeded, check the structured output for missing evidence and inspect the actual artifacts.

Component discovery, Operator scaffolding, general Mix preflight checks, Manifest membership comparison, Skill and resource export, and MCP integration are planned features. None of the current commands implements these features.
