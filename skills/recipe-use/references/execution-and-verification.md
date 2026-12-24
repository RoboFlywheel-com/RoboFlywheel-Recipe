# Execution and artifact verification

Read this when configuration is ready, when running modules, or when delivering results. See the [tool reference](../../../tools/README.md) for command arguments and side effects.

## Choose what to run

- **First run.** Use the matching [public two-Dataset end-to-end example](../../../examples/config/README.md) and [operation guide](../../../docs/guides/operation.md). Run Govern → Mix → Training on local CPU and read back governance artifacts, the selection, and actual samples. For custom Training, adjust bindings using the [Recipe field reference](../../../docs/reference/recipe.md).
- **Your own data.** Check the Reader format and operator dependencies. Prepare a small input for the first run. Mix `frac` leaves upstream Govern inference volume unchanged. Preserve metadata by avoiding direct cuts to source files.
- **Existing artifacts.** Confirm upstream work has committed within the same Execution, then select the new Mix or Training modules. If upstream artifacts are missing, report them first. Do not rerun Govern implicitly.

The examples come with the public source. An installed package currently has no command to export them. When moving an example to the user's directory, preserve the relative data and configuration layout or adjust the paths explicitly. Resolve them without assuming the current directory is the source root.

## Check and run

1. Check modules, fields, upstream references, and paths. Then use `recipe-verify env` for the environment checks it supports. Verify model-specific dependencies separately.
2. To check a single LeRobot Govern, use `recipe-verify pipeline --config govern.yaml` with `--stage-file` if needed. It enumerates inputs and compiles the plan without starting Ray. Pass a standalone Govern configuration.
3. If the environment needs real cluster or storage checks, choose commands from the tool reference. `cluster` connects to or starts Ray. Storage qualification writes probe objects. Run within the authorized execution and write scope.
4. Run the selected modules and save the exact command, version, Execution ID, modules, and official artifact references. If the user requested one module, limit execution with `--modules`. Missing upstream modules remain unexecuted.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml --execution-id data-v1
```

For a Python entry point, use `python examples/run_minimal_pipeline.py --recipe recipe.yaml --deployment deployment.yaml --execution-id data-v1`. It supports the same module selection and explicit Stage files. It runs through the installed Recipe public API. See the [example instructions](../../../examples/config/README.md) for source and Docker builds, mounts, and runs. Verify each runnable example locally from source and in a container as separate checks. After generating a Docker context, run it and read back the business artifacts to verify the container path.

For example, run only the configured variants as follows.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml \
  --execution-id data-v1 --modules mix.variant training.variant
```

The command requires `mix.variant` and `training.variant` with correct dependencies and the required Govern already committed in this Execution. Load an external Operator explicitly with `--stage-file`. Use repeatable `--set` for overrides to existing fields, subject to freezing rules.

## Read back official artifacts

Use the CLI output and each module's `result.json` under the Execution to find Receipts, Manifests, and delivery references. Read data and official references to verify results. Status and logs provide observations. Directory scans alone cannot identify the official latest result.

| Artifact | What to verify |
| --- | --- |
| Governance / Annotation | Source and Episode, status, scores and tags, and related annotations. Check types, value ranges, nulls, and semantics. Report failures, filters, and skips separately |
| Catalog | Required filter columns are actually published, and values match governance facts. Inspect columns inside the file |
| Mix Manifest / Receipt | Correct upstream identity, active conditions, filtered and sampled members, and source weights. Keep Episode identities distinct across Datasets |
| Training Receipt / delivery manifest | Correct Mix, sample count, sources, state and action dimensions, views, and windows. Read actual samples and statistics |

For local Training, open `recipe.training.local_samples.LocalTrainingSamples` using the delivery result's `consumer_delivery.manifest_path`. Inspect samples and close the reader. Check representative samples by source, field shapes, and total counts in addition to file existence. See the [delivery reference](../../../docs/reference/training-delivery.md) for the layout and consumer contract.

When rerunning the same configuration, compare Receipts and artifact identities to confirm reuse. Existing official artifacts must remain intact. Verify interruption recovery separately from reuse after completion. Report empty results, partial failures, and missing artifacts separately and evaluate them against the user's goal.

## Adjust a selection and explain changes

There is currently no CLI for comparing Manifest members. Read actual fields from published Manifests and Receipts, compare them, and record the method.

- Resolve source ordinals to actual source and Dataset identities, then combine them with Episode identity as the comparison key. Ordinals are local to a Manifest. Episode UID alone omits source changes.
- Count added, removed, and retained members by source. Verify `old member count = removed + retained` and `new member count = added + retained`. If sources cannot be compared or evidence is missing, report the gaps and leave counts unknown.
- Report membership changes from filtering or sampling separately from weight changes. Changing only weight can leave membership the same. Bind downstream Training to the new Mix and verify delivery weights and actual samples.

Report acceptance for an environment only after a real business run and artifact readback there. Local success, Docker context generation, and ECS preflight each establish only their own results.
