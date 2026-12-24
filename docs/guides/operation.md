# Running and operating Recipe

This guide covers execution identity, recovery, and deployment boundaries. See the [architecture](../architecture/overview.md) for module relationships and the examples and [tool reference](../../tools/README.md) for specific commands.

## 1. Choose how to run

| Task | Where to start |
| --- | --- |
| First local Govern → Mix → Training run | [Basic 208 end-to-end example](../../examples/config/README.md) |
| Customize Training field bindings | [Recipe field reference](../reference/recipe.md) |
| Run the same example in a container | [Docker example](../../examples/config/README.md#docker-build-and-run-the-same-python-script) |
| Configure and run a static ECS cluster | [ECS guide](ecs.md) |
| Configure OSS input and publication | [Storage and credentials guide](storage.md) |
| Resume an interrupted Execution | [Resume from a checkpoint](#4-resume-from-a-checkpoint) |
| Check status, logs, or diagnostic evidence | [CLI and developer tool reference](../../tools/README.md) |

Public examples come with the source repository. There is currently no command to export them from an installed package. Verify the Reader, operators, and field bindings on a small input before switching to your data. After parsing the configuration, verify the run and its artifacts separately.

## 2. Configuration and execution identity

See the [Recipe](../reference/recipe.md) and [Deployment](../reference/deployment.md) references for their fields. Relative paths in local YAML files resolve from each file's directory. After copying a configuration, check the input, work, and artifact locations again.

- `execution-id` identifies a set of frozen Recipe modules and their upstream bindings. Use the original ID to resume or reuse results when the configuration is unchanged. Committed artifacts cannot be overwritten.
- When changing only Mix or Training, keep the old modules, use new module names, and update downstream `use` bindings. For changes to Govern inputs, logic, or extension code, use a new Execution.
- `--modules` selects only defined modules. Missing upstream Govern results are not recomputed automatically.
- Verify reuse after completion and recovery after interruption separately.

Before the first run, record the Recipe, Deployment, extension files, and input versions. Run only one Driver per Execution. If a lock conflicts, check whether an attempt is still running. Keep the lock and avoid copying the work root to start a second Driver. Changes to input content, model identity, or algorithm implementation require a new identity to recompute results.

### Deployment fields you can change when resuming

This table applies to user-authored Deployment schema `'3'`. By default, fields outside this list cannot change within the original Execution. Compatible changes preserve the original frozen snapshot and record the effective configuration for this attempt.

| Category | Fields you can change when resuming |
| --- | --- |
| Local capacity | `runtime.checkpoint_lmdb_map_size_mib`, `storage.catalog_max_size_mib` |
| Task and Stage resources | `execution.stage_overrides`, `execution.max_serialized_task_mib`, `execution.cooperative_tail` |
| Driver budgets and scheduling | `runtime.plan_memory_budget_mib`, `runtime.result_processing_memory_budget_mib`, `runtime.multipass_schedule`, `runtime.status_refresh_seconds` |
| Training recovery | `execution.training_recovery` |
| Observability | `runtime.evidence.*`, `runtime.metrics.*` |
| Storage transfers and cache | `storage.transfer.*`, `storage.cache.delete_concurrency`, `storage.cache.mode` |
| OpenSearch query concurrency | `opensearch.transport.options.query_workers`, `opensearch.transport.options.max_in_flight` |
| Deduplication verification request concurrency | `dedup_verification.max_in_flight_requests` |

`storage.cache.mode` cannot change from `run_scoped` to `reusable` because the previous attempt may still have cache entries pending deletion. Other mode changes must still pass storage configuration validation.

`dedup_verification.max_in_flight_requests` changes only the request and queue limit shared by A and B within each verification operator instance. Older inline implementations apply it per Dataset session. Older snapshots may omit this field. The verification switch, thresholds, sampling, alignment, and evidence rules remain frozen and require a new Execution to change.

Common fields that cannot change within the original Execution include the following.

- Location and identity. `paths.*`, input, publication, and Training storage targets, `runtime.model_assets`, `runtime.stage_extensions`, `track4world.*`, and all OpenSearch bindings except the two query concurrency settings listed above.
- Execution behavior and state layout. `execution.max_episodes_per_task`, `execution.max_failed_episode_ratio`, `runtime.multipass_state.*`, and `training.*`. After an interruption, reducing `max_episodes_per_task` or adding NAS spill requires a new Execution.

Use a new Execution for these changes and preserve the old frozen snapshot. A new work root or artifact location is a new environment configuration. It leaves earlier artifacts in place. Verify the official references for the new Execution. See the [resource sizing guide](resource-sizing.md).

### Retries, skips, and failure rates

| Setting or result | Scope |
| --- | --- |
| Govern `failure_policy.max_attempts` | Includes the first attempt. Retries require both an eligible error category and Stage declarations that allow idempotent retry. Other errors remain ineligible |
| Model or HTTP client `max_retries` | Applies to a single request from that client. Task and Episode attempts are separate. Combining these settings can increase the total request count |
| `allow_skip` / `exhausted_action` | Controls whether eligible execution failures may be skipped. Source discovery, configuration, and Writer prepare or finalize failures remain errors |
| Deployment `execution.max_failed_episode_ratio` | Evaluated for each logical Operator Stage in each Task using complete per-Episode results. There is no Run-wide percentage here |
| `filtered` / `skipped` / `failed` | Record a filtering decision, a reason for a skipped execution, and a processing failure, respectively. Preserve each fact and its row |

Leaving `max_failed_episode_ratio` unset or setting it to `null` preserves existing error handling. **Set it to `0` to enable zero tolerance.** Use a finite number in `[0,1]`. Boolean values are invalid. Changing this setting requires a new Execution.

The denominator `N` is the number of active Episodes in the Task that enter and should be processed by the current Stage. It is fixed before Stage computation. Upstream inactive Episodes and conditional skips are excluded. The numerator `F` counts final failed Episodes except those explicitly recorded through `PermanentEpisodeDataError`. Use that error for a confirmed defect in one source Episode, such as invalid video data after decoder fallback. The Episode still has a failed record and becomes inactive. Ordinary `EpisodeDataError` and exhausted temporary execution errors count toward the budget. The budget is exceeded only when `F > p × N`. Equality is allowed. Filtering results, request retries, frame counts, and temporary helper subsets cannot replace this denominator. With `p=0.05`, 5 budgeted failures out of 100 are allowed, while 6 exceed it. There is no minimum allowance of one failure.

Failures within the budget are still recorded as failed. Later regular Operators skip these inactive Episodes, and Mix excludes them from active selections. The framework evaluates the budget once it has complete Stage results, so the first service error might not stop execution immediately. Unknown exceptions, configuration, identity or contract errors, OOM, unattributable Worker loss, and Writer or checkpoint failures still propagate. A custom whole-Task operator must provide actual per-Episode results. A single Task exception cannot establish a failure ratio.

### What resume depends on

- Resuming with the same ID requires the frozen configuration, plans, checkpoints, committed Task state, and official references in the original work root. Caches can be rebuilt. A cache directory or a few uploaded files cannot replace recovery state.
- Modules finalized in the original attempt reuse their existing artifacts. An incomplete Pass 1 Dataset schedules terminal failed Tasks again and retains successfully committed Tasks. Failed Episode records within a successful Task are restored as recorded. To change processing logic or failure policy, create a new Execution according to the freezing rules.
- Recovery uses committed Episode, Task, and Dataset facts. In-progress Python or CUDA state inside an operator function is outside the checkpoint. Work without a valid commit may replay. Extensions with external side effects must still be idempotent.
- Publishing artifacts to OSS leaves Driver checkpoint backup to a separate mechanism. Remote artifacts alone cannot guarantee recovery on another machine after Head or disk loss. Configure and verify any backup and recovery provided by an external platform separately.
- Avoid assembling a recovery directory from live LMDB files, locks, or intermediate files still being written. Preserve old artifacts, end the current attempt first, and confirm what the recovery mechanism can restore intact.

## 3. Read back artifacts and diagnose failures

Get Receipt, Manifest, and Training delivery references from command output or each module's `result.json` under the Execution. Use those references to identify the result. Module results are under the work root at `executions/<execution-id>/modules/<govern|mix|training>/<module-name>/result.json`. Read back the contents after a successful exit.

- For the Basic example, check Governance, Catalog, Mix membership, 2,288 Training samples, and behavior on repeated runs.
- For local Training delivery, use `LocalTrainingSamples` to check sample counts, sources, fields, and shapes. See the [delivery reference](../reference/training-delivery.md).
- Use logs, status, and diagnostics for observation and troubleshooting. Use the official artifacts to verify the results.

The Run ID identifies a Govern run and may differ from the outer `execution-id`. Pass the Run ID from the output to `recipe-status`, `recipe-logs`, or `recipe-diagnose`. See the [tool reference](../../tools/README.md) for arguments and read and write behavior.

### Processing, governance publication, and Dataset completeness

Computed scores, published Governance, and a complete Dataset readable by the standard Reader are separate outcomes. A Govern module that produces only scores and tags leaves the original training data in place. For field or video output, also check the target Dataset's payload, metadata, `dataset_status`, coverage, and failure counts.

If a materialization or upload failure can be attributed to one Episode, other Episodes and governance results may still finalize, while the target Dataset is marked `partial` or `failed`. Before calling it complete, inspect the Dataset itself in addition to module status, Governance Parquet, or videos in the target directory. Plan and identity conflicts still fail immediately. Do not add an `info.json` manually to bypass final validation. See the [storage guide](storage.md#governance-publication-and-data-materialization) for source field and media retention.

| `dataset_status` | Meaning for acceptance |
| --- | --- |
| `complete` | Metadata is committed, and the verified object count equals all payload and metadata objects required by the plan. Only this status confirms full Dataset publication |
| `partial` | At least one Episode succeeded, but metadata was not fully committed or too few objects were verified. Preserve partial facts and treat the Dataset as incomplete |
| `failed` | No Episode succeeded. An existing directory or some files do not establish a usable Dataset |

Read `required_artifact_count`, `verified_artifact_count`, `metadata_committed`, successful and failed Episode counts, and `coverage_status` alongside `dataset_status`.

## 4. Resume from a checkpoint

Checkpoint resume **continues unfinished work using committed facts from the original Execution**. In-progress Python or CUDA state inside an operator function is outside its scope. Prepare the original Recipe, Deployment, work root, and `execution-id`. Confirm that the original Driver stopped and the input, algorithm implementation, and frozen configuration are unchanged.

Run again with the same `execution-id`.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml \
  --execution-id <original-execution-id>
```

| Situation | What to do |
| --- | --- |
| The original attempt was interrupted and the configuration is unchanged | Use the original ID. Committed Task and Episode results are reused from existing facts. Uncommitted work may replay |
| The original attempt completed | The same ID usually returns `reused`. This verifies artifact reuse only. Test interruption recovery separately |
| You are only adding Mix or Training variants | Keep the old modules, add new names, and update downstream `use` bindings. Reuse Govern within the same Execution |
| Inputs, governance logic, extension code, or frozen fields changed | Use a new Execution to recompute results |

When resuming, you can adjust allowed capacity, resource, or scheduling settings listed in [Deployment fields you can change when resuming](#deployment-fields-you-can-change-when-resuming). Other settings are frozen. The original work root must contain intact frozen configuration, plans, checkpoints, and commit records. See [what resume depends on](#what-resume-depends-on). Uploading artifacts to OSS or copying part of a cache leaves these recovery requirements in place.

After execution, check more than `reused` or the exit code. Use the Run ID from the output to check [status and diagnostics](../../tools/README.md), then use each module's `result.json` to read back official artifacts. Verify Task failures, artifact counts, and contents.

## 5. Docker and ECS

Docker build configuration and runtime Deployment are separate inputs. `recipe-docker create` only generates a build context. `build` builds the image. See the [Docker example](../../examples/config/README.md#docker-build-and-run-the-same-python-script) for building, mounting, running, and reading artifacts. Verify business execution separately after generating a context or image.

ECS uses the same business Recipe with separate environment configuration. Keep `ecs` out of runtime Deployment. For static nodes, image identities, mounts, preflight, and the up/verify/exec/down lifecycle, see the [ECS configuration and operation guide](ecs.md). Generating a Cluster Launcher configuration leaves connection and execution for later steps.

## 6. Acceptance by environment

Local CPU, Docker, real OSS, GPU, ECS, and multi-node execution each require separate acceptance. Fake tests, loaded configurations, existing images, and generated cluster files are intermediate checks. Run in the target environment and read back artifacts to verify it. See the [model assets guide](model-assets.md) for model preparation, the [storage guide](storage.md) for credentials, and the [resource sizing guide](resource-sizing.md) for tuning.
