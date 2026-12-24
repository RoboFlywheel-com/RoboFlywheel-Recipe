# Resource sizing

Measure on a small sample first, then adjust one group of settings at a time. The settings below control different resources and budgets.

## Parameter location, units, and effective settings

- Set algorithm thresholds, frame sampling rates, and model request batch sizes on the relevant Recipe component. Set Task packing, Stage resources, and storage concurrency in Deployment. For a full Recipe run, keep packing settings out of `reader`. Conflicting Reader and Deployment values are rejected.
- Fields ending in `_mib` use MiB (1,048,576 bytes). Fields ending in `_bytes` use bytes. Enter numbers rather than strings such as `"256MB"`. Convert MiB to bytes before setting `multipass_state.local_max_bytes`, `reserve_free_bytes`, or `training.sort_budget_bytes`. Use `0` only where the field explicitly supports it.
- Keys in `stage_overrides` are actual Stage addresses in the plan. In `govern.pusht/pipeline.0.video_quality`, the module name, position, and registered name must match your recipe. A Stage with the same name elsewhere has a different address. Use `auto` only for concurrency limits that support it. `cpus`, `gpus`, and byte budgets require other values.
- Before resuming the same Execution, check the [fields you can change](operation.md#deployment-fields-you-can-change-when-resuming). Editing local YAML leaves running Drivers and Actors unaffected. Wait for the original attempt to end, then rerun according to the identity rules.

## Memory, disk, and transfer budgets

| Setting | What it controls | When to adjust |
| --- | --- | --- |
| `execution.max_episodes_per_task` | Episodes packed into each Task | Reduce it for oversized Tasks, costly retries, or long tails. Changing it requires a new Execution |
| `execution.max_serialized_task_mib` | Serialized Task payload limit | Adjust only when Task serialization exceeds the limit. Worker memory after decoding video is separate |
| `runtime.plan_memory_budget_mib` | Driver memory buffer threshold for Task plans | Above the threshold, plans spill to the local plan store. `0` disables threshold-based spill and still uses memory |
| `runtime.result_processing_memory_budget_mib` | Driver result reception and processing budget | Use evidence of result backlog or Driver memory pressure to adjust |
| `runtime.checkpoint_lmdb_map_size_mib` | LMDB map capacity | Increase when checkpoint map capacity runs out. This setting does not preallocate resident memory and can increase on resume in the same Execution |
| `storage.catalog_max_size_mib` | Hard capacity limit of the Driver-local Catalog | Increase before reaching the limit or remove separate local data that is no longer needed. You can increase it on resume in the same Execution |
| `training.batch_size` | Training external sort batch size | Adjust based on record size and sorting memory |
| `training.sort_budget_bytes` | Budget per Training sort | Reduce under sorting memory pressure. If there are too many disk runs, measure before increasing it |
| `training.merge_fan_in` | Number of runs merged at once during external sorting | Balance file handles and read amplification against the number of merge passes |
| `storage.transfer.max_concurrent_requests` | Concurrency for OSS requests and derived transfers | Increase if network use is low. Reduce under throttling, memory pressure, or connection pressure |
| `storage.transfer.max_concurrent_upload_requests` | Upload concurrency | Increase if uploads are slow and the service is not throttling. Otherwise, reduce it |

## Stage concurrency and CPU/GPU

Configure these under `execution.stage_overrides.<Stage>`.

```yaml
execution:
  max_episodes_per_task: 50
  stage_overrides:
    govern.pusht/pipeline.0.video_quality:
      cpus: 2
      task_pool_max_workers: 4
```

Use the actual Stage address from the execution plan. Task Stages use `task_pool_max_workers` for concurrency and `task_max_calls` to limit calls per Task worker. Both settings are unavailable for Actor Stages. Actor Stages use `actor_pool_max_workers` to control instance concurrency. The `video_quality` Stage in the CPU example above is a Task Stage and cannot use an ActorPool.

Use a positive `cpus` and a non-negative `gpus`. Set either `gpu_memory_gb` or `gpus`. Higher concurrency increases pressure from data reads, decoding, model instances, and output transfers at the same time.

The Actor limit caps how far the pool can grow. It does not guarantee a starting count. The actual count also depends on available CPU and GPU resources, input volume, Ray ActorPool, and framework resource admission. `auto` does not create physical nodes. Setup, model runtime, and effective resources determine whether a Stage requires an Actor lifecycle. Setting `actor_pool_max_workers` alone cannot convert a Task Stage.

`cpus` is a scheduling request. Set OpenCV, BLAS, ffmpeg, and model thread counts separately. `gpus: 0.25` is a logical scheduling share. It neither partitions GPU memory into four parts nor guarantees that four models can run at once. `gpu_memory_gb` converts the capacity of one GPU into a logical GPU request. It does not cap VRAM use. Automatic detection fails if NVML or visible GPUs are missing. Operators still need a compatible backend, including CUDA for CUDA-only models.

## Ray task batching

To batch up to four Tasks for a governance Writer in a module named `source`, add this override to the Deployment.

```yaml
execution:
  stage_overrides:
    govern.source/governance_writer:
      task_batch_size: 4
```

By default, Ray uses the stage's declared batch size and the checkpointed Writer commits each Task separately. In single-pass checkpointed governance, a Writer batch size above one groups ready results into transactions of at most 16 Tasks. Each Task retains its identity and checkpoint entry. Reconnecting to an older checkpoint actor uses single-Task commits. Out-of-memory recovery can shrink a batch. The task pool controls parallelism.

## Choose settings by symptom

| Symptom | Evidence and settings to check first | Limits |
| --- | --- | --- |
| One Worker runs out of memory during decoding or inference | Check long Episodes, model batch size, resident model instances, and Stage concurrency. If needed, reduce `max_episodes_per_task` in a new Execution | A larger serialization limit leaves available memory unchanged. Even a one-Episode Task does not split that Episode |
| Driver RSS grows or results back up | Identify whether plan buffering, result processing, or publication is backed up. Check plan and result budgets, local disk, and processing rates | Driver RSS can exceed both plan budget and LMDB map size. Higher budgets can worsen memory pressure |
| Checkpoint runs out of capacity | Confirm an LMDB map capacity error, check free local disk space, then increase `checkpoint_lmdb_map_size_mib` | A larger map does not reserve disk space or fix a full disk |
| Catalog runs out of capacity | Check local Catalog usage and `catalog_max_size_mib` | Preserve facts, plans, and checkpoints still required by the current Execution |
| Pass 1 state fails to write | Check the local state limit, reserved free space, and NAS spill path | `read_batch_rows` changes batch reads only. Disk capacity and stored state volume stay the same |
| Remote 429s, timeouts, or upload congestion | Identify model API versus storage requests. Check retries, Stage instance count, and storage transfer concurrency | Storage request concurrency and model QPS are separate. A process budget does not cap the cluster total |
| Throughput drops after raising concurrency | Compare cache hits, disk and network throughput, throttling, model replicas, and thread counts | A larger Actor or Task pool may not improve throughput. Keep a comparable small-sample baseline |

## Multi-pass Task state and NAS spill

Govern with Converge writes intermediate Task state, including Pass 1 state, to the Driver's local disk. `runtime.multipass_state` controls local capacity and spill behavior.

| Field | Purpose |
| --- | --- |
| `local_root` | Local state root. Defaults to the effective Driver-local work root, usually from `paths.local_root` |
| `local_max_bytes` | Byte limit for Task state stored locally. `null` leaves the limit unset. Disk space and reserve checks still apply |
| `reserve_free_bytes` | Minimum local bytes to keep free after a write. Defaults to `0` |
| `nas_root` | Optional shared NAS spill root. `null` disables spill |
| `read_batch_rows` | Number of rows per state read batch. `null` leaves the row count unset. This setting does not cap storage |

If a write would exceed `local_max_bytes` or leave less than `reserve_free_bytes` free, the framework tries to move state to `nas_root`. **The write fails if local capacity is insufficient and `nas_root` is unset. Insufficient NAS capacity also fails.** For a large Dataset, provision enough local disk or mount and configure NAS before the first run.

Changing `runtime.multipass_state.*` requires a new Execution. See the [operation guide](operation.md#deployment-fields-you-can-change-when-resuming) for the full recovery rules.

## How to tune settings

1. Keep the sample, Recipe, code, and input versions fixed. Record the current configuration.
2. Use `recipe-status`, runtime evidence, and system metrics to check Driver and Worker memory, CPU and GPU use, disk spill, OSS throttling, and slowest Tasks.
3. In a new Execution, reduce Task size or concurrency to isolate peak usage. When resuming, change only allowed concurrency settings or budgets. Address video decoding OOM separately from the serialization limit.
4. Repeat the same acceptance check. Read back results and compare runtime, failure counts, spill, and peak resource use.
5. Keep the final values in Deployment, outside the Recipe.

The public Basic 208 example demonstrates small-scale operation. General defaults or capacity formulas for large workloads require separate evidence.
