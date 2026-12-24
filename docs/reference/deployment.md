# Deployment `'3'` field reference

Deployment describes paths, storage, resources, and external services. These fields are for user-authored configuration. The framework generates frozen Deployment schema `'4'` at runtime. Leave those snapshots to the framework.

## Top-level fields and paths

| Field | Required | Default or description |
| --- | --- | --- |
| `schema_version` | Yes | String `'3'` |
| `paths` | Yes | Work paths, described below |
| `storage` | Yes | Input and publication storage |
| `runtime` | No | Runtime, checkpoint, and observability configuration |
| `execution` | No | Task settings, Stage resources, and recovery policy |
| `training` | No | Training sort resources |
| `track4world` | No | Separate Track4World runtime binding |
| `opensearch` | No | OpenSearch binding |
| `dedup_verification` | No | Episode verification after vector deduplication. Off by default. See below |

| `paths` field | Required | Default or constraint |
| --- | --- | --- |
| `local_root` | Yes | Driver-local POSIX path for checkpoints, plans, and temporary state |
| `worker_root` | Yes | Worker-local POSIX path |
| `shared_root` | Conditional | Required when using shared paths |
| `workspace` | No | `local` by default, or `shared` |
| `dataset_cache` | No | `worker` by default, or `shared` |

Relative paths in a local YAML file resolve from that file's directory.

## `storage`

### Common Store fields

`storage.sources[]`, `storage.publication`, and explicit `storage.training` use these fields.

| Field | Required | Description |
| --- | --- | --- |
| `provider` | Yes | `posix` or `aliyun_oss`. `modelscope` is available for sources only |
| `root_uri` | Yes | Root URI such as a POSIX path or `oss://bucket/prefix` |
| `scope` | For POSIX | `node_local` or `cluster_shared` |
| `credential_profile` | No | External credential profile name. Unavailable for POSIX |
| `auth_strategy` | Optional for OSS | Defaults to `access_key`. Public read-only sources may use `anonymous` |
| `options.endpoint` | Optional for OSS, required for ModelScope | User-authored OSS options accept only endpoint. ModelScope requires an HTTPS origin and also allows revision or commit |
| `options.revision` / `options.commit` | No | Only for ModelScope sources |
| `qualification` | No | Available for storage targets only. `storage.sources[]` rejects it |

`storage.publication` also supports `mode=unified|sidecar` (default `unified`) and `formats=[parquet]` (the only supported value). Training targets support POSIX and OSS only. POSIX requires an explicit `require_nas_mount`. OSS rejects that field.

| Other storage field | Default | Description |
| --- | --- | --- |
| `cache.mode` | `run_scoped` | Also accepts `reusable`. Controls managed Dataset input cache lifetime. Checkpoint backups are separate |
| `cache.delete_concurrency` | `8` | Positive integer for concurrent cache deletion. Capacity is separate |
| `transfer.max_concurrent_requests` | `16` | Positive integer, limits derived transfer queues and workers |
| `transfer.max_concurrent_upload_requests` | `8` | Positive integer |
| `catalog_max_size_mib` | `10240` | Driver-local Catalog capacity limit |
| `training.shard_size_mib` | `256` | Training sample shard size |
| `discovery_exclude_paths` | `[]` | URIs to exclude from source discovery |

See the [storage and credentials guide](../guides/storage.md) for credentials and OSS configuration.

## `execution`

| Field | Default | Description |
| --- | --- | --- |
| `max_episodes_per_task` | `100` | Positive integer, the maximum Episodes in a Task |
| `max_serialized_task_mib` | `256` | Serialized Task size limit. Decoded media memory is separate |
| `training_recovery` | `local` | `local` or `distributed` |
| `cooperative_tail` | `true` | Enables cooperative tail execution |
| `max_failed_episode_ratio` | Unset or `null` | Failure ratio budget per Task × logical Operator Stage. Finite number in `[0,1]`. Setting `0` enables zero tolerance |
| `stage_overrides` | `{}` | Maps Stage addresses or selectors to resource overrides |

`stage_overrides.<Stage>` supports the following fields.

| Field | Default | Constraints |
| --- | --- | --- |
| `task_pool_max_workers` | No override | Positive integer or `auto` |
| `actor_pool_max_workers` | No override | Positive integer or `auto` |
| `task_max_calls` | No override | Positive integer |
| `cpus` | Stage declaration | Positive finite number |
| `gpus` | Stage declaration | Non-negative finite number |
| `gpu_memory_gb` | Stage declaration | Positive finite number. Use either this or `gpus` |

See the [resource sizing guide](../guides/resource-sizing.md) for tuning.

Deployment defines Task packing. A different value in the Reader causes a conflict. See the [operation guide](../guides/operation.md#retries-skips-and-failure-rates) for the failure ratio denominator, thresholds, and errors that still fail. See [parameter location, units, and effective settings](../guides/resource-sizing.md#parameter-location-units-and-effective-settings) for `_mib` and `_bytes` units, concurrency scope, and OOM checks.

## `runtime`

| Field | Default | Description |
| --- | --- | --- |
| `stage_extensions.contract_version` | None | Must be `1` when configured |
| `stage_extensions.files[]` | None | Trusted extension files. `path` is required and `sha256` is optional |
| `model_assets` | None | Model cache, offline settings, and bindings. See the [model assets guide](../guides/model-assets.md) |
| `multipass_schedule` | `dataset` | `dataset` or `all_pass1`. See the [Recipe reference](recipe.md#multi-pass-vector-deduplication) for global deduplication requirements |
| `multipass_state.local_root` | `null` | Absolute POSIX path. Defaults to the effective Driver-local work root |
| `multipass_state.nas_root` | `null` | Optional NAS spill root. Without it, writes fail when local state capacity runs out |
| `multipass_state.local_max_bytes` | `null` | Positive integer byte limit for local Task state. `null` leaves the fixed threshold unset |
| `multipass_state.reserve_free_bytes` | `0` | Non-negative integer. Local bytes to keep free after a write |
| `multipass_state.read_batch_rows` | `null` | Positive integer. Rows per state read batch. Storage capacity is separate |
| `plan_memory_budget_mib` | `1` | Non-negative MiB. `0` disables threshold-based spill |
| `result_processing_memory_budget_mib` | Calculated per host | Positive MiB for the result processing budget |
| `checkpoint_lmdb_map_size_mib` | `65536` | Positive MiB |
| `evidence.enabled` | `true` | Enables runtime evidence collection |
| `evidence.sample_interval_seconds` | `30` | Non-negative seconds |
| `metrics.enabled` | `false` | Enables metrics |
| `metrics.bind_host/port/terminal_ttl_seconds` | Prometheus defaults | Metrics listener settings and terminal state retention |
| `status_refresh_seconds` | `15` | Non-negative seconds |

See the [resource sizing guide](../guides/resource-sizing.md#multi-pass-task-state-and-nas-spill) for local multi-pass state writes, NAS spill, and failure boundaries. Adding or changing `multipass_state.*` requires a new Execution. See the [operation guide](../guides/operation.md#deployment-fields-you-can-change-when-resuming) for fields allowed on resume.

## `training`

| Field | Default | Constraint or purpose |
| --- | --- | --- |
| `batch_size` | `65536` | Positive integer, sort batch size |
| `sort_budget_bytes` | `67108864` | Positive integer memory budget per sort, in bytes |
| `merge_fan_in` | `16` | At least `2`. Number of external sort runs merged at once |

## `track4world`

Supply absolute Worker paths `repository_root`, `checkpoint_path`, `hf_home`, and `torch_home`, plus the complete `identity`. Its fields are `source_commit`, `checkpoint_revision`, and `da3_revision` (40 hexadecimal characters), and `source_sha256`, `weights_sha256`, `da3_config_sha256`, `da3_weights_sha256`, and `convnext_weights_sha256` (64 hexadecimal characters). Configure this binding independently of the generic model cache.

## `dedup_verification`

Applies to the standalone `embedding_dedup_verification` Operator. The upstream `dataset_embedding_dedup` must explicitly select `result_mode: candidates` and `evidence_only: true`. When absent or `enabled=false`, it outputs similarity evidence only. It downloads no videos and calls no frame model. For the standard video route, candidates reaching `upper_threshold` count directly as duplicate evidence. Robot verification is described below. Other candidates that meet the similarity threshold are checked for temporal matches by rereading sampled video and computing frame vectors. When retryable service errors exhaust retries, the Operator returns undetermined evidence. Configuration, permission, and invariant errors still fail. Legacy inline verification without a separate consumer Stage raises a migration error at load time. See [deduplication behavior](recipe.md#vector-dimensions-evidence-and-deduplication-decisions).

| Field | Default | Purpose |
| --- | --- | --- |
| `enabled` | `false` | Enables verification |
| `upper_threshold` | `0.998` | For the standard video route, skip verification and classify as a duplicate at this similarity. Set to `null` to verify all qualifying scores. A numeric value must exceed each enabled similarity threshold |
| `coarse_fps` | `1.0` | Coarse sampling frame rate |
| `window_seconds` | `20.0` | Seconds per alignment window |
| `coarse_similarity_threshold` | `0.9` | Coarse matching threshold. Cannot exceed `frame_similarity_threshold` |
| `contrast_margin` | `0.02` | Retired confirmation contrast threshold retained for compatibility. Has no effect on the new algorithm |
| `gap_penalty` | `0.015` | Frame skip penalty in the temporal path |
| `min_match_seconds` | Standard 5, robot 10 | Fixed required duration in seconds, or the cap when using a fraction |
| `min_match_fraction` | Standard 0, robot 0.5 | Fraction of the shorter video, in [0, 1]. Zero selects a fixed duration |
| `spatial_diagnostics` | `false` | Optional logging for the standard video route. Robot video fallback always checks spatial conflicts |
| `max_candidates` | `3` | Maximum clock mappings retained per direction by the initial DP, from 1 to 10 |
| `verification_fps` | `6.0` | Independent verification frame rate after local search, in [3,10] and at least `coarse_fps`. Initial quick confirmation uses at most 3 fps |
| `frame_similarity_threshold` | `0.93` | Independent frame match threshold |
| `min_frame_ratio` | `0.9` | Minimum matching frame fraction in each time segment |
| `max_alignment_error_seconds` | `0.5` | Maximum allowed temporal alignment error |
| `max_cached_videos` | `8` | Video cache limit per verification instance, from 1 to 32 |
| `max_in_flight_requests` | `4` | Shared request and queue limit per verification instance, from 1 to 32 |
| `search_fps` | `2.0` | A-side frame rate for fine local search, in (0,10] |
| `search_partner_fps` | `6.0` | B-side frame rate for fine local search, in (0,10] and at least the A-side rate |
| `max_seed_clocks` | `3` | Maximum coarse clock mappings to refine, from 1 to 12 |
| `max_holdouts` | `6` | Total independent confirmation limit for fixed speed and offset candidates, from 1 to 24 |
| `max_piecewise_holdouts` | `6` | Additional independent confirmation limit for local variable-speed candidates, from 1 to 12 |

Omit both duration fields to select the duration per Episode. Standard video requires 5 seconds. Robot action comparison and video fallback both require half the shorter duration, capped at 10 seconds. The sampling window must accommodate the 10-second cap plus fitting and validation margins. Setting either field overrides automatic duration selection for both routes. To preserve explicit policies, a missing cap then defaults to 5 seconds and a missing fraction to zero.

Require `window_seconds * verification_fps <= 300`. Fine search requires `window_seconds * search_fps <= 300` on side A. Side B allows up to double speed and padding at both ends, so require `(2 * window_seconds + 1.6) * search_partner_fps <= 300`. Coarse sampling must also keep at least three fitting samples and meet the match duration. Local confirmation requires at least 15 independent pairs of actual frames. Each of three equal chronological segments must meet the pass rate. Both sides must cover `min_match_seconds` when `min_match_fraction` is zero. Otherwise require `min(min_match_seconds, min_match_fraction * T)`, where T is the shorter full video duration. For example, a 10-second cap with a 0.5 fraction requires 3 seconds for a 6-second video, and 10 seconds for videos of at least 20 seconds. A short search window does not change T. The frame count and timing checks still apply. The match cannot cross a normalized gap greater than 0.5 seconds. Independent confirmation for a candidate excludes the frames used to search for that candidate.

The algorithm runs bidirectional dynamic programming and quick confirmation first, then robust clock fitting, local interval refinement, and monotonic piecewise speed alignment. It stops at the first direct evidence. Local confirmation covers the matched interval and does not guarantee full bidirectional coverage. When enabled, the upstream `video_embedding` must provide model parameters and usable source storage.

Spatial diagnostics read the confirmed timestamps from both local videos, compare corresponding regions on a 12 × 16 grid and log the fraction of conflicting frames and their counts across five temporal bins. Standard video scores at or above the direct-match threshold bypass verification and have no spatial measurement. Missing spatial evidence does not imply a zero conflict ratio.

### Automatic robot verification

With verification enabled, simulation markers, arm, gripper or end-effector action mappings, or joint action field names identify robot Episodes. Explicit egocentric markers and nonempty MANO mappings take precedence and retain the standard video route. An unclassified Episode stays on the standard route. Supply accurate semantic metadata for reliable routing.

For a robot Episode, every qualifying candidate is checked even at similarity 1. The verifier binds the candidate video and Episode to LeRobot metadata, then compares mapped joint commands and available gripper or hand actions on one clock. It accepts exact whole sequences or contiguous matches at a constant offset. Duration follows the same `min_match_seconds` and `min_match_fraction` policy as video. There is no stationary-interval filter. Identical replayed control programs can therefore match even with different scenes.

Cross-Dataset actions require matching robot type, units, control mode, reference frame, named dimensions and sample rate. A missing or incompatible mapping, insufficient evidence or a near numeric anchor sends the pair to video. Regular comparable trajectories without a common anchor reject the pair. Each examined match records `action_evidence.match` as `whole`, `segment`, `different` or `fallback`. Offsets are in seconds, with candidate time equal to query time plus offset.

The fallback searches only fixed time offsets. Each temporally confirmed window is vetoed if at least half of its aligned frame pairs show spatial conflicts across at least two of five time bins. The search can still confirm another window. Missing required spatial evidence produces an undetermined result. Fallback records the last checked conflict ratio and number of vetoed windows when available. The standard video route retains its existing speed search.


Regular Workers, Actors, and helpers all count toward the Stage instance limit. Total in-flight requests depend on the instance count times the per-instance limit. Account RPM and TPM limits are separate. Successful Tasks resume from their original checkpoints. Uncommitted Tasks may be recomputed, and the media cache is temporary. Adding a standalone Stage requires a new Execution. Healthy video vectors can still be reused.

See the [operation guide allowlist](../guides/operation.md#deployment-fields-you-can-change-when-resuming) for fields you can change when resuming the original Execution.

Verification adds source video reads, media caching, frame vector computation, and model request costs beyond vector index queries. Start with fewer candidates and smaller windows to verify correctness, then tune concurrency for the actual service limits.

## `opensearch`

Required fields are `binding_id`, `endpoint`, `instance_id`, `table_name`, `service_generation`, `model_revision`, and `dimension`. Optional fields and defaults are `username_env=OPENSEARCH_USERNAME`, `password_env=OPENSEARCH_PASSWORD`, `query_qps=100`, `timeout=30`, `max_retries=2`, `max_candidates=10000`, `visibility_timeout=120`, `visibility_poll_seconds=1`, `readback_component_abs_error=1e-6`, `search_params='{}'`, `reference_set=null`, `metadata_fields={}`, and `transport=null`.

With read contract v3, an installed vector transport provider can return `(None, block_size)` from `query_partitioning`. The execution adapter chooses the query pool width based on CPU capacity, pending block count, and the operator's working set budget. Read contract v2 still requires a positive integer Worker limit. Ray uses registered cluster CPU capacity, and the local serial adapter uses 1. Pool width is a per-Dataset upper limit. CPU and RSS across Datasets are not reserved by this setting. Transport QPS and in-flight limits apply independently. Existing positive integer Worker limits are still bounded by resources and block counts. The pool parallelizes read-only preparation and preserves input order for decisions.

The endpoint must be an HTTP(S) origin without credentials. `reference_set` includes `ref`, a 64-character `sha256`, and a positive integer `epoch`. Each metadata projection declares `type` and `missing`, plus either `metadata_key` or `stage_name+attribute`. Use field names `is_ego` or `meta_<name>`.

See [`DeploymentProfile`](../../recipe/deployment/configuration.py) and [`profiles.py`](../../recipe/deployment/profiles.py) for the implementation. Copy the minimal structure from the [example Deployment](../../examples/config/basic_208_deployment.yaml).
