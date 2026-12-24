# Recipe `'1.0'` field reference

Recipe describes processing logic. Cluster addresses, credentials, and CPU or GPU settings belong outside it. A full configuration must include a non-empty `govern`. You can omit it when adding Mix or Training modules to an existing Execution.

## Top-level fields

| Field | Required | Type or default | Description |
| --- | --- | --- | --- |
| `recipe.name` | Yes | Non-empty string | Recipe name. Keep it when adding modules within the same Execution |
| `recipe.schema_version` | Yes | String `'1.0'` | The number `1.0` is invalid |
| `govern` | Yes | Non-empty mapping | Keys are Govern module names |
| `mixes` | No | Mapping, empty by default | Keys are Mix module names |
| `training` | No | Mapping, empty by default | Keys are Training module names |

## `govern.<name>`

| Field | Required | Default or allowed values | Description |
| --- | --- | --- | --- |
| `reader` | Yes | Component mapping | See the [component catalog](components.md#reader) for registered names and parameters |
| `pipeline` | Yes | List, may be empty | Declares Operators or Converge in order |
| `writer` | Yes | Usually `governance_sidecar` | Publishes Governance, Annotation, and Catalog |
| `aggregate` | No | `[]` | List of Dataset-level aggregate components. Keep outside `pipeline` |
| `failure_policy` | No | See below | Retry and skip policy |
| `materialization.source_passthrough` | No | `none` or `all` | Whether to retain unmodified source fields and media |
| `statistics.fields` | No | None | Declares field statistics. Equivalent to adding `field_statistics`. Use one or the other |
| `video_downsample` | No | See below | Generates a lower-resolution version on demand when accessing media |

### Reader, Writer, and Pipeline components

Write regular components as `- <registered-name>: {parameters}`. Write Reader and Writer entries as `type: <registered-name>` with parameters at the same level. Configure `cpus`, `gpus`, and `resources.cpus/gpus` in Deployment only.

Pipeline entries can also include the following fields.

| Field | Default | Description |
| --- | --- | --- |
| `outputs.scores/tags/attributes` | Empty | Output declarations. Each supports `key`, `name`, `catalog_visible=false`, `required=false`, and `type`. Attributes require a physical type |
| `requires` | `[]` | Upstream Stage addresses within the same Govern |
| `when` | None | Conditional execution. Must include `field.{stage,kind,key}` and `range.{min,max,include_min,include_max}` |
| `on_false` | `skip_remaining` | `skip_stage` or `skip_remaining`. Only with `when` |
| `on_missing` | `run` | Currently only `run` is supported |

```yaml
when:
  field: {stage: pipeline.0.video_quality, kind: score, key: video_blur_score}
  range: {min: 0, max: 1, include_min: true, include_max: true}
```

`kind` is `score` or a numeric `attribute`. `range.min/max` are required. `include_min/include_max` are optional and both default to `true`. Bounds must be finite, and the interval must be non-empty and in order.

Conditions refer to the upstream Stage's logical output key before any Catalog column rename. `on_false=skip_stage` skips only the current Stage. The default `skip_remaining` skips the rest of the standard Pipeline for that Episode. A missing or null value uses `on_missing=run` and **continues execution**. Skipping, explicit filtering, and failure are distinct governance facts. Leave an uncomputed score absent instead of substituting 0.

A Converge entry uses `converge.op`, component parameters, and `provider`. Use this syntax separately from regular components. Two Converge entries cannot be adjacent. See `InlineEvidenceProjection` and `CandidateGraphReference` for the provider structure.

#### Multi-pass vector deduplication

`dataset_embedding_dedup` is a Converge component, separate from standalone Episode operators and the `embedding_dedup` Aggregate. It splits Govern into **Pass 1 preprocessing → Converge deduplication decisions → Pass 2 application of decisions and artifact writes**. This requires checkpoints and disk space for intermediate Task state.

`feature_from` is required and must reference an earlier Stage that produces vectors. Use the actual Pipeline address, for example `pipeline.0.video_embedding`. With `scope=dataset|global|both`, `global` and `both` require Deployment `runtime.multipass_schedule=all_pass1` at load time. `dataset` has no such scheduling requirement.

```yaml
pipeline:
  - video_embedding:
      output_mode: opensearch
      model_id: embedding-v1
      base_url: https://embedding.example.invalid
      dimension: 1536
  - converge:
      op: dataset_embedding_dedup
      feature_from: pipeline.0.video_embedding
      scope: global
      similarity_threshold: 0.99
      provider:
        type: inline_evidence
        fields: {operator_results: operator_results}
```

The corresponding Deployment includes `runtime.multipass_schedule=all_pass1`. This example's `video_embedding.output_mode=opensearch` also needs a real model service and a Deployment `opensearch` binding. Use either `similarity_threshold` or the per-scope `dataset_similarity_threshold/global_similarity_threshold` fields. See the [resource sizing guide](../guides/resource-sizing.md#multi-pass-task-state-and-nas-spill) for intermediate state capacity and NAS spill.

Video temporal verification is off by default. To use it, set Converge to `result_mode: candidates` and `evidence_only: true`, then add a regular Operator after it.

```yaml
  - embedding_dedup_verification:
      candidates_from: pipeline.1.dataset_embedding_dedup
```

Matching persists only candidates actually retrieved. Verification runs per Episode with standard Task concurrency and cooperation, then produces the existing four public fields and JSON v4. Intermediate candidate attributes stay out of public Governance and Catalog columns. In the new mode, Dataset scope compares against earlier Episodes only, whether or not they are ultimately retained. The old matching and filtering mode still uses its original representative set. With top-level Deployment `dedup_verification` enabled, robot Episodes first compare actions and fall back to video with spatial checks when necessary. Their matches carry `action_evidence` in the same JSON v4. On the standard video route, candidates that reach `upper_threshold` are direct evidence of duplication. Other candidates that meet the similarity threshold are resampled from video and checked using frame vectors, temporal alignment, match ratios, and independent holdout frames. Interpret a verification non-match separately from a runtime error. See the [Deployment reference](deployment.md#dedup_verification) for fields, defaults, and resource limits.

#### Vector dimensions, evidence, and deduplication decisions

- `video_embedding.dimension` is the model's frame vector dimension. The default `aggregation=temporal_ab3` doubles the final video vector dimension. `aggregation=mean` keeps it unchanged. In this example, `dimension=1536` yields a 3072-dimensional vector. Both the Deployment OpenSearch binding and the actual table must match the final dimension. Changing the model, aggregation, or sampling changes the feature identity. Changing only the table dimension cannot resume the existing Execution.
- `dataset_embedding_dedup` and `opensearch_embedding_similarity` have separate parameter limits. For the former, `top_k` defaults to 10 and ranges from 1 to 10. It caps published TopK evidence, with no effect on Govern sampling and no guarantee of complete candidate retrieval. `max_topk_bytes` limits evidence size. Check truncation and retrieval completeness. A short list does not establish that no other similar items exist.
- An enabled scope without a similarity threshold reports similarity only and does not filter from it. Set either the shared `similarity_threshold` or per-scope thresholds. These thresholds measure final video vector similarity. Frame similarity and duplicate probability are separate.
- Dataset scope chooses retained representatives within the current Dataset. Global scope records independent relationships to historical references from other Datasets. Global results leave the Dataset representative set intact. For `scope=both`, read back both results. An Episode can be unique within its Dataset and still have Global matches.
- In the old matching decision mode, only a confirmed drop filters a duplicate. Incomplete retrieval produces `undetermined` evidence and a failed decision, which affects active selection. Treat this separately from a unique result. Source data stays in place.
- `evidence_only=true` preserves the current Episode disposition and vector-side deduplication projection while publishing evidence only. Upstream inactive Episodes stay inactive. The mode currently requires exactly one vector view per Episode. If the Global threshold is enabled, `global_evidence_top_k` can range from 1 to 50. This limit provides no guarantee of complete retrieval or final selection.

After running, check `duplicate_state`, `dedup_result_json`, each scope's decision and reason, and its similarity in addition to the hit count. Video verification also requires matching feature keys and readable source videos. Record service permission errors, read failures, and throttling as explicit error evidence.

### `failure_policy`

| Field | Default | Constraints |
| --- | --- | --- |
| `max_attempts` | `3` | Positive integer, including the first attempt |
| `initial_backoff_seconds` | `1.0` | Non-negative finite number |
| `backoff_multiplier` | `2.0` | At least `1` |
| `max_backoff_seconds` | `30.0` | At least the initial backoff |
| `jitter_ratio` | `0.2` | `[0,1]` |
| `allow_skip` | `false` | Whether eligible failures can be skipped |
| `exhausted_action` | `terminate` | `skip` or `terminate`. `skip` requires `allow_skip=true` |

Set `max_failed_episode_ratio` in Deployment. Skips do not apply to source discovery or Writer prepare and finalize boundaries.

See the [operation guide](../guides/operation.md#retries-skips-and-failure-rates) for attempt counts, client retries, Task × Stage failure budgets, and failed, filtered, and skipped results.

### `video_downsample`

| Field | Default | Constraints |
| --- | --- | --- |
| `enabled` | `false` | Boolean |
| `threshold` | `1080` | Positive integer trigger threshold |
| `target_resolution` | `[640,480]` | Two positive even integers, width then height |
| `path` | `downsampled` | Safe relative path under the media cache |

## `mixes.<name>.sources[]`

A Mix allows only `sources`. The list must be non-empty and each source must be unique.

| Field | Required | Default or constraint | Description |
| --- | --- | --- | --- |
| `use` | Yes | Govern name in the current Recipe | Does not run upstream modules automatically |
| `weight` | No | `1` | Finite, non-negative number. At least one source must have a weight above 0. Normalized on publication |
| `where` | No | No filter | Refers only to published Catalog columns |
| `frac` | No | `1.0` | `[0,1]`. Filters first, then samples by fraction |
| `seed` | No | `0` | Integer for repeatable sampling |

Leaf nodes in `where` are `{column, op, value}`. Logical nodes are `{all: [...]}`, `{any: [...]}`, and `{not: {...}}`.

| Operator | `value` |
| --- | --- |
| `eq`, `ne`, `ge`, `gt`, `le`, `lt` | Scalar |
| `contains` | Scalar |
| `contains_all`, `contains_any`, `in`, `not_in` | Non-empty list |
| `is_null`, `not_null` | Omit the value |

## `training.<name>`

This section covers configuration. See the [Training guide](../guides/training.md) and [delivery reference](training-delivery.md) for reading and consuming a delivery.

| Field | Required | Default or constraint |
| --- | --- | --- |
| `use` | Yes | Mix name in the current Execution |
| `format` | Yes | `evo1_pickle_v1` or `aligned_pretrain_pad256_jpeg90_h50_v1` |
| `image_size` | For Evo | Positive integer. Fixed at `256` for RFW |
| `action_horizon` | For Evo | Positive integer. Fixed at `50` for RFW |
| `jpeg_quality` | For Evo | `1..100`. Fixed at `90` for RFW |
| `bindings` | Yes | Keys must exactly match Mix sources, and `dataset_key` must be unique |
| `trace.op` | No | Currently only `track4world_trace` |

All bindings require `state`, `action`, and `views`. `dataset_key` defaults to the source name, `action_space=unspecified`, and `view_aliases` defaults to the original names. Use 1–3 unique media keys for `views`. Optional `action_delta` contains `reference` (`same_frame_state` or `window_start_state`) and equal-length `action_indices/state_indices`. With trace configured, `trace_view` must be one of the main views.

RFW also requires two ordered views (main camera, wrist camera), `pose_contract=absolute_base_tcp_m_wxyz_gripper_0open_1closed`, `arm_key`, `target_version`, and `text_source=episodes|parquet`. With `text_source=parquet`, `text_field` is required. RFW rejects `action_delta` and fixes view aliases at `image_1/image_2`.

See the [end-to-end example](../../examples/config/README.md) for a runnable configuration with Training. For loader implementations, see [`recipe/schema.py`](../../recipe/schema.py), [`GovernSpec`](../../recipe/govern/spec.py), and [`TrainingSampleSpec`](../../recipe/training/sample_config.py).
