# Built-in operators

Add regular Operators under `govern.<name>.pipeline` as `- <registered-name>: {parameters}`. The tables list required parameters and runtime dependencies. For optional parameters, defaults, and full validation, see `validate_configuration` in the linked source. The tables omit factory parameters injected by the framework. See the [component catalog](components.md) for dependencies and the [extension guide](../extensions/operators.md) for custom operators.

## Data, trajectories, and annotation

| Registered name | Purpose | Required parameters and dependencies |
| --- | --- | --- |
| [`action_trajectory_quality`](../../recipe/govern/stages/operators/action_trajectory_quality.py) | Computes trajectory quality scores without filtering Episodes directly | None |
| [`action_transform`](../../recipe/govern/stages/operators/action_transform.py) | Creates derived action and state fields using explicit mappings | `fields` |
| [`field_statistics`](../../recipe/govern/stages/operators/field_statistics.py) | Computes Episode or Dataset field statistics | Either `fields` or `dataset_fields`. Govern `statistics.fields` is also available |
| [`episode_format_validation`](../../recipe/govern/stages/operators/episode_format_validation.py) | Reports Episode data or media format issues without filtering or rewriting | None |
| [`fk_consistency_validate`](../../recipe/govern/stages/operators/fk_consistency_validate.py) | Compares logged end-effector poses with URDF FK | `profile`. Requires `fk` |
| [`mano_sgslerp`](../../recipe/govern/stages/operators/mano_sgslerp.py) | Smooths 200-D MANO state and reconstructs the next absolute action | None |
| [`pose_representation_conversion`](../../recipe/govern/stages/operators/pose_representation_conversion.py) | Converts specified rotation slices and preserves the original fields | `conversions` or `target_type` |
| [`robot_alignment`](../../recipe/govern/stages/operators/robot_alignment.py) | Produces aligned fields for training under an explicit alignment contract | `alignment` or `alignment_path`. A versioned contract also requires `source_uri` and `episode_keys`. Next-row actions also require `terminal_action` |
| [`video_keyframe_detection`](../../recipe/govern/stages/operators/keyframe_detection.py) | Detects keyframes from actions, states, and upstream hand results | None |

## Video, quality, and generative annotation

| Registered name | Purpose | Required parameters and dependencies |
| --- | --- | --- |
| [`camera_motion_filter`](../../recipe/govern/stages/operators/camera_motion_filter.py) | Measures camera motion without filtering directly | No required parameters. Requires `media` |
| [`video_quality`](../../recipe/govern/stages/operators/video_quality.py) | Computes video quality scores for sharpness, freezing, corruption, and other issues | No required parameters. Requires `media` |
| [`video_resize_encode`](../../recipe/govern/stages/operators/video_resize_encode.py) | Resizes and re-encodes specified views | `views`. Requires `media` |
| [`video_undistortion`](../../recipe/govern/stages/operators/video_undistortion.py) | Produces undistorted H.264 video and projection parameters | None |
| [`episode_tagging`](../../recipe/govern/stages/operators/episode_tagging.py) | Uses a compatible LLM service to generate action, environment, and object tags | `model` and `base_url`. Requires `models`, plus `media` for video reads |
| [`subtask_annotation`](../../recipe/govern/stages/operators/subtask_annotation.py) | Describes keyframe segments and publishes an Annotation sidecar | `model` and `base_url` |
| [`video_caption`](../../recipe/govern/stages/operators/video_caption.py) | Generates bilingual descriptions for multi-view Episodes | `model` and `base_url` |
| [`video_embedding`](../../recipe/govern/stages/operators/video_embedding.py) | Records a normalized vector per media stream and can write to FAISS | `model_id` and `base_url` |
| [`embedding_dedup_verification`](../../recipe/govern/stages/operators/embedding_dedup_verification.py) | Verifies direct candidates from matching and retains JSON v4 evidence output. Episode filtering stays separate | `candidates_from`. Requires an upstream Converge in candidate mode, plus `media` and a frame model service when enabled |
| [`opensearch_embedding_similarity`](../../recipe/govern/stages/operators/opensearch_embedding_similarity.py) | Saves TopK similarity evidence and can filter against Global references | `scope`, `feature_from`, and `top_k`. Also requires Deployment `opensearch` |

## Hands, people, and external model runtimes

In addition to Python extras, these operators may require model weights, external source code, GPUs, and separate runtimes. See the [model assets guide](../guides/model-assets.md) first. The framework injects the external Python, repository, and checkpoint paths for `dynhamer_hand_pose` and `mano_visualization` from `CURATOR_DYNHAMER_PYTHON`, `CURATOR_DYNHAMER_ROOT`, and `CURATOR_DYNHAMER_CHECKPOINT_ROOT`. Keep those paths out of the Recipe.

| Registered name | Purpose | Required parameters and dependencies |
| --- | --- | --- |
| [`hand_bbox`](../../recipe/govern/stages/operators/hand_bbox.py) | Uses SAM3 for detection and segmentation, publishes sampled MP4 and JSONL, and can compare against source poses | CUDA/BF16 GPU, media dependencies, and the fixed SAM3 assets and dependencies declared by the Stage |
| [`dynhamer_hand_pose`](../../recipe/govern/stages/operators/dynhamer_hand_pose.py) | Runs Dyn-HaMR hand-pose estimation in an isolated subprocess | No required parameters by default. `camera_backend=vipe/provided` also requires `camera_path` |
| [`mano_visualization`](../../recipe/govern/stages/operators/mano_visualization.py) | Creates visualizations with the Dyn-HaMR MANO renderer | None |
| [`track4world_trace`](../../recipe/govern/stages/operators/track4world_trace.py) | Publishes a single-view trace video, data archive, and metadata | No required parameters. Also requires Deployment `track4world` |
| [`vipe_camera_pose`](../../recipe/govern/stages/operators/vipe_camera_pose.py) | Runs ViPE in a GPU Actor and keeps the validated NPZ | None |

Ship demo and test components with the caller's recipe through [single-file Stage extensions](../extensions/operators.md).

## Use outputs

For fields used in Mix filters, declare `catalog_visible: true` in the Stage's `outputs`. Attributes also need a physical type. Scoring records a value. Explicit filtering persists an inactive decision for the Episode. After execution, read back Governance and Catalog to verify keys, nulls, units, and Episode counts in addition to the exit code.
