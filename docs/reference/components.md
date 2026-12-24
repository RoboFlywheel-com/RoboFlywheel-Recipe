# Built-in components and dependencies

Use registered names in a Recipe. The source filename may differ from the registered name. A module without `@component(..., kind=READER)` is not a standalone Reader.

## Reader

| Registered name | Purpose | Required parameters | Dependencies and limits |
| --- | --- | --- | --- |
| `lerobot` | Reads LeRobot v2.1 Datasets | `paths`. See the [source](../../recipe/govern/stages/readers/lerobot_v21.py) for optional parameters and defaults | `lerobot`, `ray`, and `checkpoint`. The public Basic 208 example uses this path |
| `lerobot_repeat_benchmark` | Repeats physical inputs with distinct benchmark identities to measure throughput | `paths` | For benchmarks only. Use separate components for production reads, deduplication, or training sampling |

`lerobot_remote.py` implements remote input support. `ref_source.py` is an internal MultiPass Stage. Neither is a configurable Reader type. See the [Dataset guide](../guides/datasets.md) to use your own data.

## Writer, Dataset Stage, Aggregate, and Converge

| Type | Registered name | Purpose |
| --- | --- | --- |
| Writer | `governance_sidecar` | Publishes Parquet Governance, Annotation, and Catalog. See source for optional `catalog` settings |
| Dataset Stage | `dataset_format_validation` | Validates Dataset metadata |
| Dataset Stage | `dataset_semantic_parsing` | Parses field semantics from a local schema or an LLM |
| Dataset Stage | `action_trajectory_statistics` | Precomputes Dataset-level statistics for trajectory quality scoring |
| Dataset Stage | `fisheye_calibration` | Produces fisheye calibration candidates |
| Dataset Stage | `fk_calibrator` | Calibrates an FK Profile |
| Aggregate | `embedding_dedup` | Runs exact global deduplication with FAISS |
| Aggregate | `task_diversity` | Summarizes task diversity |
| Aggregate | `trajectory_clustering` | Clusters trajectories |
| Converge | `dataset_embedding_dedup` | Chooses representatives within each Dataset and records independent Global facts. See [multi-pass vector deduplication](recipe.md#multi-pass-vector-deduplication) for the vector pipeline and scheduling |

In YAML, configure Dataset Stages with `reader.dataset_pipeline`. In Python, `dataset_stages` passes instantiated Stages to the Reader constructor. Place Aggregate under `govern.<name>.aggregate` and use a `converge` entry in `pipeline` for Converge. See the [operator catalog](operators.md) for regular Operators.

```yaml
reader:
  type: lerobot
  paths: [/path/to/dataset]
  dataset_pipeline:
    - dataset_format_validation: {}
```

## Choose extras

Install from the source root, as shown below.

```bash
python -m pip install '.[lerobot,ray,checkpoint]'
```

| Extra | When to install |
| --- | --- |
| `lerobot` | LeRobot Reader and NumPy, Arrow, and SciPy field and trajectory processing |
| `ray` | Local or clustered Ray execution |
| `checkpoint` | LMDB checkpoints, required for Govern execution |
| `media` | Video decoding, OpenCV, images, and media quality operators. Also install system `ffmpeg` |
| `models` | External model HTTP client. [Hugging Face downloads](../guides/model-assets.md#hugging-face-downloads) require a separate installation. |
| `training-samples` | Base dependencies for Evo and RFW encoding and local readback |
| `training-rfw` | RFW encoding, including `training-samples` |
| `training-trace` | Reading and processing Trace training data |
| `training-loader` | Reading through PyTorch `TrainingDataset` and DataLoader |
| `faiss` | FAISS vector indexing and deduplication |
| `fk` | FK calibration and consistency checks |
| `diversity` | Task diversity, trajectory clustering, and plotting |
| `oss` | Built-in Aliyun OSS provider |
| `metrics` | Prometheus metrics export |
| `gpu` | NVML GPU detection. Install CUDA, drivers, and model runtimes separately |
| `quality` | Ruff and build tools |
| `test` | pytest and coverage |
| `dev` | Core development dependency set. Regular users can install only the extras they need |

Install system requirements separately from Python dependencies. Video requires ffmpeg. GPU operators require compatible drivers, CUDA, and frameworks. Cloud storage needs network access and credentials. Prepare external model repositories according to each operator's instructions.
