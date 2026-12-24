# Use your own Dataset

The standard built-in Reader is `lerobot`, which reads LeRobot v2.1 Datasets. For format details, see the [official LeRobot documentation](https://huggingface.co/docs/lerobot). Use `lerobot_repeat_benchmark` only for throughput benchmarks. See the [component catalog](../reference/components.md#reader) for components and extras.

## 1. Prepare the input

`govern.<name>.reader.paths` can point to a complete Dataset root or a collection root containing multiple Datasets. Use neither a video directory nor a single Parquet file. A collection root discovers multiple Datasets. Check the actual discovery list first and use a Dataset root when you want to sample a single Dataset.

For small public inputs, see the [two-Dataset example](../../examples/data/synthetic_208/README.md). The operator's required fields must exist. For example, `action_trajectory_quality` reads `action`, `observation.state`, and `timestamp` by default. Training `state/action/views` bindings must match the final read descriptor. Required Parquet columns, task information, and media must be readable when consumed, with matching frame counts and timestamps.

Trimming Parquet files or deleting Episodes from the middle can break index and metadata consistency. Use a separately generated small Dataset or explicitly narrow the set of Dataset roots.

## 2. Configure paths and storage

Resolve relative paths in a local YAML file from that file's directory. Deployment `storage.sources` defines input storage roots. Reader paths must map to a configured source. Keep source data read-only and configure work, checkpoint, and publication locations separately.

- Local POSIX. Check the paths and permissions visible to the Driver and Workers.
- OSS. Use full Dataset URIs, the built-in provider, and external credentials. See the [storage guide](storage.md).
- Docker and ECS. Check host and container paths separately. Verify the container path directly.

A Reader rejects overlapping local input roots such as `/data` and `/data/dataset-a`. Set weights without duplicating or overlapping paths.

A valid empty Dataset can produce a plan with zero Episodes. Empty data alone is valid. Missing metadata, mismatched declarations, and read failures are errors. An empty positive-weight source in Mix still produces `trainable=false`, so a zero-Episode plan alone cannot yield a trainable delivery.

## 3. Input fields and processing limits

| Situation | Configuration and verification |
| --- | --- |
| Datasets have different fields | Use `semantic_map` to map field semantics explicitly. Target names must be unique. Use `reader.dataset_pipeline` in YAML for Dataset-level processing |
| Limit the first run | Use a separate small Dataset or narrow the set of Dataset roots. Mix `frac`, `seed`, and `weight` do not reduce Govern source enumeration or inference |
| One Episode is very long | `max_episodes_per_task` only controls how many Episodes are grouped in a Task. It leaves each Episode, video, and model time window intact. Even at 1, the algorithm must handle a whole Episode |
| Source Episode indexes have gaps | By default, indexes increase consecutively from 0. Use the Reader's `allow_sparse_episode_indices` only if the source uses that convention. Duplicate indexes, wrong lengths, and missing payloads still require fixes |
| Metadata is valid but media reads fail later | Reader enumeration and configuration loading mainly validate facts available at that point. Fields and media are read on demand. Verify actual column values, decoding, frame alignment, and model requirements when consuming the data |
| A different media layout is required | Check what the Reader and operators actually support. A format declaration alone does not convert the input |

New content at the same source requires a new frozen identity. If the source version, file content, or field semantics change, choose a new Execution using the [execution identity rules](operation.md#2-configuration-and-execution-identity), then verify the official read descriptor and lineage again.

## 4. Start with a small validation run

You can run this check for **one Govern configuration**.

```bash
recipe-verify pipeline --config govern.yaml
```

This command binds components, compiles the plan, and enumerates LeRobot inputs. It accepts a single Govern configuration. A full Recipe with `govern/mixes/training`, model quality, and end-to-end business behavior require separate checks.

Next, run the full Recipe with two small Datasets and read back Governance and Catalog, the Mix Manifest, and Training samples. Verify each source's Episode count, fields, media, sample shapes, and behavior on repeated runs in addition to the exit code. See [Basic 208](../../examples/config/README.md) for a complete example.
