# Training delivery reference

The Training module result contains the official `artifact_ref`. POSIX Training also includes `consumer_delivery.manifest_path` so local consumers can find `delivery.json`. Follow these references to locate the delivery instead of relying on filenames or directory timestamps.

## Delivery layout

| Object | Purpose |
| --- | --- |
| Training Receipt | Records delivery identity, sources, weights, sample contract, and official references such as library and stats |
| `consumer/deliveries/<identity>/delivery.json` | Local delivery entry point with its own digest and references to the Receipt and source files |
| `consumer/objects/<sha256>` | Content-addressed objects for delivery, Receipt, manifest, index, stats, and sample shards |
| library manifest/index | Describes Datasets, field dimensions, view order, Episode boundaries, and sample locations |
| stats / normstats | Stores source statistics. A Trace delivery may also reference separate normalization statistics |

Keep the entire `consumer/` directory when moving a local delivery. `LocalTrainingSamples` checks the delivery and Receipt digests, then checks object size and SHA-256 before first use. Corrupt files cannot be silently replaced.

## Raw sample records

`samples[index]` returns a dictionary with six fields. The index must be a non-negative integer.

| Field | Contents |
| --- | --- |
| `dataset_key` | Source binding name |
| `state` | Numeric state with shape `(state_dim,)` |
| `action` | Numeric action window with shape `(action_horizon, action_dim)` |
| `prompt` | String for the source task |
| `image_bytes` | Encoded image bytes keyed by view |
| `view_order` | Ordered view names matching the keys in `image_bytes` |

State and action values must have the correct shapes and contain only finite values after conversion to numeric arrays. Sources can retain different native state and action dimensions. The caller handles training batches and model input conversion.

`samples.bounds` describes each source's boundaries in the global index. `weight` is downstream sampling metadata. **Delivery membership and global index order stay the same.**

## Metadata and statistics

| Accessor | Returns |
| --- | --- |
| `samples.sources` | Source, manifest, and statistics metadata in delivery order |
| `samples.embodiment_map` | Mapping from embodiment names to integer IDs |
| `samples.stats_by_dataset` | Statistics dictionary for each Dataset |
| `samples.normstats_paths_by_dataset` | Verified statistics file paths |
| `samples.normstats_by_dataset` | Statistics read from those files |
| `samples.read_trace(index)` | Trace data for the given sample in a Trace delivery |

`TrainingDataset` exposes the same raw records and provides `sources`, `bounds`, `embodiment_map`, `normstats_paths_by_dataset`, and `normstats_by_dataset`. For raw statistics, use source metadata in `sources`. It has no `stats_by_dataset` property. `include_trace=True` requires Trace for every source.

## PyTorch lifecycle

`TrainingDataset` validates metadata at construction and closes the temporary reader. Each process then opens its own reader as needed. `build_dataloader` has the following behavior.

- Requires an explicit sampler. The caller manages shuffling, weights, seeds, epochs, and ranks.
- Uses `collate_records` by default to preserve order, bytes, native dimensions, and Python types. The caller implements model-specific batching.
- Rejects prefetch, persistent workers, and multiprocessing context settings when `num_workers=0`.
- Propagates read and verification exceptions to the caller. Cleanup stops dispatching new samples.

The data loader reads only trusted, immutable local deliveries. `TrainingDataset` compares the delivery digest when opening or reopening a reader. It verifies and caches object contents the first time they are used. An open reader does not check for in-place changes on each read. Create a new immutable delivery to publish changes.
