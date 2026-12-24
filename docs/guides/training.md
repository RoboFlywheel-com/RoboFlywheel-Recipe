# Training guide

Training encodes a committed Mix selection into samples. Model training runs externally. See the [Recipe reference](../reference/recipe.md#trainingname) for all fields and the [Basic 208 example](../../examples/config/README.md) for end-to-end configuration and artifacts. After delivery, external training or research systems evaluate capabilities, update algorithms, and promote versions. See the [framework architecture](../architecture/overview.md).

## 1. Configure and run

`training.<name>.use` points to a committed Mix in the same Execution. Each `bindings` key must match a Mix source. Set `state/action/views` to the real fields in the source Dataset and verify the dimensions for that data. If you change a frozen Training configuration, add a new module name and update downstream references.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml \
  --execution-id data-v1 --modules training.preview
```

Before running Training alone, make sure the target Mix exists. The framework does not rerun Govern or Mix automatically. Omit `--modules` for a full first run.

### Input dimensions and sample counts

- Training reads the frozen data descriptors and files referenced by Mix. Scores and tags in a Governance Parquet do not supply state, action, or images. Required fields need readable payloads, semantic descriptors, and matching media.
- Sample preparation currently requires 1–24 dimensions each for state and action, finite numeric values, and non-empty selected Episodes. Parquet row counts, `timestamp`, view frame alignment, and Manifest frame counts must agree. Verify these conditions with real data after loading the configuration.
- `image_size` and `action_horizon` control image encoding and the action window. Robot state and action dimensions and robot alignment are outside their scope. `action_delta` computes differences only from explicit indices and the reference state. FK, IK, and unit conversion are outside its scope.
- `evo1_pickle_v1` creates N+1 records for an N-frame Episode, including one extra terminal record. A short window repeats the final target. Basic 208 has 2,080 frames plus 208 terminal records, for 2,288 samples. `action_horizon` does not multiply the sample count. RFW creates one record per source frame without the extra Evo terminal record.
- RFW requires two fixed views and the absolute TCP pose and gripper contract. Verify these requirements on the source. Declaring `pose_contract` does not convert mismatched actions. Currently, each RFW source binds exactly one native Dataset identity. Multiple Datasets in a collection root need separate sources. Trace artifacts must already exist. `include_trace=True` only reads them.

An empty positive-weight source in Mix yields `trainable=false`. Honor that flag when preparing a delivery. Sources may have different dimensions. The consumer handles the model's dimension alignment, normalization, image decoding, and sampling weights.

## 2. Locate and read back the delivery

Get the official delivery reference from the module's `result.json`. Here is the Basic 208 example.

```python
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from recipe.training.local_samples import LocalTrainingSamples

path = Path(
    "outputs/basic_208/executions/basic-208/modules/training/preview/result.json"
)
result = json.loads(path.read_text())
delivery = result["consumer_delivery"]["manifest_path"]

with closing(LocalTrainingSamples(delivery)) as samples:
    print(len(samples), list(samples.stats_by_dataset))
    sample = samples[0]
    print(sample["dataset_key"], sample["view_order"])
    print(np.asarray(sample["state"]).shape)
    print(np.asarray(sample["action"]).shape)
    print(sample["image_bytes"].keys())
```

`LocalTrainingSamples` accepts only non-negative integer indices. Basic 208 should have 2,288 samples, with action shapes of `(3, 2)` and `(3, 7)` for the two sources.

**Copy the entire `consumer/` directory.** `delivery.json` references `objects/<sha256>` files in that directory. Preserve the relative layout when moving a delivery. OSS Training returns an official `artifact_ref` in place of a local `consumer_delivery`. Local reading requires a trusted, immutable, fully materialized POSIX delivery.

## 3. Use PyTorch

Install the `training-loader` extra to use `TrainingDataset`. From the project
root, `uv sync --locked --extra dev --extra training-loader` selects the official
PyTorch CPU build on Linux. Other platforms use the default package index.

pip ignores uv's source settings. For a CPU-only Linux installation, start in a
clean virtual environment at the project root and install PyTorch first.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0+cpu'
python -m pip install '.[training-loader]'
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Expect `2.13.0+cpu None`. Installing the extra alone with pip on Linux can pull
in CUDA libraries. Use a separate environment for GPU Operators that require
an accelerator-specific PyTorch build.

`build_dataloader` requires an explicit sampler. The `range` below reads in order.

```python
from recipe.training.torch_loader import TrainingDataset, build_dataloader

dataset = TrainingDataset(delivery)
loader = build_dataloader(dataset, sampler=range(len(dataset)), batch_size=8)
for batch in loader:
    for record in batch:
        print(record["dataset_key"])
dataset.close()
```

The framework preserves raw records. The training program handles shuffling, weighted sampling, image decoding, normalization, and model-specific batches. Read weights from Mix or Receipt to configure sampling. They leave `TrainingDataset` order and membership unchanged.

With multiple processes, each opens its own reader as needed. The caller manages the sampler, random seed, epoch and rank, and custom `collate_fn`. Read or validation failures raise errors instead of substituting a random sample.

## 4. Statistics, Trace, and recovery

- `LocalTrainingSamples.stats_by_dataset` returns statistics by source. Both readers expose verified statistics file paths through `normstats_paths_by_dataset`. For `TrainingDataset`, read raw statistics from its `sources` metadata. It has no `stats_by_dataset` property.
- Use `TrainingDataset(..., include_trace=True)` only if all sources have Trace. The records then include a `trace` field.
- See the [delivery reference](../reference/training-delivery.md) for layout, indexes, and statistics.
- See the [operation guide](operation.md#deployment-fields-you-can-change-when-resuming) for recovery, module freezing, and editable Deployment fields.
