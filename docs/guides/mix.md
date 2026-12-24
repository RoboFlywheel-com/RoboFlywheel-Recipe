# Adjust and compare Mix selections

Mix selects active Episodes from committed Govern Catalogs and produces a Manifest and Receipt. It does not rerun Govern automatically. Loosening a condition does not reactivate inactive Episodes. See the [Recipe reference](../reference/recipe.md#mixesnamesources) for the full field definitions.

In RSI, Mix selects data and experiences. Evaluation and promotion of Agent or model versions happen outside Mix. See the [framework architecture](../architecture/overview.md).

## 1. Membership and weights

| Field | Effect |
| --- | --- |
| `where` | Filters members by published Catalog columns |
| `frac` | Samples a fraction of the filtered result, in `[0,1]` |
| `seed` | Makes sampling repeatable. Govern inference volume is unaffected |
| `weight` | Records the normalized sampling weight of the source. Membership stays the same when only weight changes |

If a positive-weight source has no selected members, the Receipt sets `trainable=false` and records why. Changing only `weight` may leave Manifest membership unchanged. Training should still use the delivery weights from the new Mix. The caller implements the training sampler.

## 2. Adjust a selection in an existing Execution

Keep the old module, add a new Mix name, and update Training's `use`. If you change the Training configuration, use a new Training name as well. This reuses the original Govern and preserves the old selection.

```yaml
mixes:
  pretrain_v2:
    sources:
      - use: pusht
        where: {column: action_quality_score, op: ge, value: 0.5}
        frac: 0.8
        seed: 42
        weight: 0.7
      - use: sample
        weight: 0.3
training:
  preview_v2:
    use: pretrain_v2
    # Set the remaining Training fields to match the actual data
```

`where` can reference only columns published in the relevant Govern Catalog. If an upstream Receipt is missing, report it first. Mix does not run the missing work automatically. See the [operation guide](operation.md#deployment-fields-you-can-change-when-resuming) for execution and freezing rules.

## 3. Read back the Manifest and Receipt

Get the official Manifest URI from `artifact_ref` in the Mix module's `result.json`.

```python
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow.parquet as pq

path = Path(
    "outputs/basic_208/executions/basic-208/modules/mix/pretrain_base/result.json"
)
result = json.loads(path.read_text())
uri = result["artifact_ref"]["location"]["uri"]
manifest = Path(unquote(urlsplit(uri).path))
rows = pq.read_table(manifest).to_pylist()
receipt = json.loads(manifest.with_name("receipt.json").read_text())
print(len(rows), receipt["row_count"], receipt["trainable"])
```

The Manifest contains these main fields.

| Field | Purpose |
| --- | --- |
| `source_id/source_ordinal` | Govern source name and its ordinal in this Mix |
| `dataset_id/dataset_ordinal` | Dataset identity and its ordinal in the source descriptor |
| `episode_uid/source_order` | Episode UID and order within the source |
| `frame_count/data_path` | Frame count and relative location of source data |
| `read_descriptor_id` | Content identity of the frozen read descriptor |

The Receipt's `sources[]` records actual sources, normalized weights, member counts, and `selection_digest`. When comparing mixes, resolve ordinals to actual sources and Datasets first. A `source_ordinal` is local to its Manifest.

## 4. Compare two selections

There is currently no CLI for comparing Manifest members. Use `source_id + dataset_id + source_order + episode_uid` as the comparison key and count by actual source.

- Added members are `new set - old set`.
- Removed members are `old set - new set`.
- Retained members are the intersection.
- Check `old member count = removed + retained` and `new member count = added + retained`.

Report weight changes separately from membership changes. If source identities or descriptor evidence cannot be compared, report the gap and leave the counts unknown. Then read back the Training delivery for the new Mix and verify the actual samples, sources, and weights.
