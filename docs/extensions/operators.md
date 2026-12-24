# Operator extensions

First check whether an existing operator meets your needs. If you need a new one, implement it in your own project. A standard Episode operator inherits from `Operator` and appears in the Recipe under its registered name. The built-in registry needs no changes. For runtime configuration, see the [operation guide](../guides/operation.md).

## 1. A minimal operator

Save this as `user_score.py`. It gives every active Episode a fixed score to demonstrate the interface. Real quality assessment requires its own scoring logic.

```python
import math
from recipe.stage import (
    ComponentKind, Operator, OperatorProperties,
    PipelineOutputDeclaration, PipelineOutputs, component,
)

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}


@component(name="user_score", kind=ComponentKind.OPERATOR)
class UserScore(Operator):
    GOVERNANCE_OUTPUTS = PipelineOutputs(scores=(
        PipelineOutputDeclaration("demo_score", "demo_score", catalog_visible=True),
    ))

    @staticmethod
    def validate_configuration(*, value=0.75):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("value must be a finite number in [0, 1]")

    def __init__(self, *, value=0.75):
        self.validate_configuration(value=value)
        super().__init__(name="user_score", properties=OperatorProperties(
            deterministic=True, idempotent=True,
            has_side_effects=False, allows_retry=True,
        ))
        self.value = float(value)

    def process_episode(self, episode):
        episode.record_score("demo_score", self.value, stage_name=self.name)
```

The file contains the version requirement, registration, parameter validation, output declarations, and algorithm. An API v1 file declares one Operator directly. The framework executes trusted Python in the extension file. Set the compatibility range to the framework versions you have verified.

## 2. Refer to the operator in a Recipe

Keep your Reader under `govern.<name>` in the full Recipe and add the following settings.

```yaml
pipeline:
  - user_score: {value: 0.75}
writer:
  type: governance_sidecar
  catalog: {enabled: true}
```

Pass the file explicitly at runtime. The path is relative to the command's working directory.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml \
  --stage-file user_score.py --execution-id user-score-v1
```

In Python, use `recipe.run(..., stage_files=["user_score.py"])`. This example uses `GOVERNANCE_OUTPUTS` to declare the default column. To change the output mapping, use `outputs` in the Recipe. See [PipelineOutputs](../../recipe/govern/spec.py) for the rules.

A scalar output passed between Stages can declare `governance_visible: false` (the default is `true`). It must also keep `catalog_visible: false`. The output is still passed along and restored through Episode and Task checkpoints, while staying out of the final public Governance and Catalog columns. The Writer must implement `bind_internal_outputs` to receive the declared internal output identities. Undeclared outputs still raise an error, so this setting applies only to declared fields.

For cross-Stage validation, a component can declare the pure static hook `validate_pipeline_configuration(*, parameters, recipe, index, registry)`. The framework calls it before constructing the component. The parameters include bound defaults and injected configuration. The hook must avoid reading data, loading models, or making network requests. At runtime, `bind_pipeline_inputs(inputs)` can bind unambiguous upstream component addresses. A component that needs its own Stage identity for persisted outputs can implement `bind_governance_stage_name(name)`. For Converge, the name matches `cvN` in the decision shard.

### Read committed Converge outputs locally

The standard Runner binds decision shards automatically. When composing the two Pass 2 Reader Stages directly, use the committed plan and the corresponding decision store. A v4 plan can reference Parquet rows by shard and row number. Its manifest identifies the decision store by digest, so the two directories can move independently.

```python
from recipe.govern.pipeline.multipass import CommittedControlStore
from recipe.govern.stages.readers import Pass2PlanShardTask, Pass2ReadAndSeedStage, Pass2RefSource

plan = CommittedControlStore(plan_root).load_pass2_plan_manifest()
decisions = CommittedControlStore(decisions_root)
source = Pass2RefSource.from_committed_plan(
    manifests, plan=plan, decisions_store=decisions
)
seed = Pass2ReadAndSeedStage(
    reader, decision_stage_name=decisions.load_decisions_manifest().segment
)
for shard in plan.shards:
    descriptor = Pass2PlanShardTask.from_shard(root=plan_root, shard=shard)
    for task in source.process(descriptor):
        episodes = seed.process(task).episodes
```

Use the original LeRobot `reader` and a `manifests` mapping keyed by Dataset ID. The local reader verifies each referenced shard before decoding the selected rows. Keep the decision store readable until seeding finishes. Inline v3 plans still support `Pass2RefSource(manifests)` alone.

## 3. Implement a real algorithm

| Topic | What to do |
| --- | --- |
| Inputs | Read existing Episode fields and media, and preserve the source identity. Keep data reads and model loading out of the constructor |
| Outputs | Use `record_score` for scores, `record_attribute` for attributes, and `add_tag` for tags. Match declarations to the actual keys and declare physical types for attributes |
| Governance state | Use the Episode state interface for explicit filtering and keep the Episode in the Task. The Operator wrapper adds a passed record on the normal success path |
| Field semantics | Document units, value ranges, denominators, views, nullability, and empty-input behavior. A field name alone cannot convey these details |
| Side effects and retries | Declare determinism, idempotence, and side effects accurately. Make external writes idempotent before allowing retries |
| Models and dependencies | Declare lifecycles with SDK types such as `StageRuntimeSpec` and `ModelAssetSpec`. Prepare the environment or derive an image for missing dependencies. Keep implicit pip installs out of the operator |
| Files and derived media | Use Dataset output declarations and publication interfaces. Preserve the source data. See `DatasetOutputDescriptor` |

See [`recipe.stage`](../../recipe/stage.py) for the Episode Operator SDK. You can also submit a Driver Converge with `--stage-file` or `runtime.stage_extensions.files` in Deployment. A Converge file declares `api_version: 2` in `STAGE_EXTENSION`, registers exactly one `ComponentKind.CONVERGE_OP` class, and exposes `ConvergeContract` and `converge(provider)`. In the Recipe, `converge.op` refers to it by its registered name. The framework freezes the file and executes it on the Driver in both multi-pass scheduling modes. Storage providers use a [separate registration mechanism](storage.md).

For video operators, [`recipe.stage_media`](../../recipe/stage_media.py) exposes lazy media access,
RGB frame iteration, blur measurement and Gaussian weighting. `allocate_sample_budgets` assigns
at least one frame to each selected stream with a positive candidate count, then distributes
the remaining budget proportionally to the remaining candidates. `compute_bbox_union_area`
returns the area in square pixels of the union of already clipped `BoxDetection` boxes
in `[x1, y1, x2, y2]` order. It ignores confidence scores.

## 4. Verify the integration

Run two small Datasets first. Read back Governance and Catalog and check that every Episode that should be processed has `demo_score=0.75`. Then check that an invalid `value` produces a parameter error. Cover empty input, already inactive Episodes, and the edge cases of the real algorithm.

Use the run output to find module results, Receipts, and artifact locations. Loading the class and exiting with code 0 are only intermediate checks. Verify the published contents too. The framework freezes a snapshot of the code and dependencies and distributes it to Workers. Use a new execution ID after changing the code. The original Execution resumes with its original snapshot. Additional dependencies must still be available on the Driver and Workers or in the image.
