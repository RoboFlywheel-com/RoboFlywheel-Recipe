# Operator extension workflow

Read this when developing an Episode Operator or Driver Converge. See the [operator extension guide](../../../docs/extensions/operators.md) for the full single-file example, configuration, and interfaces. This reference covers the steps from requirements through verification.

## 1. Define inputs, outputs, and scope

- Check whether existing operators can meet the need through configuration or composition. Record the registered name, algorithm goal, and representative inputs. Reuse existing implementations instead of duplicating them under a new name.
- Identify the fields, views, and time range actually read. Define the meaning, type, unit, value range, nullability, and empty-input behavior of scores, tags, annotations, and derived files. Establish independently computable expectations before implementation.
- API v1 uses `recipe.stage.Operator` for Episodes. API v2 supports a directly declared **Driver Converge**. Use separate public contracts for `DATASET_WORKER` Converge, Readers, and storage providers, which are outside this single-file entry point.

## 2. Write the single-file implementation

Start from the minimal implementation in the extension guide and save one Python file in the user's project. Declare one concrete Operator directly, or declare one Driver Converge directly with API v2. Include the following.

| Content | Implementation requirements |
| --- | --- |
| Version and registration | Declare api_version and requires_recipe in `STAGE_EXTENSION`. Register a stable, unique name with `@component`. Set the compatibility range from tested versions |
| Parameters and validation | Check defaults, types, ranges, and combinations before creating heavy resources. Match constructor arguments to the recipe and reject unknown configuration |
| Output declarations | Declare actual scores, attributes, and defaults. Set Catalog visibility and output mappings as needed. Declare physical types for attributes in code |
| Algorithm and state | Record scores, attributes, tags, and state through the Episode interface. Preserve source identity and inactive decisions. Keep Episodes in the Task |
| Retry properties | Declare determinism, idempotence, and side effects accurately. Make external writes idempotent before promising safe retries |
| Dependencies and models | Use runtime and model asset declarations for preparation and loading. Keep inference, model loading, and implicit dependency installation out of module import, registration, and construction |
| Derived files | Use framework output declarations and publication interfaces. Preserve source data and keep vendor SDKs out of business processing logic |

See [`recipe.stage`](../../../recipe/stage.py) for the SDK and the [single-file extension interface](../../../recipe/stage_extensions.py) for loading. The framework executes trusted Python without a sandbox. Load only extensions explicitly selected for the task.

## 3. Create a minimal recipe and load it explicitly

Keep a valid Reader under a named Govern module in the full Recipe, add the extension's registered name and parameters, and configure a Writer. Enable Catalog for Mix filtering and verify that it publishes the field. Follow the YAML structure in the extension guide and use its documented fields.

```bash
recipe-run --config recipe.yaml --deployment deployment.yaml \
  --stage-file user_score.py --execution-id operator-v1
```

Resolve file paths from the command's working directory. In Python, use `recipe.run(..., stage_files=[...])`. For Docker, use `recipe-docker create/build --stage-file` to package the selected files. Prepare additional dependencies on the Driver and Workers or in the image.

`recipe-verify pipeline --config govern.yaml --stage-file user_score.py` checks one LeRobot Govern configuration. Pass a standalone Govern configuration and verify algorithm correctness separately. See the [tool reference](../../../tools/README.md) for arguments and limits.

## 4. Run, read back, and check

1. Use two small Datasets to check source identities through the official entry point. Generate inputs in the user's test directory without private data or core test helpers.
2. Use official references from module `result.json` and Receipts to read Governance, Annotation, Catalog, and any derived files. Check values, types, states, and related outputs for Episodes that should run, then compare with independent expectations.
3. Cover relevant invalid parameters, empty inputs, missing fields or media, already inactive Episodes, algorithm edge cases, and output mappings. Parameter errors should surface before data, models, or backends are started. For model-based algorithms, verify model execution and assess algorithm accuracy separately.
4. Repeat the same configuration to check artifact reuse. If interruption or external writes are in scope, verify promised idempotence and recovery separately. Use a new Execution after changing operator code. Resume the original Execution with the original frozen version.

The sample `demo_score=0.75` only demonstrates integration. Validate real algorithms with their own inputs and expectations. See [recipe-use execution and verification](../../recipe-use/references/execution-and-verification.md) for running and reading back artifacts.

Deliver the implementation, field descriptions, dependencies, a minimal recipe, and verifiable commands and artifacts. Check actual outputs even if the class loads, the command exits 0, and the Catalog file exists.
