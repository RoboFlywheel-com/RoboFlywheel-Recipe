# Configure Recipe for a task

Read this when creating or adjusting configuration. Use the [Recipe](../../../docs/reference/recipe.md) and [Deployment](../../../docs/reference/deployment.md) field references and the [public examples](../../../examples/README.md) for runnable inputs. This page explains how to choose settings using those schemas.

## Recipe from goal to processing steps

1. **Define the deliverable.** Identify whether you need governance scores or annotations, a selection, or training samples. To compare changes, record the previous Execution, module names, and artifact references first.
2. **Check the input.** Use the [Dataset guide](../../../docs/guides/datasets.md) to confirm format and version, Episodes, state and action fields, and media views. Point a LeRobot example Reader to the complete Dataset root. Check `meta/`, `data/`, and the media the recipe uses. A video directory alone is insufficient.
3. **Choose Govern.** Check existing operators' purposes, parameters, input and output declarations, and dependencies. Confirm that they produce the fields the task needs. Order `pipeline` by dependencies. Check parameters, `outputs`, nullability, and Catalog visibility. Verify score units and direction from the contract. If existing components cannot meet the need, follow the extension workflow.
4. **Write Mix.** See the [Mix guide](../../../docs/guides/mix.md) for adjustment and comparison. `sources[].use` references a named Govern. `where` references columns actually published in its Catalog. Account for nulls and active state. `frac` and `seed` control sampling. `weight` sets source proportions and leaves members unchanged on its own.
5. **Write Training.** Point `use` to the target Mix. Match the `bindings` source names to the Mix sources. Use real data fields for state, action, and views, then choose the format, image size, and action window. Verify field names and dimensions on the user's data.

Keep the required structure from the [public Recipe](../../../examples/config/basic_208_recipe.yaml) and use string version `'1.0'`. Check the public contract for conditional execution, multi-pass processing, and global processing in that version before combining operators. See the [Recipe schema](../../../recipe/schema.py) and [Govern configuration](../../../recipe/govern/spec.py) as needed.

Preserve old artifacts. For Mix or Training changes only, add new module names, update downstream `use`, and keep the old module definitions. For changes to Govern inputs, logic, or external code, use a new Execution. See [diagnosis and resume](diagnosis-and-resume.md).

## Deployment for environment settings

Start from the [public Deployment](../../../examples/config/basic_208_deployment.yaml), use string version `'3'`, and bind the following.

| Area | What to check |
| --- | --- |
| `paths` | Set the Driver's local_root and each Worker's worker_root. When shared paths are needed, verify visibility and write access for each runtime identity |
| `storage` | Match sources to actual input URIs. Use an approved publication location separate from the input. Provide remote credentials through external profiles or the environment |
| `execution` | Use component declarations to set CPU and GPU resources, Task size, concurrency, memory, and failure policy. Start at a size the environment can handle and verify resource values locally |
| `runtime` | Configure local checkpoint and plan storage, model assets and caches, logs, and evidence. Keep dependencies and models compatible across Driver and Workers |
| `training` | Size sample preparation resources for the selection, sample size, and action window. Model training has separate resource requirements |

Relative paths in local configuration resolve from each YAML file's location. Recalculate paths after copying a template. Command-line `--stage-file` paths are relative to the command's working directory. Sources, model caches, and work directories have different read and write requirements. Preserve read-only directories when fixing permission issues.

Use fields supported by the installed version. Keep SSH and node addresses and storage SDK settings outside business Recipes. Load storage providers through their registry separately from Stage files.

If a valid field has unexpected behavior, first check [parameter units and resource boundaries](../../../docs/guides/resource-sizing.md#parameter-location-units-and-effective-settings), [Task × Stage failure budgets](../../../docs/guides/operation.md#retries-skips-and-failure-rates), and [storage and cache boundaries](../../../docs/guides/storage.md#paths-mounts-and-caches). Check Reader and Deployment packing conflicts, Task versus Actor Stage types, CPU and GPU requests versus actual model working sets, and process concurrency versus service rate limits before increasing limits.

## Docker and ECS

Use the [Docker and ECS section of the operation guide](../../../docs/guides/operation.md#5-docker-and-ecs) to prepare another environment for the same task. See the [ECS guide](../../../docs/guides/ecs.md) for fields, preflight, and lifecycle.

| Area | Local CPU | ECS |
| --- | --- | --- |
| Recipe logic | Verified Reader, operators, Mix, and Training | Reuse the logic. Verify changed input URIs explicitly before treating them as the same input |
| Work paths and storage | Local inputs and a writable work root | Bind container mounts and distinguish shared from node-local paths. Keep active Head checkpoints on local disk |
| Dependencies and images | Extras and system packages for the current environment | Pin the wheel and image identity, use compatible versions on Driver and Workers, and declare model, CUDA, and GPU dependencies |
| Resources and connections | Use local Ray and avoid an unintended external RAY_ADDRESS | Specify Head and Workers, SSH and networking, UID/GID, shm, CPU and GPU, and mounts for data, credentials, and model caches |

Docker configuration generates and builds an image, runtime Deployment runs the Recipe, and the separate ECS loader reads ECS configuration. Keep `ecs` outside runtime Deployment. See the [ECS guide](../../../docs/guides/ecs.md) for public configuration and invocation examples.

Use `recipe-docker create` to generate and inspect the context and commands. Only `build` invokes Docker. Report cluster file generation, local container execution, remote preflight, and real ECS execution separately. For a configuration-only request, deliver the files and commands without connecting to nodes or starting resources.

## Before delivering configuration

Check input paths, operator outputs used as filter columns, Govern → Mix → Training names and field bindings, artifact locations, and dependencies. State the run scope and expected results. Choose available checks from [execution and verification](execution-and-verification.md), and describe manual checks at their actual scope.
