---
name: recipe-extension
description: Build or update operator and storage backend extensions for RoboFlywheel Recipe. Choose public interfaces, implement declarations and adapters, register and configure the extension, and verify artifacts through the official entry point. Use for new processing capabilities or storage backends such as object stores. Use recipe-use to write and run recipes with existing components.
---

# Develop Recipe extensions

Deliver an extension that integrates, runs, and produces verifiable results in the user's project. Check existing components first. Add the extension through public interfaces and keep built-in registries and vendor or business branches out of the framework changes.

## Choose the extension type

| User need | Read |
| --- | --- |
| Add Episode scores, tags, annotations, or derived outputs | [operators.md](references/operators.md) |
| Replace OSS with S3, or add a Dataset source or artifact storage backend | [storage.md](references/storage.md) |
| Combine existing components, adjust a selection, prepare Docker or ECS, or resume a run | [recipe-use](../recipe-use/SKILL.md) |

Read only the relevant branch. Use the [operator extensions](../../docs/extensions/operators.md), [storage extensions](../../docs/extensions/storage.md), and [tool reference](../../tools/README.md) for interface signatures, SDK examples, and configuration fields. This Skill relies on those definitions.

## Workflow

1. Get the goal, input and output meanings, environment, and existing implementation from the current project. Define representative inputs, expected outputs, and failure behavior first. Ask only for essential details that are missing. Establish whether models or cloud resources are needed from the task.
2. Check the Recipe version, public interfaces, and existing extension patterns. Operators use the single-file entry point, and storage uses the provider registry. Keep the two mechanisms separate. If a public extension point is missing, report the gap and keep core and private fields untouched.
3. Validate parameters and configuration before preparing data, models, or backends. Keep the implementation, tests, recipes, and dependency notes in the user's project. Keep the framework independently usable and credentials and private data out of extension code and images.
4. Run the smallest verifiable input through the official entry point and read back the artifacts. Declarations, registration, and unit tests are intermediate checks. Complete any additional checks required by the consuming project.
5. After changing code or implementation identity, check the freezing and recovery rules and preserve prior artifacts. Keep execution within the approved scope. Obtain authorization for any new cloud writes or costs.

Commands for generating operator skeletons, looking up components, and loading a custom provider from the CLI are not yet available. The S3 documentation describes an adapter to implement. S3 is not built in.

## Delivery and completion

- Deliver implementation files, interfaces and field semantics, dependencies and versions, registration and loading code, a minimal Recipe and Deployment, and repeatable commands.
- Provide validation inputs, independently computed expectations, read-back values, Execution and Run IDs, Receipt and artifact references, and test results. Include failures and checks that were not run.
- For operators, show that actual outputs match the declarations and algorithm. For storage, show that the new provider was called and meets the required read, commit, conflict, recovery, and close behavior.
- Report local, simulated transport, real cloud storage, container, and multi-node results separately. If the target environment is unavailable, record `Not run`, the blocker, and the remaining command. Limit claims to the verified environment.

This Skill and its references come with the public source tree, which is the base for relative links. If you have only the Skill or wheel, locate the matching public docs and examples separately. There is currently no resource export command. Use public material for the public deliverable.
