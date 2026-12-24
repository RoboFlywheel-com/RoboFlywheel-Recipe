---
name: recipe-use
description: Write or adjust RoboFlywheel Recipe configurations, set up local, Docker, or ECS environments, run Govern, Mix, and Training, and read back artifacts, diagnose failures, and resume execution. Use for data processing with existing components. Use recipe-extension to add an operator or storage backend.
---

# Process data with Recipe

Deliver runnable configurations and results that can be checked. If the user asks only for configuration or diagnosis, complete that work without starting a job.

## Identify the task and available material

- Get the input format and location, target artifacts, runtime environment, and existing Execution or upstream artifacts from the project and its configuration. Ask only for essential details still missing.
- Check the installed Recipe version and use the matching documentation, examples, and CLI `--help`. For module relationships, start with the [architecture](../../docs/architecture/overview.md).
- Relative links in this Skill start from the public Recipe source tree. If the host has only the Skill or wheel, locate matching public docs and examples first. There is currently no resource export command, and the package may lack those files. Report missing public resources and keep private material out of the public workflow.

## Read by task

| Current task | Read |
| --- | --- |
| Create or edit a Recipe or Deployment, or prepare Docker or ECS configuration | [configuration.md](references/configuration.md) |
| Run for the first time, run selected modules, reuse governance results, or verify a selection and training delivery | [execution-and-verification.md](references/execution-and-verification.md) |
| Diagnose configuration errors, failures, or stalls, resume, or prepare reproduction material | [diagnosis-and-resume.md](references/diagnosis-and-resume.md) |

Load only the relevant reference. Use the [Recipe](../../docs/reference/recipe.md) and [Deployment](../../docs/reference/deployment.md) references for fields, and the [operation guide](../../docs/guides/operation.md) and [tool reference](../../tools/README.md) for execution boundaries and command arguments. Use documented interfaces. To add an operator or storage backend, see [recipe-extension](../recipe-extension/SKILL.md).

## Execution decisions

1. Work backward from the desired result to identify required scores and tags, upstream Govern, Mix conditions, and Training fields. Then write the configuration. Reuse existing artifacts when sufficient and avoid implicit governance reruns.
2. Track separately what was unchecked, what parsed, what ran, and which artifacts met the task requirements. Currently, `recipe-verify pipeline` checks only LeRobot Govern. A full Recipe or Mix needs separate checks.
3. Resume the same configuration with the original Execution. For Mix or Training changes, use new module names and update downstream bindings. For changes to Govern input, logic, or extension code, use a new Execution. Preserve artifacts and checkpoints and follow the freezing rules.
4. Run within the user's authorization. Preparing Docker or ECS files alone does not authorize starting remote resources. For new costs or external writes, explain the scope and stop conditions. Continue within existing explicit authorization.

There is no dedicated CLI for component lookup, operator generation, general Mix preflight, or Manifest comparison. For manual checks or comparisons using existing read interfaces, explain what you checked and how.

## Delivery and completion

- Configuration tasks. Provide files, input, module, and output bindings, dependencies, and exact commands. State which configurations were checked and which steps were not run.
- Execution tasks. Provide versions, Execution and Run IDs, commands, official artifact references, and read-back results. Check scores, members, or samples against the user's goal as well as the exit code.
- Recovery and diagnosis tasks. Distinguish direct evidence, inferences, and unconfirmed items. Provide the fix, recovery identity, and verification results. Label skipped checks `Not run` and give the reason.
- For selection changes, report added, removed, and retained members and weight changes by actual source. For training data, also inspect actual samples and delivery references. Judge whether empty or partial results are acceptable against the task requirements.
