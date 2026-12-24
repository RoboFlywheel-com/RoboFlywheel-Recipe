# Public documentation

This tree holds the versioned public documentation. Start with the architecture and runnable examples, then use the field references and task guides.

| Entry point | Content |
| --- | --- |
| [architecture/](architecture/overview.md) | RSI data-governance foundation, minute-level recipe construction, module responsibilities, execution and artifacts |
| [Recipe fields](reference/recipe.md) · [Deployment fields](reference/deployment.md) | Author-facing configuration references |
| [Components and extras](reference/components.md) · [Operators](reference/operators.md) | Built-in Readers, component roles, operator parameters and dependencies |
| [Third-party model terms](third-party-licenses.md) | Restrictions on model use, training data, and redistribution |
| [Training](guides/training.md) · [Delivery](reference/training-delivery.md) · [Datasets](guides/datasets.md) · [Mix](guides/mix.md) | Training consumption, custom inputs and selection workflows |
| [Operation](guides/operation.md) · [Resume](guides/operation.md#4-resume-from-a-checkpoint) · [ECS](guides/ecs.md) · [Storage](guides/storage.md) · [Model assets](guides/model-assets.md) · [Resource sizing](guides/resource-sizing.md) | Run/recovery, deployment, model caching/offline reuse and tuning |
| [Operator extensions](extensions/operators.md) · [Storage extensions](extensions/storage.md) | Public extension contracts and verification |
| [../examples/](../examples/README.md) | Commands for every Recipe/Deployment pair, test cases and environment-specific acceptance |
| [../tools/](../tools/README.md) | Public CLI and Python entry points, inputs, outputs and verification limits |
| [../skills/](../skills/README.md) | Task workflows for using recipes and developing extensions |

For settings and behavior that are easy to confuse, see [parameter units, resources, and OOM](guides/resource-sizing.md#parameter-location-units-and-effective-settings), [retries and failure budgets](guides/operation.md#retries-skips-and-failure-rates), [checkpoint resume](guides/operation.md#4-resume-from-a-checkpoint), [resume requirements](guides/operation.md#what-resume-depends-on), [caching and materialization](guides/storage.md#paths-mounts-and-caches), [deduplication evidence and decisions](reference/recipe.md#vector-dimensions-evidence-and-deduplication-decisions), and [Training inputs and sample counts](guides/training.md#input-dimensions-and-sample-counts).

Internal ADRs, development plans, operational records, private datasets, and business configurations stay in the consuming repository. Public contracts and guides must be written against this repository's actual code and tests; private material is not copied automatically.
