# Framework architecture

Recipe provides **data governance and selection** for agents that improve themselves through Recursive Self-Improvement (RSI). Researchers can **build a new recipe in minutes** and quickly adjust governance rules, selection conditions, and source proportions on the same input. This supports **repeatable controlled experiments** and **reduces the cost of implementing and iterating on RSI**.

Recipe turns demonstrations, interaction trajectories, and experiment data into reusable, traceable data assets through governance in Govern, selection and composition in Mix, and delivery in Training. Data quality evaluation serves governance only. External systems handle model training, capability evaluation, algorithm promotion, and Agent updates. Mix does not select model or Agent versions. The roles are shown below.

```mermaid
flowchart LR
    subgraph Recipe[Recipe data governance and delivery]
        direction LR
        G[Govern<br/>Quality governance] --> M[Mix<br/>Selection and composition]
        M --> T[Training<br/>Traceable data delivery]
    end
    D[Demonstrations / interaction trajectories / experiment data] --> G
    T --> R[External research and evaluation systems<br/>Capability evaluation / algorithm updates / version promotion]
    R --> N[New tasks / experiences / data]
    N --> D
```

## Data processing workflow

```mermaid
flowchart LR
    D[Source Dataset] --> G[Govern – governance and annotation]
    G --> M[Mix – selection and source proportions]
    M --> T[Training – sample preparation]
    T --> L[External training program]
```

| Module | Role | Main artifacts |
| --- | --- | --- |
| Govern | The Reader reads data, operators compute scores, tags, or derivatives, and the Writer publishes the results | Governance, Annotation, Catalog, and declared derived files |
| Mix | Selects active Episodes from committed governance artifacts, filters and samples them, and records source weights | Selection Manifest and Receipt. Governance scores are reused |
| Training | Uses the Mix to prepare images, states, action windows, and statistics, then encodes samples for the training program | Samples, statistics, and a delivery manifest. Model training runs externally |

## Configuration and execution

**Recipe defines what to do. Deployment defines where to run it and which resources to use.** Python `recipe.run()` and `recipe-run` use the same execution service.

```mermaid
flowchart TB
    R[Recipe<br/>Processing logic] --> API[recipe.run / recipe-run]
    D[Deployment<br/>Storage / resources / environment] --> API
    API --> C[Execution coordinator<br/>Module selection / configuration freezing / recovery]
    C --> B[Govern / Mix / Training]
    B --> A[Official artifacts<br/>Governance / Catalog / Manifest / Delivery]
    E[Executor / Storage<br/>Checkpoint / Observability] -. Runtime support .-> C
```

The execution coordinator binds and runs named modules according to their dependencies. The Executor runs work locally or on external Ray. The storage provider handles storage operations, Checkpoint supports commits and recovery, and Observability provides status, logs, and diagnostic evidence. Cluster management stays outside business operators.

## Data and execution units

| Concept | Meaning |
| --- | --- |
| Dataset | A set of demonstrations with a shared format and metadata |
| Episode | One demonstration, the basic unit of governance, retries, lineage, and snapshots. Interpret its UID together with the Dataset or source |
| Task | A batch of Episodes for scheduling and committing work. Episode identities stay the same |
| Stage | One processing step. A recipe can combine several Stages |
| Execution | A set of named modules, their frozen configurations, and upstream bindings. This defines the boundary for recovery and reuse |

## Stable architecture boundaries

- **Artifacts are the source of truth.** Governance records governance facts, Catalog provides a filterable view, Manifest records actual members, and Receipt records the identities and references of committed artifacts. Read back the artifacts to verify them, even when logs and status look correct.
- **Filtering preserves source data.** Govern persists inactive decisions. Physical deletion can occur only during final materialization.
- **Media is processed on demand.** Prefer lazy reads and decoding. Pass decoded frames between Stages only under defined constraints.
- **Business logic is independent of the backend.** Reader, Operator, Writer, and Recipe contracts are backend-independent. Cluster addresses, nodes, and mounts belong in environment configuration.
- **Extension entry points are separate.** Use a registered name or an explicit single-file extension for an Operator. Storage backends use a separate registry.

Start with the [public examples](../../examples/README.md). See the [Recipe](../reference/recipe.md) and [Deployment](../reference/deployment.md) field references for configuration, the [operation guide](../guides/operation.md) for running, recovery, and environment boundaries, and the [operator](../extensions/operators.md) and [storage](../extensions/storage.md) guides for extensions.
