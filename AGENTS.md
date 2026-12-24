# AGENTS.md — RoboFlywheel Recipe

This is the open-source Recipe core repository. It owns the public `recipe` Python package, core tests, build configuration, and public contracts. Business-specific customization is not permitted in this repository.

## Open-source scope and customization boundary

- Keep this repository independently usable and suitable for public distribution. Core installation, public contracts, documentation, and the default test gate must not depend on private repositories, SDKs, datasets, or internal design documents. Optional service integrations receive credentials and workload assets through Deployment/environment configuration; those secrets and private assets stay outside this repository.
- Business-specific rules, customer workflows, organization-specific operators, private integrations, deployment credentials, internal dataset locations, operational delivery scripts, and their tests, examples, and acceptance evidence belong in the private consuming repository. Calling a core public API does not make an internal business test a core test. Do not develop or store those deliverables here, including under `tests/`, `examples/`, `docs/`, `skills/`, or ignored/untracked directories.
- Implement customization through the public extension interfaces from the consuming repository. Do not hide business-specific branches in generic loaders, registries, executors, schemas, or configurable modes.
- An internal need may justify a reusable core capability. First state its general contract and boundary; implement only that capability here, with public documentation and independently generated tests. Keep the originating business workflow and its acceptance data in the consuming repository.
- New capabilities must be independently installable, runnable, and verifiable without private repositories, SDKs, datasets, or internal documents. If a new module's ownership is unclear, describe its purpose, dependencies, recommended repository, and material impact, and ask the user before implementing the affected part. Continue independent work while awaiting the decision; do not provisionally add uncertain modules here.
- Generic storage providers, execution backends, media integrations, and model adapters can belong in core when they implement public contracts, take configuration explicitly, and keep optional dependencies isolated. Supporting a particular vendor is not by itself a business customization.
- Private designs may supply task context, but do not copy internal ADRs, plans, experiment records, private paths, or source material into this repository. Preserve authorship, licenses, and source attribution for code that is intentionally migrated.

## Agent task entry points

Recipe provides Episode-level governance, dataset selection through Mix, and training-data delivery. Agents use the existing CLI or Python interfaces and verify the resulting artifacts.

| Task | Entry points |
| --- | --- |
| Use recipes: create a recipe, reuse governance results, adjust a selection, and verify delivery | [recipe-use Skill](skills/recipe-use/SKILL.md), [tool usage](tools/README.md), current CLI `--help`, and `from recipe import run` |
| Develop extensions: author an Episode Operator or storage provider and verify its actual results | [recipe-extension Skill](skills/recipe-extension/SKILL.md), [operator guide](docs/extensions/operators.md), and [storage guide](docs/extensions/storage.md) |

The [basic 208-Episode example](examples/config/README.md) is a runnable public Govern → Mix → Training path with checked-in synthetic inputs and a maintained acceptance test. Other examples and detailed guides remain incomplete; use current code, tests, and CLI help to establish supported behavior. Do not treat planned Mix preflight, Agent capability discovery, Manifest comparison, or MCP tools as existing commands.

The `recipe-use` and `recipe-extension` Skills provide the current task workflows. Load only their task-relevant references. They use existing public guides and APIs; resource export and automatic host installation remain future work.

## Development workflow

- Read this file and any applicable nested `AGENTS.md` before changing files.
- Core implementation belongs under `recipe/`; core tests and temporary fixtures belong under `tests/`; public architecture and contracts belong under `docs/`; tool usage instructions belong under `tools/`, starting at `tools/README.md`. Internal development plans and evidence stay in the consuming repository under its established conventions.
- Before implementation, inspect the current Git diff, applicable contracts and decisions, nearby implementation patterns, and tests. Distinguish intended architecture, implemented behavior, and demonstrated acceptance. External frameworks are references; do not mechanically replace Recipe contracts with their behavior.
- Plan complex changes before editing. Use focused implementation and sufficient verification for runtime, schema, persistence/recovery, concurrency, storage, security, and migration changes.
- Resolve routine choices from existing conventions and contracts. If a required architecture decision is absent or conflicting, collect the decision gaps and ask before implementing the affected behavior; do not invent a contract or treat a private proposal as an accepted public contract.
- Reuse existing components and abstractions. Add an abstraction only for a concrete second implementation or a stable contract that requires it.
- Do not add test-only operators, Converge strategies, registrations, switches, or framework branches under `recipe/`. Put test adaptation and temporary registrations under `tests/`, or in approved public examples. Separate a framework defect from a business recipe adjustment rather than silently changing production contracts to make a test or example pass.

## Architectural constraints

- Keep `Episode` as the minimum governance, scheduling, retry, lineage, and snapshot unit.
- Keep Reader, operator, Writer, Exporter, and Recipe contracts independent of the execution backend. Backend concerns belong in Executor and StageAdapter implementations.
- Cluster addresses, node lists, shared mount paths, and backend selection belong in Deployment/environment configuration, not Recipe YAML.
- Treat data artifacts and governance metadata as sources of truth. A database query index must remain rebuildable from those facts.
- Filters mark Episodes inactive and persist the decision. Physical deletion happens only during final materialization.
- Prefer lazy reads and on-demand media decoding. Avoid moving decoded frames between Stages unless a documented contract requires it.
- Preserve deterministic naming, resumability, idempotent writes, and structured `source_ref` lineage.

## Implementation guidelines

- Keep each Stage's registration, parameter and output declarations, default output resolution, Stage-specific validation, algorithm, private helpers, and applicable model preparation/runtime declarations in one Python file. Tests and documentation are separate.
- Do not add Stage-name or business-field special cases in generic schemas, loaders, registries, or executors. When a general extension mechanism is missing, add a Stage-independent hook and let the Stage supply its declarations and validation.
- Validate configuration at load time, before constructing components, reading data, loading models, or starting execution backends. Reference components by registered names rather than arbitrary import paths. Keep storage, media, GPU, and framework dependencies behind optional extras.
- Before changing a Recipe or Deployment field that affects Stage names or output keys, trace every producer, consumer, checkpoint, and published output. Verify adjacent Stages with the actual Recipe binding.
- Before adding an index or ledger, identify its unique correctness obligation and lifecycle. Reuse frozen plans and committed Task facts; do not duplicate full Episode UID state for complete-Task results. Rebuildable high-I/O Driver scratch must use the local Driver work root independently of shared workspace placement.
- For alignment or calibration work, verify the source Dataset, subset, asset versions, README, and supporting material. Preserve Episode/frame semantics and source lineage. Delivery-specific manifests and their dedicated readers/writers stay in the consuming repository.
- Keep comments focused on durable, non-obvious constraints rather than narrating the current task.

## Core engineering principles

When principles conflict, prefer contract stability > current explicit need > testability > explicit and simple > DRY. Surface unresolved contract decisions rather than silently redefining behavior.

- Interface first: define signatures, types, exceptions, and side-effect semantics before implementation. Treat shared interfaces as contracts and use an explicit migration for breaking changes.
- Explicit over implicit: no hidden global state, `import *`, or silent type coercion. Pass dependencies in; do not retrieve them from environment variables or module singletons inside business logic.
- Fail fast, fail loud: validate CLI, deserialization, and external-I/O boundaries. Do not swallow exceptions into `None` or use `except: pass`. Recovery is an explicit retry, skip, or terminate decision; preserve correlation context when re-raising.
- Use predictable names: `get_*` is a pure read, `load_*` may do I/O, `compute_*` is pure, and `write_*`/`build_*` have side effects. Do not reuse a name for different semantics.
- Prefer straightforward implementations. Optimize measured bottlenecks; avoid speculative abstractions and duplicated state.
- Logs are for debugging. Choose levels deliberately and include applicable `episode_uid`, `run_id`, and Stage identity. Do not use logs as an event bus.

## Collaboration and functional evidence

- Batch decision requests and continue independent work while collecting them. Report material findings, blockers, and required approvals rather than narrating routine tool calls. For stable long-running work, check progress about every five minutes and adapt the interval to actual progress and anomalies.
- New code functionality requires an independent validation agent to exercise the agreed public end-to-end path and inspect outputs. Scope it to the new functionality. Documentation-only, test-only, ADR-only, benchmark-retest, and evidence-collection tasks do not trigger that delegation; do not recursively validate validation artifacts. If the mechanism or required environment is unavailable, report the limitation explicitly.
- The implementing agent remains responsible for tests and required checks. A practical executable path must be exercised when available. Prefer approved repository examples or existing public-entry-point tests over invented demo scripts; LeRobot evaluations use two generated datasets unless the test specifically requires one.
- Report executable validation as Method (exact command or public entry point), Assessment (observable criteria and results), and Artifacts (exact inspectable output paths). Submission, a terminal status, or exit 0 alone does not prove artifact correctness; read back the relevant outputs.
- If execution is unavailable, state `Not run`, give the concrete blocker and exact remaining command, and distinguish local/fake-service evidence from real OSS, Docker, GPU, or multi-node acceptance. Keep internal run records and business outputs outside this repository.
- Completion reports should be concise: changed paths, commands actually run, outcomes, inspectable artifacts where applicable, and concrete unresolved risks. Do not claim unexecuted checks passed.

## Git and parent-repository coordination

- Treat this checkout as an independent Git repository.
- When working from a parent checkout, read its applicable cross-repository instructions as well as this file. Resolve scope or contract conflicts before moving implementation across repositories; parent business requirements do not silently turn core into a customization directory.
- Inspect this repository's branch, HEAD, staged changes, and unstaged/untracked files separately from the parent. Preserve existing uncommitted changes in both repositories.
- Continue on the branches already checked out by the user. Parent and core branches are independent and may have matching or different names. Do not automatically create, switch, pull, or synchronize branches; integration branch names are not mandatory task branches. Before editing in detached HEAD, resolve the intended development branch with the user.
- When developing from a parent workspace, use its existing core submodule checkout, including when opening core separately in an editor. Other standalone checkouts are independent; do not modify, copy, or synchronize them automatically.
- The parent gitlink pins an exact core commit. Keep personal branch choices and local checkout paths out of shared `.gitmodules`. Submodule initialization or restoration of a pinned version may detach HEAD or change the checked-out version; follow the parent's setup rules and do not run it, `update --remote`, or remote advancement automatically during dependency installation, testing, or active development.
- Local development and validation may use uncommitted core changes or a HEAD different from the parent gitlink. Identify the core commit and uncommitted changes used in validation evidence. Release/source payload preparation must use the initialized, clean, pinned core revision.
- Core changes are committed here; a parent repository only records a core commit and its own files. A parent commit does not save uncommitted core code.
- Do not stage a parent gitlink merely because core HEAD differs during local development. When cross-repository submission is explicitly authorized, commit and publish the reviewed core changes first, then separately review and record the parent gitlink. Verify that the exact recorded core commit is available from the shared remote. Before parent integration, use the reviewed core integration result and recheck the commit after squash or rebase; avoid accidental pointer updates or unrelated changes from broad parent staging.
- Do not commit, merge, push, reset history, or delete branches without explicit user authorization.
- Report core changes, parent changes, and any dependency revision update separately.

## Verification

- Use Python >=3.10,<3.14 and the locked development dependencies.
- Create the environment using [the development setup](README.md#development-setup); Python 3.11 or 3.12 is recommended.
- Add the smallest meaningful tests with implementation changes. Prefer contract coverage for deterministic output, mode handling, lineage, empty input, recovery, and local/object-storage parity where applicable.
- Run the smallest sufficient checks, then the applicable default gate: `ruff check .`, `ruff format --check .`, `mypy`, `python scripts/check_layering.py`, and `pytest -m 'not ray and not oss and not docker'`.
- Select local Ray tests by affected behavior with `pytest -m 'ray and not oss' <paths-or-node-ids>`. Include relevant integration or recovery cases for changes to execution, persistence, or scheduling. Skip Ray for unrelated changes. Do not run the full Ray matrix on every edit.
- Before merge use `pytest -m 'ray and not oss' @tests/ray-merge.txt` with the locked environment. Scheduled pipelines and explicit full runs use `pytest -m 'ray and not oss'`. Report which selection ran. OSS, Docker, GPU, and physical multi-node validation require their actual environments.
- Build with `python -m build`; verify wheel/sdist contents using `scripts/check_wheel.py`.
- Core owns framework correctness tests, generic fixture generators, and synthetic public test data. Performance experiments, scale acceptance, historical implementation comparisons, and their dedicated harness tests belong in the consuming repository; do not add standalone benchmark suites to core. Existing builtin components, including the repeat benchmark Reader, remain in core. Tests may generate minimal LeRobot inputs in temporary directories or read validated synthetic assets under `tests/data/`; they must not depend on private example datasets. Document asset provenance and keep data small and independently redistributable. Consumers may reuse data files, but must not import core test helper modules or duplicate core tests.
- When the consuming repository also has a top-level `recipe/` directory, validate imports from that parent directory and from an independent directory. Prefer a verified strict editable installation; reinstall after adding modules, package data, or metadata, and preserve its generated link tree.
- Run core checks from this repository's root, separately from parent checks; never collect parent and core test trees in one pytest process. When core changes affect consuming integrations, also exercise the relevant consuming public-API integration or executable example, keeping its internal data and evidence in the consuming repository. Parent checks alone do not verify core changes.
