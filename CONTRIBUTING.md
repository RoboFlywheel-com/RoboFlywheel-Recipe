# Contributing

Changes to the generic framework and its tests belong in this repository. Private integrations, operational configuration, internal datasets, and detailed internal design documents belong in the consuming private repository.

Read [AGENTS.md](AGENTS.md), check existing uncommitted changes, and use a feature branch. Keep public behavior documented and core tests independent of private resources. Run the checks relevant to the change and identify any environment-dependent checks not run.

Preserve existing authorship, contributor trailers, license notices, and source attribution. Importing a private design as task context does not authorize publishing the document or its data.

When working through a submodule, commit core changes and parent changes separately. Update the parent revision only after the chosen core commit is available to collaborators.

## Development and testing

Follow the [development setup](README.md#development-setup) with Python 3.11 or 3.12. The Python 3.10 development lock selects older Pillow and filelock releases with known security advisories. The `ray` extra pins Ray 2.58.0 because the executor uses version-specific Ray Data hooks.

```bash
uv tool run --isolated --python .venv/bin/python mypy@1.20.2
.venv/bin/pytest -m 'not ray and not oss and not docker'
```

Keep the generated `build/__editable__.*` directory. Reinstall after adding modules, package data, dependencies, or entry points. The base installation does not require PyTorch. For DataLoader tests, run `uv sync --locked --extra dev --extra training-loader`. This selects PyTorch 2.13.x and a CPU-only build on Linux. For pip, follow the [CPU installation instructions](docs/guides/training.md#3-use-pytorch).

### Ray tests

Run one Ray suite at a time on a shared host to avoid port conflicts. During development, select the affected tests and include recovery cases when changing replay behavior.

| Scope | Command |
| --- | --- |
| Public example | `.venv/bin/pytest -m ray tests/integration/test_public_basic_208.py -q` |
| Checkpoint actor | `.venv/bin/pytest -m 'ray and not oss' tests/integration/test_checkpoint_actor.py` |
| Before merge | `.venv/bin/pytest -m 'ray and not oss' @tests/ray-merge.txt` |
| Nightly or full run | `.venv/bin/pytest -m 'ray and not oss' --durations=15` |

The merge suite covers cache cleanup, out-of-memory recovery, Ray contracts, actor placement, task execution, and checkpoint replay. The full suite adds end-to-end matrices. Schedule a nightly GitLab pipeline on the integration branch or set `RAY_FULL=1` to run the full suite. See [AGENTS.md](AGENTS.md) for the complete checks.

## Source releases

Export the reviewed commit with `git archive` to produce a source snapshot
without Git history. Inspect the extracted files for local configuration,
model checkpoints, and cached assets. The export rules exclude common
model formats, but cannot identify every third-party file.

From the extracted source root, run the following checks in a development
environment with Git available.

```bash
python -m pytest -q tests/unit/test_open_source_hygiene.py
python -m build
python scripts/check_wheel.py dist/*.whl --sdist dist/*.tar.gz
```

Keep the [project notice](NOTICE), [model terms](docs/third-party-licenses.md),
and [dependency notices](recipe/THIRD_PARTY_NOTICES.txt) with the release.
