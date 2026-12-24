# Cooperative tail acceptance

Run from the Recipe repository root with locked development dependencies and local Ray:

```bash
python tests/functional/cooperative_tail/run.py --help
```

The harness generates synthetic LeRobot inputs using core test helpers. It exercises single-pass/multi-pass scheduling, restart, persisted results and output readback. Generated outputs are local evidence and are not committed.
