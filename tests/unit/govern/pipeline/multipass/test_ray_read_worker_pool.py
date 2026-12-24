"""Exercise pool shrinking and lifetime against actual Ray Actor handles."""

from __future__ import annotations

import pytest

from recipe.govern.pipeline.multipass.converge_execution import (
    ReadWorkerBudgetExceeded,
    ReadWorkerFactory,
)
from recipe.govern.pipeline.multipass.ray_converge import _ordered_read_workers

pytestmark = pytest.mark.ray


def test_ordered_read_pool_shrinks_without_replaying_consumed_results(monkeypatch):
    import ray
    from ray.exceptions import RayActorError

    if ray.is_initialized():
        pytest.skip("requires isolated local Ray")
    ray.init(address="local", num_cpus=1, include_dashboard=False)
    killed = []
    original_kill = ray.kill

    def kill(actor, **kwargs):
        killed.append(actor)
        original_kill(actor, **kwargs)

    monkeypatch.setattr(ray, "kill", kill)

    class Worker:
        def __init__(self, block_bytes):
            self.block_bytes = block_bytes

        def prepare(self, block):
            if block == "invalid":
                raise ValueError("invalid query")
            if block > self.block_bytes:
                raise ReadWorkerBudgetExceeded("read payload exceeds per-worker share")
            self.value = block
            return block

        def read(self):
            return self.value

    def build(*, block_bytes):
        return Worker(block_bytes)

    factory = ReadWorkerFactory(build, 4, 200, 0)
    try:
        expected = [5, 150, 10, 11, 12, 13]
        results = list(
            (count, call("read")) for count, call in _ordered_read_workers(factory, expected, 4)
        )
        assert results == [(value, value) for value in expected]
        # Start with four, shrink to two and then one, keeping prior outputs.
        assert len(killed) == 7
        for actor in killed:
            with pytest.raises(RayActorError):
                ray.get(actor.call.remote("read"), timeout=10)

        killed.clear()
        stream = _ordered_read_workers(factory, [5, 5, 5, 5], 4)
        next(stream)
        stream.close()
        assert len(killed) == 4
        for actor in killed:
            with pytest.raises(RayActorError):
                ray.get(actor.call.remote("read"), timeout=10)

        killed.clear()
        with pytest.raises(ValueError, match="invalid query"):
            list(_ordered_read_workers(factory, ["invalid", 5], 4))
        assert len(killed) == 2

        killed.clear()
        with pytest.raises(ReadWorkerBudgetExceeded):
            list(_ordered_read_workers(factory, [300], 4))
        assert len(killed) == 3  # No infinite retry once the full budget fails.
    finally:
        ray.shutdown()
