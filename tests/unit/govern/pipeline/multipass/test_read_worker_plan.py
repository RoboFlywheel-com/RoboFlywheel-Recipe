import pytest

from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.govern.pipeline.multipass.converge_execution import plan_read_workers


@pytest.mark.parametrize(
    ("requested", "capacity", "blocks", "budget", "replicated", "width", "block_bytes"),
    [
        (None, 112, 400, 1024, 0, 112, 9),
        (None, 112, 3, 1024, 0, 3, 341),
        (None, 112, 0, 1024, 0, 0, 0),
        (80, 112, 400, 1024, 0, 80, 12),
        (128, 8, 400, 1024, 0, 8, 128),
        (None, 112, 400, 100, 24, 4, 1),
        (None, 1, 400, 1024, 20, 1, 1004),
    ],
)
def test_read_pool_is_bounded_by_resources_work_and_memory(
    requested, capacity, blocks, budget, replicated, width, block_bytes
):
    plan = plan_read_workers(
        requested=requested,
        capacity=capacity,
        block_count=blocks,
        max_working_set_bytes=budget,
        replicated_bytes=replicated,
    )
    assert (plan.width, plan.block_bytes) == (width, block_bytes)
    assert plan.width * (plan.block_bytes + replicated) <= budget


@pytest.mark.parametrize(
    "field,value",
    [
        ("requested", True),
        ("requested", 0),
        ("requested", "auto"),
        ("capacity", 0),
        ("capacity", 1.5),
        ("block_count", -1),
        ("max_working_set_bytes", 0),
        ("replicated_bytes", -1),
    ],
)
def test_read_pool_rejects_invalid_bounds(field, value):
    arguments = dict(
        requested=None, capacity=8, block_count=10, max_working_set_bytes=1024, replicated_bytes=1
    )
    arguments[field] = value
    with pytest.raises(ConfigurationError):
        plan_read_workers(**arguments)


def test_read_pool_does_not_ignore_replication_budget():
    with pytest.raises(DataInvariantError, match="byte budget"):
        plan_read_workers(
            requested=None,
            capacity=8,
            block_count=10,
            max_working_set_bytes=100,
            replicated_bytes=100,
        )
