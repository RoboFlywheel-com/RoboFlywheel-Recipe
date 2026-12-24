from pathlib import Path

import pytest

from recipe.common.core.errors import ContractError
from recipe.govern.pipeline.task_ownership import TaskOwnershipIndex


def test_attempt_ownership_is_external_rebuildable_and_validates_aliases(tmp_path: Path) -> None:
    index = TaskOwnershipIndex(tmp_path / "owners.sqlite")
    try:
        index.register("task", task_id="task", payload=["dataset", "task", ["episode"]])
        index.register("shard", task_id="task", payload=["dataset", "task", ["episode"]])
        assert index.get("shard") == ["dataset", "task", ["episode"]]
        with pytest.raises(ContractError, match="repeats"):
            index.register("task", task_id="other", payload=[])
        with pytest.raises(ContractError, match="unreceived"):
            index.verify_complete()
        index.remove_task("task")
        index.verify_complete()
        with pytest.raises(ContractError, match="no admitted"):
            index.get("shard")
        index.register("retry", task_id="retry", payload=[])
        index.clear()
        index.verify_complete()
    finally:
        index.close()
