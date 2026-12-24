from pathlib import Path

from recipe.common.storage import PosixArtifactStore, StorageScope
from recipe.govern.governance import probe_governance_publication


def test_governance_storage_probe_verifies_overwrite_and_coexistence(tmp_path: Path) -> None:
    store = PosixArtifactStore(tmp_path.resolve(), scope=StorageScope.NODE_LOCAL)
    result = probe_governance_publication(
        store, scratch_root=tmp_path / "scratch", probe_id="probe-1"
    )
    assert result.first_run_id != result.second_run_id
    assert result.same_run_overwrite_verified
    assert result.distinct_runs_coexist
    assert result.verified_row_count == 1
    assert result.retained_object_count == 2
