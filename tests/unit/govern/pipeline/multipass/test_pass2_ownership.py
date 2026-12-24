from dataclasses import replace
from pathlib import Path

import pytest
from tests.unit.govern.checkpoint.test_result_shards import _result

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import EpisodeRef
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.pipeline.multipass.models import DecisionOutcome, Pass2PlanRecord
from recipe.govern.pipeline.multipass.pass2 import (
    _iter_shard_resume_descriptors,
    _validate_owned_result,
)
from recipe.govern.pipeline.multipass.storage import CommittedControlStore
from recipe.govern.pipeline.task_ownership import TaskOwnershipIndex


def test_pending_task_validates_coverage_without_copying_plan_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _result(tmp_path)
    first = result.rows[0]
    source = replace(first.source_ref, episode_key="1", source_order=1)
    second = replace(
        first, episode_uid=EpisodeRef.from_source(source).episode_uid, source_ref=source
    )
    result = replace(result, rows=(second, first))
    store = CommittedControlStore(tmp_path / "plan")
    plan = store.commit_pass2_plan(
        run_id="run",
        segment="pass2",
        decisions_manifest_digest="d",
        dataset_catalog_digest="c",
        episode_index_manifest_digest="i",
        total_count=2,
        records=(
            Pass2PlanRecord(
                dataset_id=first.identity.dataset_id,
                source_order=row.source_ref.source_order,
                episode_uid=row.episode_uid,
                frame_count=1,
                source_task_id=result.task_id,
                task_names=("x" * 10000,),
                decision=DecisionOutcome.KEEP,
                reason_code="keep",
                episode_index_partition=0,
            )
            for row in (first, second)
        ),
    )
    files = ResultShardFiles(tmp_path, run_id="run")
    lookup = "recipe.govern.pipeline.multipass.pass2._lookup_shard_tasks"
    monkeypatch.setattr(lookup, lambda actor, ids: (None,))
    pending = TaskOwnershipIndex(tmp_path / "ownership.sqlite")
    try:
        restored = [0]

        def scan():
            return tuple(
                _iter_shard_resume_descriptors(
                    plan_store=store,
                    manifest=plan,
                    actor=None,
                    files=files,
                    dataset_uris={first.identity.dataset_id: result.dataset_uri},
                    pending=pending,
                    restored_counter=restored,
                )
            )

        (descriptor,) = scan()
        assert descriptor.pending_episode_uids == (first.episode_uid, second.episode_uid)
        coverage, proof = pending.get(result.task_id)
        assert len(bytes.fromhex(coverage)) == 32
        assert proof is None
        assert _validate_owned_result(pending, result) is None
        wrong_order = replace(second, source_ref=replace(source, source_order=0))
        for invalid in ((first,), (first, first), (first, wrong_order)):
            with pytest.raises(DataInvariantError, match="coverage"):
                _validate_owned_result(pending, replace(result, rows=invalid))
        with pytest.raises(DataInvariantError, match="coverage"):
            _validate_owned_result(pending, _result(tmp_path / "another", task_id=result.task_id))
        pending.remove_task(result.task_id)
        shard = files.write((result,), plan_fingerprint="a" * 64, source_fingerprint="b" * 64)
        monkeypatch.setattr(lookup, lambda actor, ids: (shard.to_dict(),))

        def unexpected_estimate(*args):
            pytest.fail("replay without a workspace lease must not pre-read the row group")

        monkeypatch.setattr(files, "estimate_task_workspace", unexpected_estimate)
        assert scan() == ()
        assert restored == [2]
        pending.verify_complete()
    finally:
        pending.close()
