from __future__ import annotations

from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.pipeline.multipass.decision_parquet import iter_decision_rows
from recipe.govern.pipeline.multipass.models import ConvergeOutputs, DecisionOutcome, DecisionRecord
from recipe.govern.pipeline.multipass.storage import CommittedControlStore


def test_structured_decisions_project_and_restore_exact_attributes(tmp_path):
    store = CommittedControlStore(tmp_path)
    record = DecisionRecord("dataset", 0, "a", DecisionOutcome.KEEP, "ok")
    full = replace(
        record,
        source_order=1,
        episode_uid="b",
        outputs=ConvergeOutputs(
            attributes=(("typed", '{"hits":[3,1,2],"maybe":null}'), ("label", "精确")),
            scores=(("quality", 0.91),),
        ),
    )
    after = replace(record, source_order=2, episode_uid="c")
    options = dict(
        run_id="run",
        segment="cv",
        dataset_catalog_digest="source",
        episode_index_manifest_digest="index",
        shard_size=2,
        decision_attribute_types={
            "typed": pa.struct([("hits", pa.list_(pa.int64())), ("maybe", pa.float64())])
        },
    )
    manifest = store.commit_decisions(records=(record, full, after), **options)
    parquet, legacy = manifest.shards
    assert parquet.path.endswith(".parquet") and legacy.path.endswith(".jsonl")
    assert store.load_decisions_manifest(validate_shards=True) == manifest
    assert store.commit_decisions(records=(record, full, after), **options) == manifest
    assert list(store.iter_decisions(manifest)) == [record, full, after]
    assert list(store.iter_decision_shard(parquet, include_outputs=False)) == [
        record,
        replace(full, outputs=ConvergeOutputs()),
    ]
    path = store.shard_path(parquet)
    table = pq.read_table(path)
    assert table["structured_attributes"][1].as_py() == {
        "typed": {"hits": [3, 1, 2], "maybe": None}
    }
    assert b"hits" not in table["other_outputs"][1].as_py()
    data = path.read_bytes()
    assert list(iter_decision_rows(memoryview(data), parquet, [1])) == [full]
    for indices in [[1, 0], [0, 0], [-1], [2]]:
        with pytest.raises(DataInvariantError, match="indices"):
            list(iter_decision_rows(data, parquet, indices))
    path.write_bytes(data.replace(b"PAR1", b"FAKE", 1))
    with pytest.raises(DataInvariantError, match="digest mismatch"):
        list(store.iter_decision_shard(parquet))


@pytest.mark.parametrize("value", ['{"hits":[1],"unknown":true}', '{"hits":[1.0]}', 1])
def test_declared_arrow_schema_cannot_silently_change_an_attribute(tmp_path, value):
    store = CommittedControlStore(tmp_path)
    record = DecisionRecord(
        "dataset",
        0,
        "a",
        DecisionOutcome.KEEP,
        "ok",
        outputs=ConvergeOutputs(attributes=(("typed", value),)),
    )
    with pytest.raises(DataInvariantError, match="structured decision attribute"):
        store.commit_decisions(
            run_id="r",
            segment="cv",
            dataset_catalog_digest="source",
            episode_index_manifest_digest="index",
            records=[record],
            decision_attribute_types={"typed": pa.struct([("hits", pa.list_(pa.int64()))])},
        )
    assert not store.is_committed
