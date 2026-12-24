from __future__ import annotations

from pathlib import Path

import pytest
from tests.training_fixtures import fixture_receipt, make_artifacts, reseal_govern

from recipe.common.core.contracts import digest
from recipe.common.storage.artifacts import exclusive_claim
from recipe.mix.selection import build_mix, validate_mix


def source(frac=1.0, weight=1.0):
    return {
        "use": "data",
        "frac": frac,
        "seed": 42,
        "weight": weight,
        "normalized_weight": "0" if weight == 0 else "1",
    }


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_mix_has_no_normalization_and_keeps_empty_semantics(tmp_path, backend, monkeypatch):
    artifacts = make_artifacts(tmp_path, backend)
    govern = fixture_receipt(artifacts)

    def forbidden(*args, **kwargs):
        pytest.fail("Mix attempted training parameter construction or statistics merge")

    monkeypatch.setattr("recipe.common.statistics.merge_statistics", forbidden)
    receipt, _ = build_mix("plain", {"sources": [source()]}, {"data": govern}, artifacts)
    assert receipt["trainable"] and receipt["row_count"] == 19
    assert "normalization" not in receipt["sources"][0]
    assert "parameters" not in receipt["sources"][0]
    replay, reused = build_mix("plain", {"sources": [source()]}, {"data": govern}, artifacts)
    assert reused and replay == receipt
    empty, _ = build_mix("empty", {"sources": [source(0)]}, {"data": govern}, artifacts)
    assert not empty["trainable"] and empty["untrainable_reasons"]


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_exact_nested_frac_reuse_and_weights(tmp_path, backend, monkeypatch):
    artifacts = make_artifacts(tmp_path, backend)
    govern = fixture_receipt(artifacts)

    def forbidden(*args, **kwargs):
        pytest.fail("Mix must not start Ray or read raw fields/media")

    import recipe.executor.cluster
    import recipe.govern.stages.lerobot_format

    monkeypatch.setattr(recipe.executor.cluster.ClusterClient, "__init__", forbidden)
    monkeypatch.setattr(
        recipe.govern.stages.lerobot_format.LeRobotV21Format, "read_episode_columns", forbidden
    )
    monkeypatch.setattr("recipe.common.statistics.merge_statistics", forbidden)
    selections = []
    for frac in (0.25, 0.5, 1.0):
        receipt, reused = build_mix(
            "baseline", {"sources": [source(frac)]}, {"data": govern}, artifacts
        )
        rows = list(artifacts.iter_rows(receipt["manifest"]))
        assert len(rows) == int(19 * frac)
        selections.append({r["episode_uid"] for r in rows})
        again, reused = build_mix(
            "baseline", {"sources": [source(frac)]}, {"data": govern}, artifacts
        )
        assert reused and again == receipt
    assert selections[0] < selections[1] < selections[2]
    selected, _ = build_mix("wide", {"sources": [source(0.5)]}, {"data": govern}, artifacts)
    rows = list(artifacts.iter_rows(selected["manifest"]))
    weighted, _ = build_mix(
        "weighted", {"sources": [source(0.5, weight=7)]}, {"data": govern}, artifacts
    )
    assert list(artifacts.iter_rows(weighted["manifest"])) == rows
    assert weighted["sources"][0]["weight"] == "1"


def test_empty_manifest_and_damaged_dependency(tmp_path):
    from recipe.govern.govern_artifacts import validate_govern
    from recipe.mix.consume import verify_manifest

    artifacts = make_artifacts(tmp_path)
    govern = fixture_receipt(artifacts)
    empty, _ = build_mix("empty", {"sources": [source(0)]}, {"data": govern}, artifacts)
    assert not empty["trainable"] and empty["row_count"] == 0
    with pytest.raises(ValueError, match="not trainable"):
        verify_manifest(empty, artifacts)
    target = Path(govern["data_descriptor"]["location"]["uri"].removeprefix("file://"))
    target.write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        validate_govern(govern, artifacts)


def test_mix_rejects_a_receipt_bound_to_a_different_govern_source(tmp_path):
    artifacts = make_artifacts(tmp_path)
    govern = fixture_receipt(artifacts)
    receipt, _ = build_mix("plain", {"sources": [source()]}, {"data": govern}, artifacts)
    receipt.pop("receipt_digest")
    receipt["inputs"]["data"] = "0" * 64
    receipt["receipt_digest"] = digest(receipt)
    with pytest.raises(ValueError, match="Govern"):
        validate_mix(receipt, artifacts)


def test_claim_conflict_and_release(tmp_path):
    artifacts = make_artifacts(tmp_path)
    with (
        exclusive_claim(artifacts.store, "claims/test.json", "one"),
        pytest.raises(ValueError, match="already active"),
        exclusive_claim(artifacts.store, "claims/test.json", "one"),
    ):
        pytest.fail("second coordinator acquired the claim")
    with exclusive_claim(artifacts.store, "claims/test.json", "one"):
        pass
    with (
        pytest.raises(ValueError, match="different plan"),
        exclusive_claim(artifacts.store, "claims/test.json", "two"),
    ):
        pytest.fail("execution identity must be immutable")


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_interrupted_mix_has_no_receipt_and_can_retry(tmp_path, backend, monkeypatch):
    artifacts = make_artifacts(tmp_path, backend)
    govern = fixture_receipt(artifacts)
    commit = artifacts.commit_receipt
    keys = []

    def interrupt(key, payload):
        keys.append(key)
        raise OSError("injected interruption before receipt")

    monkeypatch.setattr(artifacts, "commit_receipt", interrupt)
    with pytest.raises(OSError, match="interruption"):
        build_mix("retry", {"sources": [source(0.5)]}, {"data": govern}, artifacts)
    assert artifacts.load_key(keys[0]) is None
    monkeypatch.setattr(artifacts, "commit_receipt", commit)
    receipt, reused = build_mix("retry", {"sources": [source(0.5)]}, {"data": govern}, artifacts)
    assert not reused and receipt["trainable"] and receipt["row_count"] == 9
    assert artifacts.load_key(keys[0]) == receipt


def test_lost_claim_is_fenced_without_releasing_other_owner(tmp_path):
    import json

    from recipe.common.core.contracts import canonical_bytes
    from recipe.common.storage import StorageRole

    artifacts = make_artifacts(tmp_path)
    location = artifacts.store.resolve("claim.json", role=StorageRole.RUN_METADATA)
    with (
        pytest.raises(RuntimeError, match="ownership"),
        exclusive_claim(artifacts.store, "claim.json", "same") as assert_owned,
    ):
        previous = artifacts.store.read_control_record(location)
        new_owner = {"identity": "same", "owner": "other", "expires": 9999999999}
        artifacts.store.write_control_record(
            location, canonical_bytes(new_owner), expected_version=previous.version
        )
        assert_owned()
    assert json.loads(artifacts.store.read_control_record(location).payload) == new_owner


def test_different_source_dimensions_and_zero_weight(tmp_path):
    artifacts = make_artifacts(tmp_path)
    first = fixture_receipt(artifacts, prefix="one", dimension=1)
    second = fixture_receipt(artifacts, prefix="two", dimension=2)
    receipt, _ = build_mix(
        "multi",
        {"sources": [source(0.5), {**source(0.5, weight=0), "use": "other"}]},
        {"data": first, "other": second},
        artifacts,
    )
    assert receipt["trainable"] and receipt["row_count"] == 18
    assert [s["weight"] for s in receipt["sources"]] == ["1", "0"]


def test_source_version_changes_do_not_trigger_mix_audit(tmp_path):
    import json

    artifacts = make_artifacts(tmp_path)
    govern = fixture_receipt(artifacts)
    first, _ = build_mix("drift", {"sources": [source()]}, {"data": govern}, artifacts)
    descriptor = artifacts.read_json(govern["data_descriptor"])
    row = next(artifacts.iter_rows(descriptor["index"]))
    uri = json.loads(row["files_json"])["data"]["uri"]
    Path(uri.removeprefix("file://")).write_text('{"changed":true}')
    second, reused = build_mix("drift", {"sources": [source()]}, {"data": govern}, artifacts)
    assert reused
    assert second == first


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_mix_never_resolves_or_audits_dataset_files(tmp_path, backend, monkeypatch):
    artifacts = make_artifacts(tmp_path, backend)
    govern = fixture_receipt(artifacts)

    def forbidden(*args, **kwargs):
        pytest.fail("Mix attempted to resolve a Dataset source for a file audit")

    monkeypatch.setattr(type(artifacts.stores.source_set), "select_for_uri", forbidden)
    first, _ = build_mix("no-audit", {"sources": [source()]}, {"data": govern}, artifacts)
    second, reused = build_mix("no-audit", {"sources": [source()]}, {"data": govern}, artifacts)
    assert reused and second == first


def test_decimal_frac_does_not_lose_an_episode_to_float_rounding(tmp_path):
    artifacts = make_artifacts(tmp_path)
    govern = fixture_receipt(artifacts, n=117)
    receipt, _ = build_mix(
        "exact_decimal", {"sources": [source(0.58)]}, {"data": govern}, artifacts
    )
    assert receipt["row_count"] == 58  # Exactly 100 active candidates.


@pytest.mark.parametrize("backend", ["posix", "oss"])
def test_shared_govern_catalog_is_partitioned_before_frac(tmp_path, backend):
    import pyarrow as pa

    from recipe.govern.govern_artifacts import index_schema
    from recipe.govern.governance.catalog.schema import catalog_arrow_schema

    artifacts = make_artifacts(tmp_path, backend)
    first = fixture_receipt(artifacts, prefix="one", dimension=1)
    second = fixture_receipt(artifacts, prefix="two", dimension=2)
    second["datasets"][0].update(dataset_id="dataset-b", dataset_uri="file:///test/other")
    datasets = first["datasets"] + second["datasets"]

    def combined(kind):
        for ordinal, receipt in enumerate((first, second)):
            if kind == "index":
                refs = artifacts.read_json(receipt["data_descriptor"])["index"]
            elif kind == "catalog":
                refs = [s["artifact_ref"] for s in receipt["catalog"]["shards"]]
            else:
                refs = receipt["statistics"]
            for row in artifacts.iter_rows(refs):
                yield {
                    **row,
                    "dataset_ordinal": ordinal,
                    "episode_uid": f"{ordinal}-{row['episode_uid']}",
                }

    index = artifacts.write_rows("shared/index", combined("index"), index_schema())
    catalog = artifacts.write_rows("shared/catalog", combined("catalog"), catalog_arrow_schema())
    statistics = artifacts.write_rows(
        "shared/statistics",
        combined("statistics"),
        pa.schema(
            [
                ("dataset_ordinal", pa.int32()),
                ("source_order", pa.int64()),
                ("episode_uid", pa.string()),
                ("fields_json", pa.string()),
            ]
        ),
    )
    shared = {
        **first,
        "datasets": datasets,
        "episode_count": 46,
        "data_descriptor": artifacts.commit_json(
            "shared/data.json", {"datasets": datasets, "index": index}
        ),
        "catalog": {
            "shards": [{"artifact_ref": r} for r in catalog],
            "manifest_ref": artifacts.commit_json("shared/catalog.json", {}),
        },
        "statistics": statistics,
    }
    shared.pop("receipt_digest")
    reseal_govern(shared)
    sources = [
        {**source(0.5), "dataset": "file:///test/dataset"},
        {**source(1), "use": "other", "dataset": "file:///test/other"},
    ]
    mix, _ = build_mix(
        "shared",
        {"sources": sources},
        {"data": shared, "other": shared},
        artifacts,
    )
    rows = list(artifacts.iter_rows(mix["manifest"]))
    assert [s["episode_count"] for s in mix["sources"]] == [9, 19]
    for ordinal, _source_receipt in enumerate(mix["sources"]):
        chosen = [r for r in rows if r["source_ordinal"] == ordinal]
        assert all(r["dataset_ordinal"] == ordinal for r in chosen)
    sources[0]["dataset"] = "file:///test/typo"
    with pytest.raises(ValueError, match="match exactly one"):
        build_mix(
            "unknown",
            {"sources": sources[:1]},
            {"data": shared},
            artifacts,
        )


def test_catalog_repartition_does_not_change_manifest_bytes(tmp_path):
    from dataclasses import replace

    from recipe.govern.governance.catalog.schema import catalog_arrow_schema

    artifacts = make_artifacts(tmp_path)
    govern = fixture_receipt(artifacts)
    first, _ = build_mix("stable", {"sources": [source(0.5)]}, {"data": govern}, artifacts)
    resources = artifacts.resources
    artifacts.resources = replace(resources, batch_size=3)
    shards = artifacts.write_rows(
        "repartitioned",
        artifacts.iter_rows([s["artifact_ref"] for s in govern["catalog"]["shards"]]),
        catalog_arrow_schema(),
    )
    artifacts.resources = resources
    govern["catalog"] = {
        "shards": [{"artifact_ref": r} for r in shards],
        "manifest_ref": artifacts.commit_json("repartitioned.json", {"shards": shards}),
    }
    govern.pop("receipt_digest")
    reseal_govern(govern)
    second, _ = build_mix("stable", {"sources": [source(0.5)]}, {"data": govern}, artifacts)
    assert [r["sha256"] for r in first["manifest"]] == [r["sha256"] for r in second["manifest"]]


def test_each_source_filters_its_own_catalog_schema(tmp_path):
    import pyarrow as pa

    from recipe.govern.governance.catalog.schema import catalog_arrow_schema

    artifacts = make_artifacts(tmp_path)
    first = fixture_receipt(artifacts, prefix="first")
    second = fixture_receipt(artifacts, prefix="second")
    schema = catalog_arrow_schema().append(pa.field("quality", pa.float64()))
    rows = artifacts.iter_rows([s["artifact_ref"] for s in first["catalog"]["shards"]])
    shards = artifacts.write_rows("with-quality", ({**row, "quality": 0.9} for row in rows), schema)
    first["catalog"] = {
        "shards": [{"artifact_ref": r} for r in shards],
        "manifest_ref": artifacts.commit_json("with-quality.json", {"shards": shards}),
    }
    first.pop("receipt_digest")
    reseal_govern(first)
    selected, _ = build_mix(
        "independent-schemas",
        {
            "sources": [
                {**source(), "where": {"column": "quality", "op": "gt", "value": 0.8}},
                {**source(), "use": "other"},
            ]
        },
        {"data": first, "other": second},
        artifacts,
    )
    assert selected["row_count"] == 38
    assert [s["episode_count"] for s in selected["sources"]] == [19, 19]
