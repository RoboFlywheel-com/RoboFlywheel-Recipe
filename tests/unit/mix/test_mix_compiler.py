import subprocess
import sys
from dataclasses import replace

import pytest
from tests.training_fixtures import fixture_receipt, make_artifacts

from recipe.common.core.contracts import digest
from recipe.common.core.errors import ConfigurationError
from recipe.mix.mix import MixCompiler, MixResult
from recipe.mix.mix_spec import MixSource, MixSpec


class ReceiptReader:
    def __init__(self, artifacts, name, count):
        training = fixture_receipt(artifacts, n=count, prefix=name)
        self.document = {
            "schema_version": "govern-receipt/v2",
            "module": f"govern.{name}",
            "training": training,
            "datasets": [],
            "catalogs": [
                {
                    "manifest_ref": training["catalog"]["manifest_ref"],
                    "shard_refs": [item["artifact_ref"] for item in training["catalog"]["shards"]],
                }
            ],
        }
        self.identity = digest(self.document)
        self.verified = 0

    def load(self, identity):
        return self.document if identity == self.identity else None

    def verify(self, document, *, read_payload=True):
        assert not read_payload
        assert digest(document) == self.identity
        self.verified += 1


@pytest.mark.parametrize("backend", ["posix", "oss"])
@pytest.mark.parametrize("frac", [0.0, 1.0])
def test_compiler_uses_only_explicit_readers_and_storage_with_exact_reuse(tmp_path, backend, frac):
    artifacts = make_artifacts(tmp_path, backend)
    sources = {
        name: ReceiptReader(artifacts, name, count) for name, count in (("left", 23), ("right", 4))
    }
    compiler = MixCompiler(
        sources=sources,
        stores=artifacts.stores,
        manifest_store="publication",
        resources=artifacts.resources,
    )
    spec = MixSpec((MixSource("left", 3, frac=frac), MixSource("right", 1, frac=frac)))
    identities = {f"govern.{name}": reader.identity for name, reader in sources.items()}
    first = compiler.execute("mix.pair", spec, identities)
    assert isinstance(first, MixResult) and not first.reused
    assert spec.compute_identity("mix.pair", identities) == first.mix_digest
    compiler.verify(first)
    second = compiler.execute("mix.pair", spec, identities)
    assert second == replace(first, reused=True)
    receipt = artifacts.load_key(
        f"roboflywheel/manifests/by-digest/{first.mix_digest}/receipt.json"
    )
    assert receipt["row_count"] == (22 if frac else 0)
    assert [item["weight"] for item in receipt["sources"]] == ["0.75", "0.25"]
    assert receipt["trainable"] is bool(frac)
    assert all(reader.verified == 2 for reader in sources.values())
    with pytest.raises(ConfigurationError, match="differs from committed Receipt"):
        compiler.verify(replace(first, receipt_digest="0" * 64))
    with pytest.raises(ConfigurationError, match="lacks committed"):
        compiler.execute("mix.pair", spec, {})
    with pytest.raises(ConfigurationError, match="missing or module differs"):
        compiler.execute("mix.pair", spec, {**identities, "govern.left": "0" * 64})


def test_mix_can_import_without_recipe_or_govern_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from recipe.mix.mix import MixCompiler
blocked = {'recipe.schema', 'recipe.loader', 'recipe.execution_bootstrap',
           'recipe.execution_coordinator', 'recipe.execution'}
assert not blocked & sys.modules.keys()
assert 'recipe.govern.pipeline.runtime' not in sys.modules
assert not {'ray', 'av', 'cv2', 'torch'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_mix_reports_isolated_govern_failures_without_suggesting_catalog_change(tmp_path):
    artifacts = make_artifacts(tmp_path, "posix")
    source = ReceiptReader(artifacts, "source", 2)
    source.document.pop("training")
    source.document["datasets"] = [{"counts": {"active": 1, "filtered": 0, "failed": 1}}]
    source.identity = digest(source.document)
    compiler = MixCompiler(
        sources={"source": source},
        stores=artifacts.stores,
        manifest_store="publication",
        resources=artifacts.resources,
    )
    with pytest.raises(ConfigurationError, match="isolated failed Episodes.*Govern is not rerun"):
        compiler.execute(
            "mix.failed", MixSpec((MixSource("source", 1),)), {"govern.source": source.identity}
        )


@pytest.mark.parametrize("backend", ["posix", "oss"])
@pytest.mark.parametrize("where_failed", [False, True])
def test_mix_with_training_locators_excludes_failed_even_when_requested(
    tmp_path, backend, where_failed
):
    from recipe.govern.governance.catalog.schema import catalog_arrow_schema

    artifacts = make_artifacts(tmp_path, backend)
    source = ReceiptReader(artifacts, "source", 4)
    catalog = source.document["catalogs"][0]
    rows = list(artifacts.iter_rows(catalog["shard_refs"]))
    rows[1]["episode_state"] = "failed"
    shards = artifacts.write_rows("mixed/catalog", rows, catalog_arrow_schema())
    catalog["shard_refs"] = shards
    catalog["manifest_ref"] = artifacts.commit_json("mixed/catalog.json", {"shards": shards})
    counts = {"active": 2, "filtered": 1, "failed": 1}
    source.document["datasets"] = [
        {
            "counts": counts,
            "artifact_ref": artifacts.commit_json("mixed/governance.json", {"counts": counts}),
            "part_artifact_refs": [],
        }
    ]
    source.identity = digest(source.document)
    compiler = MixCompiler(
        sources={"source": source},
        stores=artifacts.stores,
        manifest_store="publication",
        resources=artifacts.resources,
    )
    where = {"column": "episode_state", "op": "eq", "value": "failed"} if where_failed else None
    spec = MixSpec((MixSource("source", 1, where=where),))
    identities = {"govern.source": source.identity}
    result = compiler.execute("mix.active", spec, identities)
    receipt = artifacts.load_key(
        f"roboflywheel/manifests/by-digest/{result.mix_digest}/receipt.json"
    )
    selected = list(artifacts.iter_rows(receipt["manifest"]))
    assert {row["episode_uid"] for row in selected} == (
        set() if where_failed else {rows[2]["episode_uid"], rows[3]["episode_uid"]}
    )
    assert receipt["trainable"] is (not where_failed)
    assert source.document["training"]["episode_count"] == 4
    compiler.verify(result)
    assert compiler.execute("mix.active", spec, identities).reused
