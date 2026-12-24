from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from recipe.govern.governance import (
    GovernanceFormat,
    GovernancePart,
    GovernanceSchemaError,
    GovernanceShardManifest,
)


def _manifest() -> GovernanceShardManifest:
    return GovernanceShardManifest.create(
        dataset_id="dataset-a",
        run_id="run-a",
        storage_format=GovernanceFormat.PARQUET,
        row_count_total=2,
        parts=(
            GovernancePart(
                path="meta/roboflywheel/governance/run-a/part-00000.parquet",
                row_count=2,
                size_bytes=128,
                sha256="a" * 64,
                min_episode_index=0,
                max_episode_index=1,
            ),
        ),
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw.update(dataset_id=""),
        lambda raw: raw.update(run_id="bad/run"),
        lambda raw: raw.update(schema_version="1"),
        lambda raw: raw.update(row_count_total=True),
        lambda raw: raw.update(parts=[]),
        lambda raw: raw["parts"][0].update(path=""),
        lambda raw: raw["parts"][0].update(row_count=True),
        lambda raw: raw["parts"][0].update(size_bytes=-1),
        lambda raw: raw["parts"][0].update(sha256="A" * 64),
        lambda raw: raw["parts"][0].update(min_episode_index=2, max_episode_index=1),
    ],
)
def test_manifest_deserialization_rejects_implicit_or_invalid_values(
    mutate: Callable[[dict[str, object]], object],
) -> None:
    raw = _manifest().to_dict()
    mutate(raw)

    with pytest.raises(GovernanceSchemaError):
        GovernanceShardManifest.from_bytes(json.dumps(raw).encode("utf-8"))


def test_manifest_round_trip_preserves_canonical_payload() -> None:
    manifest = _manifest()

    assert GovernanceShardManifest.from_bytes(manifest.to_bytes()) == manifest
