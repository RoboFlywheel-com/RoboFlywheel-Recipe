"""Source-colocated aggregate dataset governance publication."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.storage import ArtifactRef, StorageRole, StoreSet
from recipe.common.storage._io import compute_file_identity
from recipe.govern.governance.paths import dataset_governance_file_key, join_dataset_uri


class DatasetGovernancePublisher:
    """Commit one immutable aggregate governance document per dataset run."""

    def __init__(self, stores: StoreSet, *, scratch_root: str | Path) -> None:
        self._stores = stores
        self._scratch_root = Path(scratch_root)

    def publish(
        self,
        *,
        manifest: DatasetManifest,
        run_id: str,
        operator_results: Mapping[str, Any],
    ) -> ArtifactRef:
        store_name, store = self._stores.select_for_uri(manifest.dataset_uri)
        del store_name
        payload = {
            "schema_version": "1",
            "dataset_id": manifest.dataset_id,
            "source_dataset_uri": manifest.dataset_uri,
            "run_id": run_id,
            "operator_results": deepcopy(dict(operator_results)),
        }
        data = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        target = store.parse_location(
            join_dataset_uri(manifest.dataset_uri, dataset_governance_file_key(run_id)),
            role=StorageRole.GOVERNANCE,
        )
        self._scratch_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=self._scratch_root, prefix=".dataset-governance-"
        ) as directory:
            path = Path(directory) / "dataset.json"
            path.write_bytes(data)
            identity = compute_file_identity(path)
            ref = store.commit_file(path, target, identity, kind="dataset_governance")
        if ref.identity != identity:
            raise DataInvariantError(
                f"published dataset governance identity differs from local bytes: {target.uri}"
            )
        return ref
