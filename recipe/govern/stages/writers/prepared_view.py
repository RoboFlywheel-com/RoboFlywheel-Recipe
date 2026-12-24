"""Small immutable Dataset preparation carried by backend Task envelopes."""

from __future__ import annotations

import json
from copy import copy
from dataclasses import dataclass
from typing import Any

from recipe.common.core.errors import ContractError, DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.stage import Stage
from recipe.govern.governance import GovernanceFileIdentity, GovernanceSchemaDescriptor
from recipe.govern.stages.writers.governance import GovernanceSidecarWriter


@dataclass(frozen=True, slots=True)
class GovernanceWriterView:
    stage_name: str
    manifest: DatasetManifest
    identity: GovernanceFileIdentity
    schema: GovernanceSchemaDescriptor
    dataset_results_json: str
    frame_detections_enabled: bool
    plan_fingerprint: str
    source_fingerprint: str

    def __post_init__(self) -> None:
        if (
            self.identity.dataset_id != self.manifest.dataset_id
            or self.identity.dataset_uri != self.manifest.dataset_uri
            or self.identity.governance_schema_digest != self.schema.digest
            or self.identity.governance_plan_fingerprint != self.plan_fingerprint
        ):
            raise DataInvariantError("Governance worker preparation identity differs")

    @classmethod
    def from_writer(
        cls,
        writer: GovernanceSidecarWriter,
        dataset_uri: str,
        *,
        plan_fingerprint: str,
        source_fingerprint: str,
    ) -> GovernanceWriterView:
        identity = writer.get_prepared_identity(dataset_uri)
        return cls(
            writer.name,
            writer._manifests[dataset_uri],
            identity,
            writer.governance_schema,
            json.dumps(
                writer._dataset_operator_results[dataset_uri],
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ),
            writer.frame_detections_enabled,
            plan_fingerprint,
            source_fingerprint,
        )

    def bind(self, stage: Stage[Any, Any]) -> Stage[Any, Any]:
        if not isinstance(stage, GovernanceSidecarWriter) or stage.name != self.stage_name:
            raise ContractError("Governance preparation view belongs to a different Stage")
        view = copy(stage)
        uri = self.manifest.dataset_uri
        view._manifests = {uri: self.manifest}
        view._identities = {uri: self.identity}
        view._dataset_operator_results = {uri: json.loads(self.dataset_results_json)}
        view._refs = {}
        view._sealed_source = None
        view._staged_faiss_indexes = None
        view._prepared = True
        view._finalized = False
        view.frame_detections_enabled = self.frame_detections_enabled
        view.governance_schema = self.schema
        return view
