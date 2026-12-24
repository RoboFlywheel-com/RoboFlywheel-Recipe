"""Minimal external Operator for proving a remote Dataset input path.

Reads one real Parquet column per Episode (default ``timestamp``), records the
frame count and time span as Governance attributes, and tags the Episode.
It never decodes media and loads no models, so per-Episode cost stays at one
small Parquet file even for very large remote Datasets.
"""

from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.stage import (
    ComponentKind,
    ConfigurationError,
    Episode,
    EpisodeDataError,
    Operator,
    OperatorProperties,
    PipelineOutputDeclaration,
    PipelineOutputs,
    component,
)

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev0,<0.2"}


@component(name="remote_input_probe", kind=ComponentKind.OPERATOR)
class RemoteInputProbe(Operator):
    GOVERNANCE_OUTPUTS = PipelineOutputs(
        tags=(
            PipelineOutputDeclaration(
                "remote_input_probed", "remote_input_probed", catalog_visible=True
            ),
        ),
        attributes=(
            PipelineOutputDeclaration(
                "probe_frame_count",
                "probe_frame_count",
                catalog_visible=True,
                physical_type=GovernanceOutputType.INT64,
            ),
            PipelineOutputDeclaration(
                "probe_duration_seconds",
                "probe_duration_seconds",
                physical_type=GovernanceOutputType.FLOAT64,
            ),
        ),
    )

    @staticmethod
    def validate_configuration(*, field: str = "timestamp") -> str:
        if not isinstance(field, str) or not field.strip():
            raise ConfigurationError("field must be a non-empty string")
        return field

    def __init__(self, *, field: str = "timestamp") -> None:
        self.field = RemoteInputProbe.validate_configuration(field=field)
        super().__init__(
            name="remote_input_probe",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        values = episode.fields[self.field]
        frame_count = episode.ref.frame_count
        if len(values) != frame_count:
            raise EpisodeDataError(
                f"probe field {self.field!r} length differs from frame count "
                f"for {episode.episode_uid}"
            )
        duration = float(values[-1]) - float(values[0]) if frame_count else 0.0
        episode.record_attribute("probe_frame_count", frame_count, stage_name=self.name)
        episode.record_attribute("probe_duration_seconds", duration, stage_name=self.name)
        episode.add_tag("remote_input_probed", stage_name=self.name)
