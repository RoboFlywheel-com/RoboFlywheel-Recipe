"""Single-file extension used only by execution recovery contract tests."""

from recipe.stage import ComponentKind, Episode, Operator, OperatorProperties, component

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev1,<0.2"}


@component(name="customer_quality", kind=ComponentKind.OPERATOR)
class RecoveryProbe(Operator):
    def __init__(self) -> None:
        super().__init__(
            name="customer_quality",
            properties=OperatorProperties(
                deterministic=True, idempotent=True, has_side_effects=False, allows_retry=True
            ),
        )

    def process_episode(self, episode: Episode) -> None:
        episode.record_score("quality", 1.0, stage_name=self.name)
