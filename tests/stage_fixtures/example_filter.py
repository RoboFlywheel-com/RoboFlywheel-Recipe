"""Deterministic filter Operator used by the M0 short-circuit demo."""

from recipe.common.core import Episode
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component


@component(name="example_filter", kind=ComponentKind.OPERATOR)
class ExampleFilterOperator(Operator):
    """Mark every active Episode inactive while retaining it for materialization."""

    @staticmethod
    def validate_configuration(*, reason: str = "filtered by example_filter") -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")

    def __init__(self, *, reason: str = "filtered by example_filter") -> None:
        ExampleFilterOperator.validate_configuration(reason=reason)
        super().__init__(
            name="example_filter",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.reason = reason

    def process_episode(self, episode: Episode) -> None:
        """Persist one filter fact; downstream Operators short-circuit automatically."""

        episode.mark_filtered(self.name, self.reason)
