"""Minimal custom Operator for local debugging."""

import math
import time

from recipe.common.core import Episode
from recipe.common.core.operator import Operator, OperatorProperties
from recipe.common.core.registry import ComponentKind, component

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev1,<0.2"}


@component(name="example_tag", kind=ComponentKind.OPERATOR)
class ExampleTagOperator(Operator):
    """Attach one deterministic in-memory tag to every active Episode."""

    METADATA_KEY = "example_tag"

    @staticmethod
    def validate_configuration(
        *, tag: str, stress_100_columns: bool = False, delay_seconds: float = 0.0
    ) -> None:
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError("tag must be a non-empty string")
        if not isinstance(stress_100_columns, bool):
            raise ValueError("stress_100_columns must be a boolean")
        if (
            isinstance(delay_seconds, bool)
            or not isinstance(delay_seconds, (int, float))
            or not math.isfinite(delay_seconds)
            or delay_seconds < 0
        ):
            raise ValueError("delay_seconds must be a finite non-negative number")

    def __init__(
        self, *, tag: str, stress_100_columns: bool = False, delay_seconds: float = 0.0
    ) -> None:
        ExampleTagOperator.validate_configuration(
            tag=tag, stress_100_columns=stress_100_columns, delay_seconds=delay_seconds
        )
        super().__init__(
            name="example_tag",
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.tag = tag
        self.stress_100_columns = stress_100_columns
        self.delay_seconds = delay_seconds

    def process_episode(self, episode: Episode) -> None:
        """Set the tag and record a passed fact with an explanatory message."""

        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        episode.metadata[self.METADATA_KEY] = self.tag
        episode.add_tag(self.tag, stage_name=self.name)
        if self.stress_100_columns:
            source_order = episode.source_ref.source_order
            for index in range(40):
                episode.record_score(
                    f"stress_score_{index:02d}",
                    ((source_order * 41 + index * 97) % 1009) / 1008,
                    stage_name=self.name,
                )
                if (source_order + index) % 2 == 0:
                    episode.add_tag(f"stress_tag_{index:02d}", stage_name=self.name)
            for index in range(10):
                episode.record_attribute(
                    f"stress_int_{index:02d}",
                    source_order * 10 + index,
                    stage_name=self.name,
                )
                episode.record_attribute(
                    f"stress_string_{index:02d}",
                    f"bucket_{(source_order + index) % 97:02d}",
                    stage_name=self.name,
                )
        episode.record_passed(self.name, f"tag={self.tag}")
