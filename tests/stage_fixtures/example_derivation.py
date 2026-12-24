"""Minimal registered derivation Operator used by examples and closure tests."""

from __future__ import annotations

from recipe.common.core.errors import EpisodeDataError
from recipe.common.core.models import Episode
from recipe.common.core.operator import OperatorProperties
from recipe.common.core.registry import ComponentKind, component
from recipe.govern.governance.annotation import (
    AnnotationSegment,
    AnnotationTrack,
    DerivationResult,
    EpisodeAnnotation,
)
from recipe.govern.stages.operators.derivation import DerivationOperator

STAGE_EXTENSION = {"api_version": 1, "requires_recipe": ">=0.1.0.dev1,<0.2"}


@component(name="example_derivation", kind=ComponentKind.OPERATOR)
class ExampleDerivationOperator(DerivationOperator):
    """Emit one full-Episode segment annotation for every active parent Episode."""

    @staticmethod
    def validate_configuration(
        *,
        label_en: str = "example segment",
        label_cn: str | None = None,
        track_name: str = "subtask",
        fps: int = 30,
    ) -> None:
        if not isinstance(label_en, str) or not label_en.strip():
            raise ValueError("label_en must be a non-empty string")
        if label_cn is not None and (not isinstance(label_cn, str) or not label_cn.strip()):
            raise ValueError("label_cn must be null or a non-empty string")
        if not isinstance(track_name, str) or not track_name.strip():
            raise ValueError("track_name must be a non-empty string")
        if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
            raise ValueError("fps must be a positive integer")

    def __init__(
        self,
        *,
        label_en: str = "example segment",
        label_cn: str | None = None,
        track_name: str = "subtask",
        fps: int = 30,
    ) -> None:
        ExampleDerivationOperator.validate_configuration(
            label_en=label_en, label_cn=label_cn, track_name=track_name, fps=fps
        )
        parameters = {
            "fps": fps,
            "label_cn": label_cn,
            "label_en": label_en,
            "track_name": track_name,
        }
        super().__init__(
            name="example_derivation",
            version="1",
            parameters=parameters,
            properties=OperatorProperties(
                deterministic=True,
                idempotent=True,
                has_side_effects=False,
                allows_retry=True,
            ),
        )
        self.label_en = label_en
        self.label_cn = label_cn
        self.track_name = track_name
        self.fps = fps

    def derive_episode(self, parent: Episode) -> DerivationResult:
        frame_count = parent.ref.frame_count
        if frame_count is None or frame_count <= 0:
            raise EpisodeDataError("example_derivation requires a positive frame_count")
        annotation = EpisodeAnnotation(
            episode_index=parent.source_ref.source_episode_index,
            fps=self.fps,
            num_frames=frame_count,
            tracks=(
                AnnotationTrack(
                    name=self.track_name,
                    kind="segment",
                    segments=(
                        AnnotationSegment(
                            label={"cn": self.label_cn, "en": self.label_en},
                            start=0,
                            end=frame_count - 1,
                        ),
                    ),
                ),
            ),
        )
        return DerivationResult.from_annotation(parent, annotation)
