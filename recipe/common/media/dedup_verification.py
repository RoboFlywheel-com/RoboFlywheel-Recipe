"""Validated Deployment policy for bounded temporal duplicate verification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

from recipe.common.core.errors import ConfigurationError

_DEFAULT_MATCH_SECONDS = 5.0
_ROBOT_MATCH_SECONDS = 10.0
_ROBOT_MATCH_FRACTION = 0.5


def match_seconds_for_pair(
    duration_a: float,
    duration_b: float,
    *,
    robot: bool = False,
    min_match_seconds: float | None = None,
    min_match_fraction: float | None = None,
) -> float:
    """Resolve the required span from full media durations, never from a sampled window."""
    if not all(math.isfinite(t) and t > 0 for t in (duration_a, duration_b)):
        raise ValueError("both video durations must be finite and positive")
    # Explicit duration settings retain their original meaning on both routes.
    if robot and min_match_seconds is None and min_match_fraction is None:
        min_match_seconds, min_match_fraction = _ROBOT_MATCH_SECONDS, _ROBOT_MATCH_FRACTION
    if min_match_seconds is None:
        min_match_seconds = _DEFAULT_MATCH_SECONDS
    if min_match_fraction:
        return min(min_match_seconds, min(duration_a, duration_b) * min_match_fraction)
    return min_match_seconds


@dataclass(frozen=True, slots=True)
class DedupVerificationConfig:
    """Temporal verification controls; absent Deployment policy disables verification.

    Sampling limits bound each alignment window. Implementations must additionally
    bound total video sampling and release cached media at the Stage lifecycle end.
    """

    enabled: bool = False
    upper_threshold: float | None = 0.998
    coarse_fps: float = 1.0
    window_seconds: float = 20.0
    coarse_similarity_threshold: float = 0.9
    # Accepted for author-file compatibility; contrast is now a search bonus,
    # never an additional confirmation gate.
    contrast_margin: float = 0.02
    gap_penalty: float = 0.015
    min_match_seconds: float | None = None
    max_candidates: int = 3
    verification_fps: float = 6.0
    frame_similarity_threshold: float = 0.93
    min_frame_ratio: float = 0.9
    max_alignment_error_seconds: float = 0.5
    max_cached_videos: int = 8
    # Per Dataset verifier: both videos share this HTTP request/queue bound.
    max_in_flight_requests: int = 4
    search_fps: float = 2.0
    search_partner_fps: float = 6.0
    max_seed_clocks: int = 3
    max_holdouts: int = 6
    max_piecewise_holdouts: int = 6
    min_match_fraction: float | None = None
    spatial_diagnostics: bool = False

    def __post_init__(self) -> None:
        if self.min_match_seconds is not None or self.min_match_fraction is not None:
            if self.min_match_seconds is None:
                object.__setattr__(self, "min_match_seconds", _DEFAULT_MATCH_SECONDS)
            if self.min_match_fraction is None:
                object.__setattr__(self, "min_match_fraction", 0.0)
        for flag in ("enabled", "spatial_diagnostics"):
            if type(getattr(self, flag)) is not bool:
                raise ConfigurationError(f"dedup_verification.{flag} must be a boolean")
        for name, integer_maximum in (
            ("max_candidates", 10),
            ("max_cached_videos", 32),
            ("max_in_flight_requests", 32),
            ("max_seed_clocks", 12),
            ("max_holdouts", 24),
            ("max_piecewise_holdouts", 12),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= integer_maximum:
                raise ConfigurationError(
                    f"dedup_verification.{name} must be an integer in [1, {integer_maximum}]"
                )
        ranges = {
            "upper_threshold": (0.0, 1.0, False),
            "coarse_fps": (0.0, 5.0, False),
            "window_seconds": (0.0, 60.0, False),
            "coarse_similarity_threshold": (0.0, 1.0, True),
            "contrast_margin": (0.0, 1.0, True),
            "gap_penalty": (0.0, 1.0, True),
            "min_match_seconds": (0.0, 60.0, False),
            "min_match_fraction": (0.0, 1.0, True),
            "verification_fps": (0.0, 10.0, False),
            "search_fps": (0.0, 10.0, False),
            "search_partner_fps": (0.0, 10.0, False),
            "frame_similarity_threshold": (0.0, 1.0, True),
            "min_frame_ratio": (0.0, 1.0, False),
            "max_alignment_error_seconds": (0.0, 60.0, True),
        }
        if self.upper_threshold is None:
            del ranges["upper_threshold"]
        if self.min_match_seconds is None:
            del ranges["min_match_seconds"], ranges["min_match_fraction"]
        for name, (minimum, maximum, inclusive) in ranges.items():
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or value > maximum
                or (value < minimum if inclusive else value <= minimum)
                or not math.isfinite(value)
            ):
                left = "[" if inclusive else "("
                raise ConfigurationError(
                    f"dedup_verification.{name} must be finite in {left}{minimum}, {maximum}]"
                )
            # Canonical numeric serialization gives equivalent author values one identity.
            object.__setattr__(self, name, float(value) if value else 0.0)
        if self.verification_fps < self.coarse_fps:
            raise ConfigurationError("dedup_verification.verification_fps must be >= coarse_fps")
        if self.verification_fps < 3:
            raise ConfigurationError("dedup_verification.verification_fps must be >= 3")
        if self.window_seconds * self.verification_fps > 300:
            raise ConfigurationError(
                "dedup_verification.window_seconds * verification_fps must be <= 300"
            )
        if self.search_partner_fps < self.search_fps:
            raise ConfigurationError("dedup_verification.search_partner_fps must be >= search_fps")
        if (
            self.window_seconds * self.search_fps > 300
            or (2 * self.window_seconds + 1.6) * self.search_partner_fps > 300
        ):
            raise ConfigurationError("dedup_verification dense search must have <= 300 samples")
        coarse_samples = math.ceil(self.window_seconds * self.coarse_fps)
        coarse_span = (coarse_samples - 1) / self.coarse_fps if coarse_samples >= 3 else 0.0
        # Search excludes the window endpoint. Independent validation starts half
        # a step later and needs room at both ends, including decoded PTS filtering.
        holdout_samples = math.ceil(coarse_span * self.verification_fps - 0.5)
        holdout_span = coarse_span - 2 / self.verification_fps
        # A mixed input can use either route. Reserve the longer automatic span.
        required_span = self.min_match_seconds or _ROBOT_MATCH_SECONDS
        if coarse_samples < 3 or holdout_samples < 3 or required_span > holdout_span:
            raise ConfigurationError(
                "dedup_verification.window_seconds and sampling rates must preserve "
                "at least three fitting and validation samples, and min_match_seconds "
                "after reserving two verification steps from the coarse sampled span; "
                "increase window_seconds or reduce min_match_seconds"
            )
        if self.coarse_similarity_threshold > self.frame_similarity_threshold:
            raise ConfigurationError(
                "dedup_verification.coarse_similarity_threshold must be <= "
                "frame_similarity_threshold"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DedupVerificationConfig:
        if not isinstance(raw, Mapping):
            raise ConfigurationError("dedup_verification must be a mapping")
        unknown = set(raw) - {item.name for item in fields(cls)}
        if unknown:
            raise ConfigurationError(
                "unknown dedup_verification fields: " + ", ".join(sorted(map(str, unknown)))
            )
        for key in ("min_match_seconds", "min_match_fraction"):
            if key in raw and raw[key] is None:
                raise ConfigurationError(f"dedup_verification.{key} must be numeric")
        return cls(**dict(raw))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        # Preserve automatic routing through deployment freeze/thaw and Worker injection.
        if self.min_match_seconds is None:
            del result["min_match_seconds"], result["min_match_fraction"]
        return result
