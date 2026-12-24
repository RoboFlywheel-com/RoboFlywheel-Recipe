"""Episode accounting contract for resumable executions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResumeAccounting:
    """Episode-level accounting for one checkpoint-aware Runtime invocation."""

    total_episodes: int
    restored_episodes: int
    processed_episodes: int
    failure_affected_episodes: int
    task_skipped_episodes: int
    unresolved_episodes: int

    def __post_init__(self) -> None:
        counts = (
            self.total_episodes,
            self.restored_episodes,
            self.processed_episodes,
            self.failure_affected_episodes,
            self.task_skipped_episodes,
            self.unresolved_episodes,
        )
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in counts
        ):
            raise ValueError("resume accounting counts must be non-negative integers")
        if sum(counts[1:]) != self.total_episodes:
            raise ValueError(
                "resume accounting must partition every discovered Episode exactly once"
            )

    @property
    def scheduled_episodes(self) -> int:
        """Episodes submitted after valid checkpoint entries were removed."""

        return self.total_episodes - self.restored_episodes
