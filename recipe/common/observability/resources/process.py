"""Process resource provider using only Python and procfs primitives."""

from __future__ import annotations

import os
import platform
import resource
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recipe.common.observability.resources.models import (
    ExclusiveProcessOwnership,
    ResourceObservationSample,
    ResourceScope,
    observation,
    resolve_scope,
)


class ProcessResourceProvider:
    name = "process"

    def __init__(
        self,
        *,
        proc_statm_path: Path = Path("/proc/self/statm"),
        ownership: ExclusiveProcessOwnership | None = None,
        page_size: int | None = None,
        getrusage: Callable[[int], Any] = resource.getrusage,
        platform_name: str | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._proc_statm_path = proc_statm_path
        self._ownership = ownership
        self._page_size = page_size or int(os.sysconf("SC_PAGE_SIZE"))
        self._getrusage = getrusage
        self._platform_name = platform_name or platform.system()
        self._clock = clock or _utc_now

    def sample(self) -> ResourceObservationSample:
        observed_at = self._clock()
        scope, physical_group = resolve_scope(self._ownership, default=ResourceScope.OBSERVER)
        observations = []
        try:
            resident_pages = int(self._proc_statm_path.read_text(encoding="ascii").split()[1])
            rss = resident_pages * self._page_size
            if rss < 0:
                raise ValueError("negative RSS")
        except (IndexError, OSError, UnicodeError, ValueError) as error:
            observations.append(
                observation(
                    "process.rss_bytes",
                    observed_at=observed_at,
                    source="procfs",
                    scope=scope,
                    unavailable_reason=f"proc RSS unavailable: {type(error).__name__}",
                    physical_group=physical_group,
                )
            )
        else:
            observations.append(
                observation(
                    "process.rss_bytes",
                    observed_at=observed_at,
                    source="procfs",
                    scope=scope,
                    value=rss,
                    physical_group=physical_group,
                )
            )

        try:
            usage = self._getrusage(resource.RUSAGE_SELF)
            multiplier = 1 if self._platform_name == "Darwin" else 1024
            maximum_rss = int(usage.ru_maxrss) * multiplier
            cpu_seconds = float(usage.ru_utime) + float(usage.ru_stime)
            if maximum_rss < 0 or cpu_seconds < 0:
                raise ValueError("negative process usage")
        except (AttributeError, OSError, TypeError, ValueError) as error:
            reason = f"process usage unavailable: {type(error).__name__}"
            for metric in ("process.max_rss_bytes", "process.cpu_seconds_total"):
                observations.append(
                    observation(
                        metric,
                        observed_at=observed_at,
                        source="getrusage",
                        scope=scope,
                        unavailable_reason=reason,
                        physical_group=physical_group,
                    )
                )
        else:
            observations.extend(
                (
                    observation(
                        "process.max_rss_bytes",
                        observed_at=observed_at,
                        source="getrusage",
                        scope=scope,
                        value=maximum_rss,
                        physical_group=physical_group,
                    ),
                    observation(
                        "process.cpu_seconds_total",
                        observed_at=observed_at,
                        source="getrusage",
                        scope=scope,
                        value=cpu_seconds,
                        physical_group=physical_group,
                        counter_reset_id="process-lifetime",
                    ),
                )
            )
        return ResourceObservationSample(observed_at, tuple(observations))

    def close(self) -> None:
        return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
