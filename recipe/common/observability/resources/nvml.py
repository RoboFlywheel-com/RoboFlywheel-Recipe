"""Optional NVML provider with lazy imports and failure isolation."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from datetime import datetime, timezone
from types import ModuleType
from typing import Any

from recipe.common.observability.resources.models import (
    ExclusiveProcessOwnership,
    ResourceObservationSample,
    ResourceScope,
    observation,
    resolve_scope,
)

_GPU_METRICS = (
    "gpu.memory.used_bytes",
    "gpu.memory.total_bytes",
    "gpu.utilization_ratio",
)


class NvmlResourceProvider:
    name = "nvml"

    def __init__(
        self,
        *,
        ownership: ExclusiveProcessOwnership | None = None,
        module_loader: Callable[[], ModuleType] | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        self._ownership = ownership
        self._module_loader = module_loader or (lambda: importlib.import_module("pynvml"))
        self._clock = clock or _utc_now
        self._module: Any | None = None
        self._initialized = False
        self._closed = False
        self._startup_failure: str | None = None

    def sample(self) -> ResourceObservationSample:
        observed_at = self._clock()
        scope, physical_group = resolve_scope(self._ownership, default=ResourceScope.DEVICE)
        if self._closed:
            return self._unavailable(
                observed_at, "provider_closed", scope=scope, physical_group=physical_group
            )
        if self._startup_failure is not None:
            return self._unavailable(
                observed_at,
                self._startup_failure,
                scope=scope,
                physical_group=physical_group,
            )
        if not self._initialized:
            try:
                module = self._module_loader()
                module.nvmlInit()
            except (ImportError, ModuleNotFoundError):
                self._startup_failure = "missing_library"
                return self._unavailable(
                    observed_at,
                    self._startup_failure,
                    scope=scope,
                    physical_group=physical_group,
                )
            except Exception as error:
                self._startup_failure = _nvml_reason(error)
                return self._unavailable(
                    observed_at,
                    self._startup_failure,
                    scope=scope,
                    physical_group=physical_group,
                )
            self._module = module
            self._initialized = True

        assert self._module is not None
        try:
            count = int(self._module.nvmlDeviceGetCount())
        except Exception as error:
            return self._unavailable(
                observed_at,
                _nvml_reason(error),
                scope=scope,
                physical_group=physical_group,
            )
        if count <= 0:
            return self._unavailable(
                observed_at, "no_device", scope=scope, physical_group=physical_group
            )

        values = []
        for index in range(count):
            subject = f"gpu:{index}"
            try:
                handle = self._module.nvmlDeviceGetHandleByIndex(index)
                memory = self._module.nvmlDeviceGetMemoryInfo(handle)
                utilization = self._module.nvmlDeviceGetUtilizationRates(handle)
                ratio = float(utilization.gpu) / 100.0
                used = int(memory.used)
                total = int(memory.total)
                if used < 0 or total < 0 or not 0 <= ratio <= 1:
                    raise ValueError("invalid NVML value")
            except Exception as error:
                reason = _nvml_reason(error)
                for metric in _GPU_METRICS:
                    values.append(
                        observation(
                            metric,
                            observed_at=observed_at,
                            source="nvml",
                            scope=scope,
                            unavailable_reason=reason,
                            subject=subject,
                            physical_group=physical_group,
                        )
                    )
                continue
            values.extend(
                (
                    observation(
                        "gpu.memory.used_bytes",
                        observed_at=observed_at,
                        source="nvml",
                        scope=scope,
                        value=used,
                        subject=subject,
                        physical_group=physical_group,
                    ),
                    observation(
                        "gpu.memory.total_bytes",
                        observed_at=observed_at,
                        source="nvml",
                        scope=scope,
                        value=total,
                        subject=subject,
                        physical_group=physical_group,
                    ),
                    observation(
                        "gpu.utilization_ratio",
                        observed_at=observed_at,
                        source="nvml",
                        scope=scope,
                        value=ratio,
                        subject=subject,
                        physical_group=physical_group,
                    ),
                )
            )
        return ResourceObservationSample(observed_at, tuple(values))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._initialized and self._module is not None:
            try:
                self._module.nvmlShutdown()
            except Exception:
                return
            finally:
                self._initialized = False

    def _unavailable(
        self,
        observed_at: str,
        reason: str,
        *,
        scope: ResourceScope,
        physical_group: str | None,
    ) -> ResourceObservationSample:
        return ResourceObservationSample(
            observed_at,
            tuple(
                observation(
                    metric,
                    observed_at=observed_at,
                    source="nvml",
                    scope=scope,
                    unavailable_reason=reason,
                    physical_group=physical_group,
                )
                for metric in _GPU_METRICS
            ),
        )


def _nvml_reason(error: BaseException) -> str:
    name = type(error).__name__.lower()
    message = str(error).lower()
    if "permission" in name or "permission" in message or "no_permission" in name:
        return "permission_denied"
    if "notfound" in name or "not found" in message or "library" in message:
        return "missing_library"
    return f"api_failure:{type(error).__name__}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
