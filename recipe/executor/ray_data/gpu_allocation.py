"""GPU-memory-to-Ray-resource allocation policies."""

from __future__ import annotations

import importlib
import math
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol

from recipe.common.core.errors import ConfigurationError

_GIB = 1024**3
_GPU_SHARE_GRANULARITY = 10
_GPU_SHARE_EPSILON = 1e-9


class GpuAllocationResolver(Protocol):
    """Resolve a workload memory request to Ray's logical GPU resource."""

    def logical_gpus_for_memory(self, *, requested_gb: float) -> float: ...


@dataclass(frozen=True, slots=True)
class ExclusiveGpuAllocationResolver:
    """Reserve one whole GPU for each model actor on production clusters."""

    def logical_gpus_for_memory(self, *, requested_gb: float) -> float:
        _require_positive_finite(requested_gb, "requested_gb")
        return 1.0


@dataclass(frozen=True, slots=True)
class NvmlGpuAllocationResolver:
    """Resolve GPU shares from one visible NVIDIA device reported by NVML."""

    device_index: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.device_index, int)
            or isinstance(self.device_index, bool)
            or self.device_index < 0
        ):
            raise ValueError("device_index must be a non-negative integer")

    def logical_gpus_for_memory(self, *, requested_gb: float) -> float:
        """Convert requested memory using the selected visible device capacity."""

        return _conservative_gpu_share(
            requested_gb=requested_gb,
            device_total_gb=self._detect_device_total_memory_gb(),
        )

    def _detect_device_total_memory_gb(self) -> float:
        try:
            pynvml = importlib.import_module("pynvml")
        except ImportError as error:
            raise ConfigurationError(
                "gpu_memory_gb requires nvidia-ml-py for automatic detection; "
                "inject another GPU allocation resolver or declare an explicit gpus value"
            ) from error

        initialized = False
        try:
            pynvml.nvmlInit()
            initialized = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            total_bytes = float(pynvml.nvmlDeviceGetMemoryInfo(handle).total)
        except Exception as error:  # noqa: BLE001 - NVML exposes backend-specific exceptions
            raise ConfigurationError(
                f"could not detect visible GPU {self.device_index} memory for gpu_memory_gb; "
                "inject another GPU allocation resolver or declare an explicit gpus value"
            ) from error
        finally:
            if initialized:
                with suppress(Exception):  # NVML cleanup must not mask the probe result.
                    pynvml.nvmlShutdown()

        total_gb = total_bytes / _GIB
        if not math.isfinite(total_gb) or total_gb <= 0:
            raise ConfigurationError(
                f"visible GPU {self.device_index} reported invalid total memory"
            )
        return total_gb


@dataclass(frozen=True, slots=True)
class FixedGpuCapacityResolver:
    """Resolve GPU shares from a deployment-provided single-device capacity."""

    device_total_gb: float

    def __post_init__(self) -> None:
        _require_positive_finite(self.device_total_gb, "device_total_gb")

    def logical_gpus_for_memory(self, *, requested_gb: float) -> float:
        return _conservative_gpu_share(
            requested_gb=requested_gb,
            device_total_gb=self.device_total_gb,
        )


def _conservative_gpu_share(*, requested_gb: float, device_total_gb: float) -> float:
    """Convert a single-GPU memory requirement to a conservative Ray GPU share."""

    _require_positive_finite(requested_gb, "requested_gb")
    _require_positive_finite(device_total_gb, "device_total_gb")
    if requested_gb > device_total_gb:
        raise ConfigurationError(
            f"gpu_memory_gb={requested_gb:g} exceeds single-GPU capacity ({device_total_gb:g} GiB)"
        )
    scaled_share = (requested_gb / device_total_gb) * _GPU_SHARE_GRANULARITY
    allocation_units = max(1, math.ceil(scaled_share - _GPU_SHARE_EPSILON))
    return allocation_units / _GPU_SHARE_GRANULARITY


def _require_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
