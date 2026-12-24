"""Backend-aware resource observation contracts and providers."""

from recipe.common.observability.resources.cgroup import CgroupV2ResourceProvider
from recipe.common.observability.resources.models import (
    RESOURCE_METRIC_CATALOG,
    RESOURCE_OBSERVATION_SCHEMA_VERSION,
    RESOURCE_PROVIDER_API_VERSION,
    RESOURCE_SAMPLE_SCHEMA_VERSION,
    RESOURCE_SAMPLING_API_VERSION,
    ExclusiveProcessOwnership,
    ResourceMetricDescriptor,
    ResourceMetricKind,
    ResourceObservation,
    ResourceObservationSample,
    ResourceScope,
)
from recipe.common.observability.resources.nvml import NvmlResourceProvider
from recipe.common.observability.resources.process import ProcessResourceProvider
from recipe.common.observability.resources.session import (
    CallbackResourceConsumer,
    EvidenceResourceConsumer,
    MetricsResourceConsumer,
    ResourceComponentHealth,
    ResourceProvider,
    ResourceSampleConsumer,
    ResourceSamplingHealth,
    ResourceSamplingSession,
)

__all__ = [
    "RESOURCE_METRIC_CATALOG",
    "RESOURCE_OBSERVATION_SCHEMA_VERSION",
    "RESOURCE_PROVIDER_API_VERSION",
    "RESOURCE_SAMPLE_SCHEMA_VERSION",
    "RESOURCE_SAMPLING_API_VERSION",
    "CallbackResourceConsumer",
    "CgroupV2ResourceProvider",
    "ExclusiveProcessOwnership",
    "EvidenceResourceConsumer",
    "MetricsResourceConsumer",
    "NvmlResourceProvider",
    "ProcessResourceProvider",
    "ResourceComponentHealth",
    "ResourceMetricDescriptor",
    "ResourceMetricKind",
    "ResourceObservation",
    "ResourceObservationSample",
    "ResourceProvider",
    "ResourceSampleConsumer",
    "ResourceSamplingHealth",
    "ResourceSamplingSession",
    "ResourceScope",
]
