"""Installed transports for the OpenSearch vector-service resource."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Protocol, cast

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from recipe.common.core.errors import ConfigurationError

if TYPE_CHECKING:
    from recipe.deployment.profiles import OpenSearchProfile

ENTRY_POINT_GROUP = "roboflywheel_curator.opensearch_transports"


class RejectedVectorWriteError(RuntimeError):
    """A transport can prove a mutation was never accepted."""


class RetryableVectorReadError(RuntimeError):
    """A transient read failure with no side effect."""


class VectorServiceTransport(Protocol):
    """One attempt per call using the Vector Search Edition response envelopes."""

    def fetch(self, ids: Sequence[str]) -> bytes: ...

    def count(self, filter_expression: str) -> int: ...

    def query(
        self,
        vector: Sequence[float],
        *,
        filter_expression: str,
        top_k: int,
        output_fields: Sequence[str],
    ) -> bytes: ...

    def add(self, fields: Mapping[str, object], vector: Sequence[float]) -> bytes: ...

    def update(self, vector_id: str, fields: Mapping[str, object]) -> bytes: ...


class VectorTransportProvider(Protocol):
    # Providers own read consistency and reject degraded retrieval after acknowledged writes.
    read_contract_version: str

    def validate(self, profile: OpenSearchProfile) -> None: ...

    def supports_metadata_updates(self, profile: OpenSearchProfile) -> bool: ...

    def query_partitioning(self, profile: OpenSearchProfile) -> tuple[int | None, int]: ...

    def validate_filter(self, profile: OpenSearchProfile, expression: str) -> None: ...

    def open(self, profile: OpenSearchProfile) -> VectorServiceTransport: ...


@dataclass(frozen=True)
class VectorTransportBinding:
    name: str
    distribution: str
    version: str
    options: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for value in (self.name, self.distribution):
            if (
                not isinstance(value, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) is None
            ):
                raise ConfigurationError(
                    "opensearch.transport requires a registered name and distribution"
                )
        if not isinstance(self.version, str):
            raise ConfigurationError(
                "opensearch.transport.version must be an exact package version"
            )
        try:
            Version(self.version)
        except InvalidVersion as error:
            raise ConfigurationError(
                "opensearch.transport.version must be an exact package version"
            ) from error
        if not isinstance(self.options, Mapping) or any(
            not isinstance(k, str) for k in self.options
        ):
            raise ConfigurationError("opensearch.transport.options must be a mapping")
        try:
            options = json.loads(json.dumps(dict(self.options), allow_nan=False, sort_keys=True))
        except (TypeError, ValueError) as error:
            raise ConfigurationError("opensearch.transport.options must be finite JSON") from error
        object.__setattr__(self, "options", options)

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> VectorTransportBinding:
        if not isinstance(value, Mapping) or not set(value) <= {
            "name",
            "distribution",
            "version",
            "options",
        }:
            raise ConfigurationError("invalid opensearch.transport binding")
        try:
            return cls(**dict(value))  # type: ignore[arg-type]
        except TypeError as error:
            raise ConfigurationError(
                "opensearch.transport requires name, distribution and version"
            ) from error


def load_vector_transport(profile: OpenSearchProfile) -> VectorTransportProvider:
    binding = profile.transport
    if binding is None:
        raise ConfigurationError("an installed vector transport is not configured")
    matches = list(entry_points(group=ENTRY_POINT_GROUP, name=binding.name))
    if len(matches) != 1:
        raise ConfigurationError(
            f"vector transport {binding.name!r} must be installed exactly once"
        )
    entry = matches[0]
    dist = entry.dist
    if (
        dist is None
        or canonicalize_name(dist.metadata["Name"]) != canonicalize_name(binding.distribution)
        or Version(dist.version) != Version(binding.version)
    ):
        raise ConfigurationError(
            f"vector transport {binding.name!r} distribution or version mismatch"
        )
    try:
        provider = entry.load()
    except Exception as error:
        raise ConfigurationError(f"unable to import vector transport {binding.name!r}") from error
    if getattr(provider, "read_contract_version", None) not in {"2", "3"}:
        raise ConfigurationError(
            f"vector transport {binding.name!r} {binding.version} "
            "must implement read contract version 2 or 3"
        )
    if any(
        not callable(getattr(provider, method, None))
        for method in (
            "validate",
            "supports_metadata_updates",
            "query_partitioning",
            "validate_filter",
            "open",
        )
    ):
        raise ConfigurationError(f"invalid vector transport provider {binding.name!r}")
    result = cast(VectorTransportProvider, provider)
    result.validate(profile)
    partitioning = result.query_partitioning(profile)
    if not isinstance(partitioning, tuple) or len(partitioning) != 2:
        raise ConfigurationError("invalid vector transport query partitioning")
    workers, block_size = partitioning
    if (
        (workers is None and result.read_contract_version != "3")
        or (workers is not None and (type(workers) is not int or workers < 1))
        or type(block_size) is not int
        or block_size < 1
    ):
        raise ConfigurationError("invalid vector transport query partitioning")
    return result
