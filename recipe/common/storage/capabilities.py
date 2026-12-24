"""Capabilities declared by concrete ArtifactStore implementations."""

from __future__ import annotations

from enum import Enum


class StoreCapability(str, Enum):
    """Durable primitives that output bindings may require from a Store."""

    READ_WRITE = "read_write"
    # Compatibility alias for the initial ADR 0032 implementation. The capability
    # describes Store I/O, not necessarily access through a local filesystem.
    LOCAL_READ_WRITE = "read_write"
    CROSS_NODE_VISIBILITY = "cross_node_visibility"
    ATOMIC_REPLACE = "atomic_replace"
    COMPARE_AND_SWAP = "compare_and_swap"
    EXACT_KEY_DELETE = "exact_key_delete"
    READBACK_VERIFY = "readback_verify"
    # Exact object versions change with content and support conditional reads.
    CONTENT_VERSION = "content_version"
