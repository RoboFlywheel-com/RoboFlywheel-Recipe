"""OpenSearch Vector Search Edition retrieval and bounded governance output."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import socket
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from recipe.common.core import Episode
from recipe.common.core.errors import ConfigurationError, DataInvariantError
from recipe.common.core.operator import Operator, OperatorProperties, store_operator_result
from recipe.common.core.registry import ComponentKind, component
from recipe.common.core.stage import StageResources
from recipe.common.observability.logging.context import current_correlation_context
from recipe.deployment.profiles import OpenSearchProfile
from recipe.govern.governance.descriptor import GovernanceOutputType
from recipe.govern.spec import (
    ComponentSpec,
    ConvergeSpec,
    GovernSpec,
    PipelineOutputDeclaration,
    PipelineOutputs,
)
from recipe.govern.vector.service_transport import (
    RejectedVectorWriteError,
    RetryableVectorReadError,
    VectorServiceTransport,
    load_vector_transport,
)


def compact_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def identity_digest(value: object) -> str:
    return hashlib.sha256(compact_json(value).encode("utf-8")).hexdigest()


def vector_identity(fields: Mapping[str, object]) -> str:
    values = {key: fields.get(key) for key in ("video_uri", "algorithm_id")}
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise DataInvariantError("vector identity requires video_uri and algorithm_id")
    return "vec_" + identity_digest(values)


_FLOAT32_UNIT_NORM_TOLERANCE = 1e-5


def _float32_values(vector: Sequence[float], dimension: int) -> tuple[bytes, tuple[float, ...]]:
    if len(vector) != dimension or any(
        isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
        for v in vector
    ):
        raise DataInvariantError("OpenSearch vector has invalid dimension or values")
    try:
        encoded = struct.pack("<" + "f" * dimension, *vector)
        values = struct.unpack("<" + "f" * dimension, encoded)
    except (OverflowError, struct.error) as error:
        raise DataInvariantError("OpenSearch vector cannot be represented as float32") from error
    if not all(math.isfinite(v) for v in values):
        raise DataInvariantError("OpenSearch vector cannot be represented as finite float32")
    return encoded, values


def vector_digest(vector: Sequence[float], dimension: int) -> str:
    """Fingerprint the producer's normalized float32 values before service transport."""
    encoded, values = _float32_values(vector, dimension)
    if not math.isclose(
        math.fsum(v * v for v in values),
        1.0,
        rel_tol=0.0,
        abs_tol=_FLOAT32_UNIT_NORM_TOLERANCE,
    ):
        raise DataInvariantError("OpenSearch cosine vectors must be finite normalized float32")
    return hashlib.sha256(encoded).hexdigest()


def _validated_digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DataInvariantError("OpenSearch vector digest must be a lowercase SHA-256")
    return value


def _normalize_readback_vector(
    vector: Sequence[float], dimension: int, component_abs_error: float
) -> list[float]:
    """Bound decimal transport error in L2, then normalize only the query copy."""
    _, values = _float32_values(vector, dimension)
    squared_norm = math.fsum(v * v for v in values)
    error_l2 = math.sqrt(dimension) * component_abs_error
    # ||q-v|| <= sqrt(d)*epsilon and | ||v||^2-1 | <= the producer FP32 tolerance.
    tolerance = (
        _FLOAT32_UNIT_NORM_TOLERANCE
        + 2 * math.sqrt(1 + _FLOAT32_UNIT_NORM_TOLERANCE) * error_l2
        + error_l2 * error_l2
    )
    if squared_norm == 0 or abs(squared_norm - 1.0) > tolerance:
        raise DataInvariantError("OpenSearch readback vector exceeds its numeric error bound")
    norm = math.sqrt(squared_norm)
    _, normalized = _float32_values([v / norm for v in values], dimension)
    return list(normalized)


class VectorServiceControl(Protocol):
    """Binding-wide read permits; writes have no shared ownership or intent state."""

    def acquire_query(self) -> None: ...


class IncompleteRetrievalError(RuntimeError):
    """The bounded query budget could not establish the requested Episode top-k."""


class RejectedWriteError(RuntimeError):
    """The single-document request was definitively not accepted."""


_REJECTED_WRITE_HTTP_CODES = {400, 401, 403, 404, 405, 409, 413, 415, 422, 429}


_STRING_FIELDS = {
    "dataset_path",
    "video_uri",
    "feature_key",
    "model_id",
    "model_revision",
}
_OUTPUT_FIELDS = [
    "schema_version",
    "video_uri",
    "algorithm_id",
    "dataset_path",
    "episode_index",
    "feature_key",
    "model_id",
    "model_revision",
    "dimension",
    "vector_digest",
    "dedup_status",
    "duplicate_of_episode_index",
    "task_names",
    "is_ego",
]


def _field_type(field: str, profile: OpenSearchProfile) -> str:
    if field in _STRING_FIELDS:
        return "STRING"
    if field in {"episode_index", "dedup_status", "duplicate_of_episode_index"}:
        return "INT64"
    if field == "task_names":
        return "STRING[]"
    if field == "is_ego":
        return "bool"
    definition = profile.metadata_fields.get(field)
    if isinstance(definition, Mapping):
        return str(definition["type"])
    raise ConfigurationError(f"OpenSearch query_filter has unknown or protected field {field!r}")


def _typed_value(value: object, kind: str, field: str) -> object:
    valid = {
        "STRING": isinstance(value, str),
        "STRING[]": isinstance(value, list) and all(isinstance(v, str) for v in value),
        "INT64": type(value) is int and -(2**63) <= value < 2**63,
        "DOUBLE": type(value) in (int, float) and math.isfinite(cast(float, value)),
        "bool": type(value) is bool,
    }.get(kind, False)
    if not valid:
        raise ConfigurationError(f"OpenSearch {field} requires {kind}")
    return value


def validate_vector_metadata_fields(raw: Mapping[str, object] | None) -> dict[str, object]:
    """Use the existing typed projection shape for either vector backend."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigurationError("metadata_fields must be a typed projection mapping")
    fields = dict(raw)
    for name, value in fields.items():
        if name != "is_ego" and (
            not isinstance(name, str) or re.fullmatch(r"meta_[a-z][a-z0-9_]*", name) is None
        ):
            raise ConfigurationError("metadata field must be is_ego or meta_<name>")
        if not isinstance(value, Mapping) or set(value) - {
            "type",
            "metadata_key",
            "stage_name",
            "attribute",
            "missing",
        }:
            raise ConfigurationError("metadata projection has unknown fields")
        kind = value.get("type")
        if (
            not isinstance(kind, str)
            or kind not in {"bool", "STRING", "STRING[]", "INT64", "DOUBLE"}
            or (name == "is_ego" and kind != "bool")
        ):
            raise ConfigurationError(f"invalid vector metadata type for {name}")
        metadata, stage, attribute = (
            value.get("metadata_key"),
            value.get("stage_name"),
            value.get("attribute"),
        )
        if not (
            (isinstance(metadata, str) and metadata and stage is None and attribute is None)
            or (
                metadata is None
                and isinstance(stage, str)
                and stage
                and isinstance(attribute, str)
                and attribute
            )
        ):
            raise ConfigurationError(
                "metadata projection requires one metadata or attribute source"
            )
        if "missing" not in value:
            raise ConfigurationError("metadata projection requires an explicit missing value")
        if value.get("missing") is not None:
            _typed_value(value["missing"], str(kind), name)
    return fields


def project_vector_metadata(
    episode: Episode, metadata_fields: Mapping[str, object]
) -> dict[str, object]:
    """Project query-only attributes without changing embedding identity."""
    fields: dict[str, object] = {"task_names": list(episode.ref.task_names), "is_ego": -1}
    for name, raw in metadata_fields.items():
        spec = cast(Mapping[str, object], raw)
        if "metadata_key" in spec:
            value = episode.metadata.get(str(spec["metadata_key"]))
        else:
            value = next(
                (
                    attribute.value
                    for attribute in episode.attributes
                    if attribute.stage_name == spec["stage_name"]
                    and attribute.name == spec["attribute"]
                ),
                None,
            )
        if value is None:
            value = spec.get("missing")
        if value is None and name == "is_ego":
            fields[name] = -1
        elif value is None:
            raise DataInvariantError(f"vector metadata projection is missing: {name}")
        else:
            fields[name] = _typed_value(value, str(spec["type"]), name)
    return fields


def _wire_metadata(fields: Mapping[str, object]) -> dict[str, object]:
    return {
        key: -1
        if key == "duplicate_of_episode_index" and value is None
        else int(value)
        if type(value) is bool
        else value
        for key, value in fields.items()
    }


def _decode_fields(fields: Mapping[str, object]) -> dict[str, object]:
    result = dict(fields)
    if (
        type(result.get("duplicate_of_episode_index")) is int
        and result["duplicate_of_episode_index"] == -1
    ):
        result["duplicate_of_episode_index"] = None
    return result


def _validate_dedup_metadata(fields: Mapping[str, object]) -> None:
    status = fields.get("dedup_status")
    representative = fields.get("duplicate_of_episode_index")
    if type(status) is not int or status not in {0, 1}:
        raise DataInvariantError("dedup_status must be integer 0 or 1")
    if representative is not None and (
        type(representative) is not int or representative < 0 or status != 0
    ):
        raise DataInvariantError("only dropped vectors may have a nonnegative representative")


def compile_query_filter(raw: object, profile: OpenSearchProfile) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, Mapping):
        raise ConfigurationError("query_filter must be a typed condition mapping")
    for logic, separator in (("all", " AND "), ("any", " OR ")):
        if logic in raw:
            children = raw[logic]
            if set(raw) != {logic} or not isinstance(children, list) or not children:
                raise ConfigurationError(f"query_filter.{logic} must be a non-empty list")
            return "(" + separator.join(compile_query_filter(v, profile) for v in children) + ")"
    if set(raw) != {"field", "op", "value"} or not isinstance(raw.get("field"), str):
        raise ConfigurationError("query_filter condition requires field/op/value")
    field, op, value = raw["field"], raw["op"], raw["value"]
    kind = _field_type(field, profile)
    if op in {"in", "not_in", "contains_any"}:
        if not isinstance(value, list) or not value:
            raise ConfigurationError("query_filter set values must be non-empty lists")
        if op == "contains_any" and kind != "STRING[]":
            raise ConfigurationError("contains_any requires STRING[]")
        if kind == "STRING[]" and op != "contains_any":
            raise ConfigurationError("STRING[] only supports contains_any")
        child_op = "ne" if op == "not_in" else "eq"
        scalar_kind = "STRING" if kind == "STRING[]" else kind
        terms = [_comparison(field, child_op, v, scalar_kind) for v in value]
        return "(" + (" AND " if op == "not_in" else " OR ").join(terms) + ")"
    return _comparison(field, op, value, kind)


def _comparison(field: str, op: object, value: object, kind: str) -> str:
    allowed = {"eq": "=", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
    if not isinstance(op, str) or op not in allowed:
        raise ConfigurationError("unsupported OpenSearch filter operation")
    if (
        kind in {"STRING", "bool"}
        and op not in {"eq", "ne"}
        or kind == "STRING[]"
        or kind == "DOUBLE"
        and op in {"eq", "ne"}
    ):
        raise ConfigurationError(f"{kind} does not support {op}")
    normalized = _typed_value(value, kind, field)
    wire = int(cast(bool, normalized)) if kind == "bool" else normalized
    return f"{field}{allowed[op]}{compact_json(wire)}"


class OpenSearchVectorClient:
    """Small REST client. Deployment supplies transport, corpus and immutable source bindings."""

    def __init__(
        self,
        profile: OpenSearchProfile,
        *,
        username: str | None = None,
        password: str | None = None,
        datasets: Mapping[str, Mapping[str, str]],
        control: VectorServiceControl,
        preprocessing_context: Mapping[str, object] | None = None,
        transport: VectorServiceTransport | None = None,
        supports_metadata_updates: bool = True,
        query_workers: int | None = 1,
        query_block_size: int = 16,
        _opener: Callable[..., Any] = urlopen,
        _sleep: Callable[[float], None] = time.sleep,
        _clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.profile, self.datasets = profile, datasets
        self.control = control
        self.preprocessing_context = dict(preprocessing_context or {})
        if transport is None and (username is None or password is None):
            raise ConfigurationError("native OpenSearch transport requires username and password")
        self._authorization = (
            "Basic " + base64.b64encode(f"{username}:{password}".encode()).decode()
            if transport is None
            else None
        )
        if query_workers is not None and (type(query_workers) is not int or query_workers < 1):
            raise ConfigurationError("query_workers must be a positive integer or omitted")
        if type(query_block_size) is not int or query_block_size < 1:
            raise ConfigurationError("query_block_size must be a positive integer")
        self._transport = transport
        self.supports_metadata_updates = supports_metadata_updates
        self.query_workers = query_workers
        self.query_block_size = query_block_size
        self._opener, self._sleep, self._clock = _opener, _sleep, _clock
        self.mutation_guard: Callable[[], None] | None = None
        self.metrics = {
            "fetch_rpc": 0,
            "query_rpc": 0,
            "write_rpc": 0,
            "response_bytes": 0,
            "vector_write_rpc": 0,
            "metadata_write_rpc": 0,
        }

    def _transport_request(self, operation: str, body: object) -> bytes:
        transport = self._transport
        assert transport is not None
        if operation == "fetch":
            params = cast(dict[str, Any], body)
            return transport.fetch(params["ids"])
        if operation == "query":
            params = cast(dict[str, Any], body)
            return transport.query(
                params["vector"],
                filter_expression=params["filter"],
                top_k=params["topK"],
                output_fields=params["outputFields"],
            )
        document = cast(list[dict[str, Any]], body)[0]
        fields = dict(document["fields"])
        if document["cmd"] == "add":
            vector = fields.pop("vector")
            return transport.add(fields, vector)
        assert document["cmd"] == "update_field"
        vector_id = fields.pop("vector_id")
        return transport.update(vector_id, fields)

    def _request(
        self,
        path: str,
        body: object,
        *,
        operation: str,
    ) -> object:
        encoded = compact_json(body).encode("utf-8")
        if operation == "write" and len(encoded) >= 2 * 1024 * 1024:
            raise ConfigurationError("OpenSearch update body exceeds the service 2 MiB limit")
        request = None
        if self._transport is None:
            assert self._authorization is not None
            request = Request(
                self.profile.endpoint.rstrip("/") + path,
                data=encoded,
                headers={
                    "Authorization": self._authorization,
                    "Content-Type": "application/json",
                    "X-Opensearch-Swift-PK-Field": "vector_id",
                },
                method="POST",
            )
        if operation == "write":
            self._assert_mutation_allowed()
        for attempt in range(self.profile.max_retries + 1):
            if operation == "query" and self._transport is None:
                self.control.acquire_query()
            self.metrics[operation + "_rpc"] += 1
            if operation == "write":
                command = cast(list[dict[str, object]], body)[0]["cmd"]
                self.metrics["vector_write_rpc" if command == "add" else "metadata_write_rpc"] += 1
            try:
                if request is None:
                    data = self._transport_request(operation, body)
                else:
                    with self._opener(request, timeout=self.profile.timeout) as response:
                        data = response.read()
                        status = int(getattr(response, "status", 200))
                        if operation == "write" and status in _REJECTED_WRITE_HTTP_CODES:
                            raise RejectedWriteError(
                                f"OpenSearch update rejected with HTTP {status}"
                            )
                        if status != 200:
                            raise RuntimeError("OpenSearch returned a non-200 response")
            except RejectedVectorWriteError as error:
                if operation != "write":
                    raise
                raise RejectedWriteError("OpenSearch transport rejected write") from error
            except (HTTPError, URLError, TimeoutError, RetryableVectorReadError) as error:
                if operation == "write" and (
                    isinstance(error, HTTPError)
                    and error.code in _REJECTED_WRITE_HTTP_CODES
                    or isinstance(error, URLError)
                    and isinstance(error.reason, (socket.gaierror, ConnectionRefusedError))
                ):
                    raise RejectedWriteError("OpenSearch write was not accepted") from error
                # An ambiguous add must be reconciled by readback, never blindly retried.
                retryable = operation != "write" and (
                    not isinstance(error, HTTPError) or error.code == 429 or error.code >= 500
                )
                if not retryable or attempt == self.profile.max_retries:
                    raise RuntimeError(f"OpenSearch {operation} request failed") from error
                context = current_correlation_context()
                logging.getLogger(__name__).warning(
                    "Vector read retry run_id=%s stage=%s task_id=%s operation=%s "
                    "attempt=%d max_retries=%d error_type=%s",
                    context.run_id if context is not None else None,
                    context.stage_name if context is not None else None,
                    context.task_id if context is not None else None,
                    operation,
                    attempt + 1,
                    self.profile.max_retries,
                    type(error).__name__,
                )
                self._sleep(min(2.0**attempt, self.profile.timeout))
                continue
            self.metrics["response_bytes"] += len(data)
            if operation == "write":
                if data.strip() not in {b"", b"OK"}:
                    try:
                        rejection = json.loads(data)
                    except (ValueError, UnicodeDecodeError):
                        rejection = None
                    if (
                        isinstance(rejection, list)
                        and len(rejection) == 1
                        and isinstance(rejection[0], dict)
                        and type(rejection[0].get("code")) is int
                        and rejection[0]["code"] != 0
                    ):
                        raise RejectedWriteError(
                            "OpenSearch update acknowledgement rejected the document"
                        )
                    raise RuntimeError(
                        "OpenSearch update did not return an empty success acknowledgement"
                    )
                return None
            try:
                result = json.loads(data)
            except (ValueError, UnicodeDecodeError) as error:
                raise RuntimeError("OpenSearch returned invalid JSON") from error
            if (
                not isinstance(result, dict)
                or result.get("errorCode") not in (None, 0)
                or result.get("errorMsg")
            ):
                raise RuntimeError("OpenSearch returned a service error")
            items = result.get("result")
            if (
                not isinstance(items, list)
                or type(result.get("totalCount")) is not int
                or result["totalCount"] != len(items)
            ):
                raise RuntimeError("OpenSearch returned an incomplete result envelope")
            return items
        raise AssertionError("unreachable")

    def dataset(self, episode: Episode) -> Mapping[str, str]:
        result = self.datasets.get(episode.source_ref.dataset_uri)
        if result is None:
            raise ConfigurationError("OpenSearch source is not bound to the frozen Task plan")
        return result

    def fetch(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        result = self._request(
            "/vector-service/fetch",
            {"tableName": self.profile.table_name, "ids": list(ids)},
            operation="fetch",
        )
        documents: dict[str, dict[str, Any]] = {}
        for item in cast(list[Any], result):
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or item["id"] not in ids
                or item["id"] in documents
                or not isinstance(item.get("fields"), dict)
            ):
                raise DataInvariantError(
                    "OpenSearch fetch returned an unexpected/duplicate document"
                )
            documents[item["id"]] = {**item, "fields": _decode_fields(item["fields"])}
        return documents

    def validate_document(
        self, doc: Mapping[str, Any], expected: Mapping[str, object], digest: str | None = None
    ) -> list[float]:
        fields = doc.get("fields")
        if not isinstance(fields, dict) or any(fields.get(k) != v for k, v in expected.items()):
            raise DataInvariantError(
                "OpenSearch document identity conflicts with its frozen vector reference"
            )
        if (
            doc.get("id") != vector_identity(fields)
            or fields.get("schema_version") != 2
            or fields.get("dimension") != self.profile.dimension
        ):
            raise DataInvariantError("OpenSearch vector identity/schema/dimension mismatch")
        if self.supports_metadata_updates:
            _validate_dedup_metadata(fields)
        vector = doc.get("vector")
        if not isinstance(vector, list):
            raise DataInvariantError("OpenSearch fetch did not return a vector")
        stored_digest = _validated_digest(fields.get("vector_digest"))
        if digest is not None and stored_digest != _validated_digest(digest):
            raise DataInvariantError("OpenSearch vector digest conflict")
        return _normalize_readback_vector(
            vector, self.profile.dimension, self.profile.readback_component_abs_error
        )

    def wait_for_documents(self, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Read committed producer references, polling only keys not visible yet."""
        documents: dict[str, dict[str, Any]] = {}
        pending = list(dict.fromkeys(ids))
        deadline = self._clock() + self.profile.visibility_timeout
        while pending:
            documents.update(self.fetch(pending))
            pending = [key for key in pending if key not in documents]
            if not pending:
                break
            if self._clock() >= deadline:
                raise TimeoutError(
                    f"OpenSearch committed vectors are not readable: missing_count={len(pending)}"
                )
            self._sleep(self.profile.visibility_poll_seconds)
        return documents

    def query(
        self,
        vector: Sequence[float],
        *,
        filter_expression: str,
        top_k: int,
        output_fields: Sequence[str] = _OUTPUT_FIELDS,
    ) -> list[dict[str, Any]]:
        result = self._request(
            "/vector-service/query",
            {
                "tableName": self.profile.table_name,
                "vector": list(vector),
                "topK": top_k,
                "includeVector": False,
                "outputFields": list(output_fields),
                "order": "DESC",
                "searchParams": self.profile.search_params,
                "filter": filter_expression,
            },
            operation="query",
        )
        if len(cast(list[Any], result)) > top_k:
            raise DataInvariantError("OpenSearch returned more candidates than requested")
        return [
            {**item, "fields": _decode_fields(item["fields"])}
            if isinstance(item, dict) and isinstance(item.get("fields"), dict)
            else item
            for item in cast(list[dict[str, Any]], result)
        ]

    def query_exhausted(self, filter_expression: str, *, returned: int, limit: int) -> bool:
        if returned >= limit:
            return False
        if self._transport is None or self.supports_metadata_updates:
            return True
        for attempt in range(self.profile.max_retries + 1):
            self.metrics["count_rpc"] = self.metrics.get("count_rpc", 0) + 1
            try:
                count = self._transport.count(filter_expression)
            except RetryableVectorReadError:
                if attempt == self.profile.max_retries:
                    raise
                self._sleep(min(2.0**attempt, self.profile.timeout))
                continue
            if type(count) is not int or count < 0:
                raise DataInvariantError("vector transport returned an invalid scalar count")
            return count == returned
        raise AssertionError("unreachable")

    def _assert_mutation_allowed(self) -> None:
        if self.mutation_guard is not None:
            self.mutation_guard()

    def write(self, fields: Mapping[str, object], vector: Sequence[float]) -> dict[str, Any]:
        """Return the acknowledged submission; reconcile only uncertain writes by key."""
        vector_digest(vector, self.profile.dimension)
        if fields.get("schema_version") != 2 or fields.get("vector_id") != vector_identity(fields):
            raise DataInvariantError("OpenSearch requires the V2 vector schema")
        _validate_dedup_metadata(fields)
        _validated_digest(fields.get("vector_digest"))
        vector_id = str(fields["vector_id"])
        expected = {
            key: fields[key]
            for key in (
                "schema_version",
                "video_uri",
                "dataset_path",
                "episode_index",
                "algorithm_id",
                "feature_key",
                "model_id",
                "model_revision",
                "dimension",
            )
        }
        error: RuntimeError | None = None
        for attempt in range(self.profile.max_retries + 1):
            try:
                self._request(
                    f"/update/{self.profile.instance_id}_{self.profile.table_name}/actions/bulk",
                    [{"cmd": "add", "fields": dict(_wire_metadata(fields), vector=list(vector))}],
                    operation="write",
                )
            except RejectedWriteError as failure:
                if isinstance(failure.__cause__, HTTPError) and failure.__cause__.code in {
                    401,
                    403,
                }:
                    raise
                error = failure
            except RuntimeError as failure:
                error = failure
            else:
                return {"id": vector_id, "fields": dict(fields), "vector": list(vector)}
            deadline = self._clock() + self.profile.visibility_timeout
            while True:
                doc = self.fetch([vector_id]).get(vector_id)
                if doc is not None:
                    self.validate_document(doc, expected)
                    return doc
                if self._clock() >= deadline:
                    break
                self._sleep(self.profile.visibility_poll_seconds)
            if attempt < self.profile.max_retries:
                self._sleep(min(2.0**attempt, self.profile.timeout))
        if isinstance(error, RejectedWriteError):
            raise error
        raise RuntimeError(f"OpenSearch write is not readable: {vector_id}") from error

    def update_metadata(self, vector_id: str, updates: Mapping[str, object]) -> None:
        """Idempotently update scalar metadata without retransmitting a vector."""
        allowed = {
            "task_names",
            "is_ego",
            "dedup_status",
            "duplicate_of_episode_index",
        }
        allowed.update(self.profile.metadata_fields)
        if not updates or not set(updates) <= allowed:
            raise ConfigurationError("OpenSearch metadata update has protected or unknown fields")
        existing = self.fetch([vector_id]).get(vector_id)
        if existing is None:
            raise DataInvariantError("cannot update missing OpenSearch vector metadata")
        self.validate_document(existing, {})
        for key, value in updates.items():
            if key == "duplicate_of_episode_index" and value is None:
                continue
            if key == "is_ego":
                if type(value) not in (int, bool) or value not in {-1, 0, 1}:
                    raise ConfigurationError("is_ego metadata must be -1, 0 or 1")
            else:
                _typed_value(value, _field_type(key, self.profile), key)
        _validate_dedup_metadata({**existing["fields"], **updates})
        self._request(
            f"/update/{self.profile.instance_id}_{self.profile.table_name}/actions/bulk",
            [
                {
                    "cmd": "update_field",
                    "fields": {"vector_id": vector_id, **_wire_metadata(updates)},
                }
            ],
            operation="write",
        )

    def confirm_metadata(
        self, vector_id: str, expected: Mapping[str, object], updates: Mapping[str, object]
    ) -> dict[str, Any]:
        """Confirm published metadata by key, without a separate ANN self-query."""
        deadline = self._clock() + self.profile.visibility_timeout
        while True:
            doc = self.fetch([vector_id]).get(vector_id)
            if doc is not None:
                self.validate_document(doc, expected)
                if all(doc["fields"].get(key) == value for key, value in updates.items()):
                    return doc
            if self._clock() >= deadline:
                raise TimeoutError(f"OpenSearch metadata is not readable: {vector_id}")
            self._sleep(self.profile.visibility_poll_seconds)

    def project_metadata(self, episode: Episode) -> dict[str, object]:
        projected = project_vector_metadata(episode, self.profile.metadata_fields)
        if self.supports_metadata_updates:
            return projected
        return {key: projected[key] for key in self.profile.metadata_fields}


OpenSearchClientFactory = Callable[[], OpenSearchVectorClient]


@component(
    name="opensearch_embedding_similarity",
    kind=ComponentKind.OPERATOR,
    inject=("opensearch_client_factory",),
)
class OpenSearchEmbeddingSimilarityOperator(Operator):
    """Persist TopK evidence and optionally filter against finalized Global references."""

    GOVERNANCE_OUTPUTS = PipelineOutputs(
        attributes=tuple(
            PipelineOutputDeclaration(
                key=name, physical_name=name, physical_type=kind, catalog_visible=True
            )
            for name, kind in (
                ("topk_json", GovernanceOutputType.STRING),
                ("topk_count", GovernanceOutputType.INT64),
                ("storage_truncated", GovernanceOutputType.BOOL),
            )
        ),
        scores=(
            PipelineOutputDeclaration(
                key="max_similarity", physical_name="max_similarity", catalog_visible=True
            ),
        ),
    )

    @staticmethod
    def indexed_pipeline_reader(
        *, parameters: Mapping[str, Any], recipe: GovernSpec, index: int
    ) -> type:
        """Resolve the required Reader after validating the producer address and pass boundaries."""
        from recipe.govern.stages.readers import LeRobotReader

        prefix = f"{recipe.module_address}/" if recipe.module_address is not None else ""
        producer = None
        for position, entry in enumerate(recipe.pipeline[:index]):
            if (
                isinstance(entry, ComponentSpec)
                and entry.type == "video_embedding"
                and entry.parameters.get("output_mode") == "opensearch"
            ):
                address = f"pipeline.{position}.{entry.type}"
                if parameters["feature_from"] in (address, prefix + address):
                    producer = position
                    break
        if producer is None:
            raise ConfigurationError(
                "OpenSearch feature_from must reference a preceding "
                "video_embedding with output_mode opensearch"
            )
        boundaries = [
            i for i, entry in enumerate(recipe.pipeline) if isinstance(entry, ConvergeSpec)
        ]
        if parameters["scope"] == "dataset" and (
            len(boundaries) != 1 or not producer < boundaries[0] < index
        ):
            raise ConfigurationError(
                "Dataset similarity requires Pass 1 features and a Pass 2 query"
            )
        if parameters["scope"] == "global" and any(boundary < index for boundary in boundaries):
            raise ConfigurationError("Global similarity must execute in the first pass")
        return LeRobotReader

    @staticmethod
    def validate_governance_outputs(
        *, parameters: Mapping[str, object], outputs: PipelineOutputs
    ) -> None:
        if not any(
            item.key == "topk_json" and item.physical_type is GovernanceOutputType.STRING
            for item in outputs.attributes
        ):
            raise ValueError(
                "OpenSearch similarity outputs must retain the topk_json attribute with type string"
            )

    @staticmethod
    def default_governance_outputs(parameters: Mapping[str, object]) -> PipelineOutputs:
        scope = parameters.get("scope")
        if scope not in {"global", "dataset"}:
            raise ConfigurationError("scope must be global or dataset")
        defaults = OpenSearchEmbeddingSimilarityOperator.GOVERNANCE_OUTPUTS
        return PipelineOutputs(
            attributes=tuple(
                replace(item, physical_name=f"{scope}_{item.physical_name}")
                for item in defaults.attributes
            ),
            scores=tuple(
                replace(item, physical_name=f"{scope}_{item.physical_name}")
                for item in defaults.scores
            ),
        )

    @staticmethod
    def validate_configuration(
        *,
        scope: str,
        feature_from: str,
        top_k: int,
        max_topk_bytes: int | None = None,
        query_filter: object = None,
        similarity_threshold: float | None = None,
        opensearch_client_factory: OpenSearchClientFactory | None = None,
    ) -> None:
        if scope not in {"global", "dataset"}:
            raise ConfigurationError("scope must be global or dataset")
        if not isinstance(feature_from, str) or not feature_from.strip():
            raise ConfigurationError("feature_from must explicitly name its producer Stage")
        if similarity_threshold is not None and (
            scope != "global"
            or type(similarity_threshold) not in (int, float)
            or not math.isfinite(similarity_threshold)
            or not -1 <= similarity_threshold <= 1
        ):
            raise ConfigurationError(
                "similarity_threshold must be finite in [-1, 1] and is Global only"
            )
        for name, value in (("top_k", top_k), ("max_topk_bytes", max_topk_bytes)):
            if value is None and name == "max_topk_bytes":
                continue
            if type(value) is not int or value <= 0:
                raise ConfigurationError(f"{name} must be a positive integer")
        if opensearch_client_factory is not None and not callable(opensearch_client_factory):
            raise ConfigurationError("OpenSearch similarity requires a Deployment client binding")
        profile = getattr(opensearch_client_factory, "profile", None)
        if isinstance(profile, OpenSearchProfile):
            expression = compile_query_filter(query_filter, profile)
            if profile.transport is not None:
                load_vector_transport(profile).validate_filter(profile, expression)
            if top_k > profile.max_candidates:
                raise ConfigurationError("top_k exceeds opensearch.max_candidates")

    def __init__(
        self,
        *,
        scope: str,
        feature_from: str,
        top_k: int,
        max_topk_bytes: int | None = None,
        query_filter: object = None,
        similarity_threshold: float | None = None,
        opensearch_client_factory: OpenSearchClientFactory | None = None,
    ) -> None:
        self.validate_configuration(
            scope=scope,
            feature_from=feature_from,
            top_k=top_k,
            max_topk_bytes=max_topk_bytes,
            query_filter=query_filter,
            similarity_threshold=similarity_threshold,
            opensearch_client_factory=opensearch_client_factory,
        )
        if opensearch_client_factory is None:
            raise ConfigurationError("OpenSearch similarity requires a Deployment client binding")
        super().__init__(
            name="opensearch_embedding_similarity",
            properties=OperatorProperties(
                deterministic=False,
                idempotent=False,
                has_side_effects=False,
                allows_retry=False,
            ),
            resources=StageResources(cpus=1),
        )
        self.scope, self.feature_from, self.top_k = scope, feature_from, top_k
        self.implementation_revision = "2" if scope == "dataset" else None
        self.max_topk_bytes, self.query_filter = max_topk_bytes, query_filter
        self.similarity_threshold = similarity_threshold
        self.opensearch_client_factory = opensearch_client_factory
        self._client: OpenSearchVectorClient | None = None

    def bind_pipeline_inputs(self, inputs: Mapping[str, object]) -> None:
        self.feature_from = cast(Operator, inputs[self.feature_from]).name

    def setup(self) -> None:
        assert self.opensearch_client_factory is not None
        self._client = self.opensearch_client_factory()
        compile_query_filter(self.query_filter, self._client.profile)

    def process_episode(self, episode: Episode) -> None:
        client = self._client
        if client is None:
            raise RuntimeError("OpenSearch similarity setup() must run before processing")
        try:
            self._process(episode, client)
        except Exception as error:
            store_operator_result(
                episode,
                self.name,
                {
                    "result_schema_version": 1,
                    "success": False,
                    "status": "incomplete"
                    if isinstance(error, IncompleteRetrievalError)
                    else "failed",
                    "scope": self.scope,
                    "error_message": str(error),
                },
            )
            raise

    def pass1_result_validators(self) -> dict[str, Callable[[Episode, object], object]]:
        return {self.feature_from: self._validated_input} if self.scope == "dataset" else {}

    @staticmethod
    def _validated_input(episode: Episode, producer: object) -> tuple[str, list[dict[str, Any]]]:
        if (
            not isinstance(producer, dict)
            or producer.get("success") is not True
            or producer.get("output_mode") != "opensearch"
            or type(producer.get("result_schema_version")) is not int
            or producer.get("result_schema_version") not in {2, 3}
        ):
            raise DataInvariantError("similarity requires a successful V2/V3 OpenSearch embedding")
        streams = producer.get("streams")
        if (
            not isinstance(streams, list)
            or not streams
            or any(
                not isinstance(item, dict) or item.get("success") is not True for item in streams
            )
        ):
            raise DataInvariantError("OpenSearch feature coverage is incomplete")
        algorithm = producer.get("algorithm_id")
        if not isinstance(algorithm, str) or not algorithm:
            raise DataInvariantError("OpenSearch algorithm identity is missing")
        dataset_path = episode.source_ref.dataset_uri
        episode_index = int(episode.source_ref.episode_key)
        ids = [item.get("vector_id") for item in streams]
        if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
            raise DataInvariantError("invalid or duplicate OpenSearch vector references")
        for stream in streams:
            vector_id = stream["vector_id"]
            ref = stream.get("vector_ref")
            if (
                not isinstance(ref, dict)
                or ref.get("backend") != "opensearch"
                or not isinstance(ref.get("binding_id"), str)
                or not isinstance(ref.get("service_generation"), str)
                or ref.get("algorithm_id") != algorithm
                or ref.get("vector_id") != vector_id
                or ref.get("dataset_path") != dataset_path
                or ref.get("episode_index") != episode_index
                or not isinstance(stream.get("stream"), str)
                or ref.get("feature_key") != stream["stream"]
                or vector_identity(ref) != vector_id
                or (producer["result_schema_version"] == 2 and stream.get("queryable") is not True)
            ):
                raise DataInvariantError(
                    "OpenSearch vector reference binding/visibility is invalid"
                )
        return algorithm, streams

    def _process(self, episode: Episode, client: OpenSearchVectorClient) -> None:
        producer = episode.metadata.get("operator_results", {}).get(self.feature_from)
        algorithm, streams = self._validated_input(episode, producer)
        dataset_path = episode.source_ref.dataset_uri
        episode_index = int(episode.source_ref.episode_key)
        client.dataset(episode)
        scope_ref = (
            {"dataset_path": dataset_path} if self.scope == "dataset" else {"dedup_status": 1}
        )
        scope_filter = (
            f"dataset_path={compact_json(dataset_path)} AND episode_index!={episode_index}"
            if self.scope == "dataset"
            else f"dedup_status=1 AND dataset_path!={compact_json(dataset_path)}"
        )
        excluded_datasets = set(client.datasets) | {dataset_path}
        if self.scope == "global" and not client.supports_metadata_updates:
            scope_ref = {"reference": "other_datasets_outside_run"}
            scope_filter = " AND ".join(
                f"dataset_path!={compact_json(path)}" for path in sorted(excluded_datasets)
            )
        rule = identity_digest(
            {
                "scope": self.scope,
                "query_filter": self.query_filter,
                "top_k": self.top_k,
                "max_topk_bytes": self.max_topk_bytes,
                "search_params": client.profile.search_params,
                "result_schema_version": 2,
                **({"candidate_scope": "dataset_algorithm"} if self.scope == "dataset" else {}),
                **(
                    {"similarity_threshold": self.similarity_threshold}
                    if self.similarity_threshold is not None
                    else {}
                ),
            }
        )
        documents = client.wait_for_documents([stream["vector_id"] for stream in streams])
        matches: dict[tuple[str, int], dict[str, Any]] = {}
        user_filter = compile_query_filter(self.query_filter, client.profile)
        for stream in streams:
            vector_id = stream["vector_id"]
            ref = stream["vector_ref"]
            if (
                ref["binding_id"] != client.profile.binding_id
                or ref["service_generation"] != client.profile.service_generation
                or vector_id not in documents
            ):
                raise DataInvariantError(
                    "OpenSearch vector reference binding/visibility is invalid"
                )
            expected = {
                key: ref[key]
                for key in (
                    "video_uri",
                    "algorithm_id",
                    "dataset_path",
                    "episode_index",
                    "feature_key",
                )
            }
            vector = client.validate_document(
                documents[vector_id], expected, stream.get("vector_digest")
            )
            common = f"algorithm_id={compact_json(algorithm)}"
            if self.scope == "global":
                common += f" AND feature_key={compact_json(stream['stream'])}"
            expression = f"({common}) AND ({scope_filter})" + (
                f" AND ({user_filter})" if user_filter else ""
            )
            limit = self.top_k
            while True:
                hits = client.query(vector, filter_expression=expression, top_k=limit)
                local: dict[tuple[str, int], dict[str, Any]] = {}
                for hit in hits:
                    fields, score = hit.get("fields"), hit.get("score")
                    if (
                        not isinstance(fields, dict)
                        or isinstance(score, bool)
                        or not isinstance(score, (int, float))
                        or not math.isfinite(score)
                        or not -1.00001 <= score <= 1.00001
                    ):
                        raise DataInvariantError("OpenSearch returned invalid cosine candidate")
                    if (
                        fields.get("schema_version") != 2
                        or fields.get("dimension") != client.profile.dimension
                        or fields.get("algorithm_id") != algorithm
                        or (
                            self.scope == "global" and fields.get("feature_key") != stream["stream"]
                        )
                        or not isinstance(fields.get("feature_key"), str)
                        or not fields["feature_key"]
                        or type(fields.get("episode_index")) is not int
                        or fields["episode_index"] < 0
                        or not isinstance(fields.get("dataset_path"), str)
                        or not fields["dataset_path"]
                        or hit.get("id") != vector_identity(fields)
                    ):
                        raise DataInvariantError(
                            "OpenSearch candidate violates required identity filter"
                        )
                    if client.supports_metadata_updates:
                        _validate_dedup_metadata(fields)
                    if self.scope == "dataset" and (
                        fields["dataset_path"] != dataset_path
                        or fields["episode_index"] == episode_index
                    ):
                        raise DataInvariantError(
                            "OpenSearch candidate is outside the frozen Dataset"
                        )
                    if self.scope == "global" and (
                        fields["dataset_path"] == dataset_path
                        or (
                            fields["dedup_status"] != 1
                            if client.supports_metadata_updates
                            else fields["dataset_path"] in excluded_datasets
                        )
                    ):
                        raise DataInvariantError(
                            "OpenSearch candidate is outside the final Global reference"
                        )
                    key = (fields["dataset_path"], fields["episode_index"])
                    match = {
                        "dataset_path": key[0],
                        "episode_index": key[1],
                        "vector_id": hit["id"],
                        "feature_key": fields["feature_key"],
                        "similarity": float(score),
                    }
                    if key not in local or _match_order(match) < _match_order(local[key]):
                        local[key] = match
                if len(local) >= self.top_k or client.query_exhausted(
                    expression, returned=len(hits), limit=limit
                ):
                    for key, match in local.items():
                        if key not in matches or _match_order(match) < _match_order(matches[key]):
                            matches[key] = match
                    break
                if limit == client.profile.max_candidates:
                    raise IncompleteRetrievalError(
                        "OpenSearch unique-Episode candidate budget exhausted; retrieval incomplete"
                    )
                limit = min(client.profile.max_candidates, limit * 2)
        ordered = sorted(matches.values(), key=_match_order)[: self.top_k]
        header = {
            "result_schema_version": 2,
            "scope": self.scope,
            "scope_ref": scope_ref,
            "algorithm_id": algorithm,
            "rule_digest": rule,
            "metric": "cosine",
            "requested_k": self.top_k,
            "returned_k": len(ordered),
        }
        payload, stored = bounded_topk(header, ordered, self.max_topk_bytes)
        selected = getattr(self, "_selected_governance_outputs", None)
        for name, value in (
            ("topk_json", payload),
            ("topk_count", stored),
            ("storage_truncated", stored < len(ordered)),
        ):
            if selected is None or ("attributes", name) in selected:
                episode.record_attribute(name, value, stage_name=self.name)
        if ordered and (selected is None or ("scores", "max_similarity") in selected):
            episode.record_score("max_similarity", ordered[0]["similarity"], stage_name=self.name)
        store_operator_result(
            episode,
            self.name,
            {
                **header,
                "success": True,
                "status": "completed",
                "error_message": "",
                "stored_k": stored,
                "storage_truncated": stored < len(ordered),
                "coverage": "approximate",
                "topk_attribute": {"stage_name": self.name, "name": "topk_json"},
            },
        )
        if (
            self.similarity_threshold is not None
            and ordered
            and ordered[0]["similarity"] >= self.similarity_threshold
        ):
            episode.mark_filtered(self.name, "similar_to_global_reference")
        else:
            episode.record_passed(self.name, f"returned_k={len(ordered)}; stored_k={stored}")


def _match_order(match: Mapping[str, Any]) -> tuple[float, str, int, str]:
    return (
        -float(match["similarity"]),
        str(match["dataset_path"]),
        int(match["episode_index"]),
        str(match["vector_id"]),
    )


def bounded_topk(
    header: Mapping[str, object], matches: Sequence[Mapping[str, object]], max_bytes: int | None
) -> tuple[str, int]:
    def encode(count: int) -> str:
        return compact_json(
            {
                **header,
                "stored_k": count,
                "storage_truncated": count < len(matches),
                "matches": list(matches[:count]),
            }
        )

    complete = encode(len(matches))
    if max_bytes is None or len(complete.encode("utf-8")) <= max_bytes:
        return complete, len(matches)
    minimum = 1 if matches else 0
    if len(encode(minimum).encode("utf-8")) > max_bytes:
        raise DataInvariantError(
            "max_topk_bytes cannot hold the result header and minimum valid match"
        )
    low, high = minimum, len(matches) - 1
    while low < high:
        middle = (low + high + 1) // 2
        if len(encode(middle).encode("utf-8")) <= max_bytes:
            low = middle
        else:
            high = middle - 1
    return encode(low), low
