"""Annotation materialization and publication failure categories."""

from recipe.common.core.errors import CuratorError, DataInvariantError
from recipe.common.storage import ArtifactRef


class AnnotationSchemaError(DataInvariantError):
    """Raised when annotation rows or files violate the frozen schema."""


class AnnotationVerificationError(CuratorError):
    """Raised when a selected annotation publication is missing or inconsistent."""


class AnnotationPublicationError(CuratorError):
    """Raised with per-format state when dual-format publication is incomplete."""

    def __init__(
        self,
        message: str,
        *,
        failed_format: str,
        parquet_ref: ArtifactRef | None = None,
        jsonl_ref: ArtifactRef | None = None,
    ) -> None:
        if failed_format not in {"parquet", "jsonl"}:
            raise ValueError("failed_format must be 'parquet' or 'jsonl'")
        self.failed_format = failed_format
        self.parquet_ref = parquet_ref
        self.jsonl_ref = jsonl_ref
        super().__init__(message)

    @property
    def parquet_status(self) -> str:
        if self.parquet_ref is not None:
            return "published"
        return "failed" if self.failed_format == "parquet" else "not_attempted"

    @property
    def jsonl_status(self) -> str:
        if self.jsonl_ref is not None:
            return "published"
        return "failed" if self.failed_format == "jsonl" else "not_attempted"
