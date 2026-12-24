"""Checkpoint records, run identity, and artifact validation contracts."""

from recipe.common.checkpoint._paths import (
    checkpoint_database_path,
    checkpoint_result_spool_directory,
)
from recipe.common.checkpoint.artifacts import FileArtifact
from recipe.common.checkpoint.errors import (
    CheckpointBatchLimitError,
    CheckpointCommitConflictError,
    CheckpointMapFullError,
    CheckpointRestorePayloadConflictError,
)
from recipe.common.checkpoint.records import (
    COMPLETION_RECORD_MAX_BYTES,
    COMPLETION_RECORD_SCHEMA_VERSION,
    RESTORE_PAYLOAD_SCHEMA_VERSION,
    CommittedArtifact,
    CompletionCommit,
    CompletionIdentity,
    CompletionLookup,
    CompletionRecord,
    canonical_json_digest,
    decode_completion_record,
    encode_completion_record,
)
from recipe.govern.checkpoint.result_spool_v2 import ResultReceipt, ResultSpoolV2
from recipe.govern.checkpoint.run import (
    RUN_CHECKPOINT_SCHEMA_VERSION,
    RunCheckpointRecord,
    compute_dataset_source_fingerprint,
    compute_source_fingerprint,
    compute_task_source_fingerprint,
    create_run_checkpoint,
    finalize_run_checkpoint,
    load_run_checkpoint,
    mark_run_checkpoint_incomplete,
    validate_run_checkpoint,
    validate_run_plan,
)

__all__ = [
    "COMPLETION_RECORD_MAX_BYTES",
    "COMPLETION_RECORD_SCHEMA_VERSION",
    "RESTORE_PAYLOAD_SCHEMA_VERSION",
    "RUN_CHECKPOINT_SCHEMA_VERSION",
    "CheckpointBatchLimitError",
    "CheckpointCommitConflictError",
    "CheckpointMapFullError",
    "CheckpointRestorePayloadConflictError",
    "CommittedArtifact",
    "CompletionCommit",
    "CompletionIdentity",
    "CompletionLookup",
    "CompletionRecord",
    "FileArtifact",
    "RunCheckpointRecord",
    "ResultReceipt",
    "ResultSpoolV2",
    "canonical_json_digest",
    "checkpoint_database_path",
    "checkpoint_result_spool_directory",
    "compute_dataset_source_fingerprint",
    "compute_source_fingerprint",
    "compute_task_source_fingerprint",
    "create_run_checkpoint",
    "decode_completion_record",
    "encode_completion_record",
    "finalize_run_checkpoint",
    "load_run_checkpoint",
    "mark_run_checkpoint_incomplete",
    "validate_run_checkpoint",
    "validate_run_plan",
]
