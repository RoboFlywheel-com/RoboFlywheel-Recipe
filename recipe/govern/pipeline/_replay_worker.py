"""Read-only checkpoint decoding in a private, persistent interpreter."""

from __future__ import annotations

import json
import sys
import time
from typing import Any


def main() -> None:
    import pyarrow
    from ray import cloudpickle

    from recipe.common.core.errors import DataInvariantError
    from recipe.govern.checkpoint.result_shards import (
        ResultShardDescriptor,
        ResultShardFiles,
        TaskReplayError,
    )
    from recipe.govern.governance.replay_records import ReplayEncodingSpec, prepare_task_replay
    from recipe.govern.pipeline.result_processing import ResultMemoryEstimator

    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    estimator = ResultMemoryEstimator()
    files = None
    files_identity = None
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or set(request) not in (
                {
                    "checkpoint_path",
                    "descriptor",
                    "task_id",
                    "budget_bytes",
                },
                {"checkpoint_path", "descriptor", "task_id", "budget_bytes", "encoding_spec"},
            ):
                raise ValueError("invalid replay worker request")
            descriptor = ResultShardDescriptor.from_dict(request["descriptor"])
            started = time.monotonic()
            identity = (request["checkpoint_path"], descriptor.run_id)
            if files_identity != identity:
                files = ResultShardFiles(request["checkpoint_path"], run_id=descriptor.run_id)
                files_identity = identity
            assert files is not None
            # Identity metadata uses at most 1 MiB, and at most 1/64 of this
            # decoder's byte allowance. This does not constrain Worker concurrency.
            files.set_validation_cache_limit(min(1024**2, request["budget_bytes"] // 64) // 512)
            try:
                results = tuple(files.iter_results(descriptor, task_id=request["task_id"]))
                if len(results) != 1:
                    raise DataInvariantError("committed shard lacks planned Task result")
            except (DataInvariantError, ValueError, TypeError, KeyError, UnicodeError) as error:
                raise TaskReplayError(request["task_id"], str(error)) from error
            result = results[0]
            measurement = estimator.measure(result)
            try:
                prepared = (
                    None
                    if "encoding_spec" not in request
                    else prepare_task_replay(
                        result, ReplayEncodingSpec.from_dict(request["encoding_spec"])
                    )
                )
            except (DataInvariantError, ValueError, TypeError, KeyError, UnicodeError) as error:
                raise TaskReplayError(request["task_id"], str(error)) from error
            extra = estimator.measure(prepared) if prepared is not None else None
            payload = cloudpickle.dumps(result if prepared is None else prepared)
            response: dict[str, Any] = {
                "status": "ok",
                "task_id": result.task_id,
                "rows": len(result.rows),
                "raw_bytes": measurement.raw_bytes + (extra.raw_bytes if extra is not None else 0),
                "encoded_hint_bytes": max(
                    measurement.encoded_hint_bytes,
                    extra.encoded_hint_bytes if extra is not None else 0,
                ),
                "payload_bytes": len(payload),
                "decode_seconds": time.monotonic() - started,
            }
            if prepared is not None:
                response["serial_required_bytes"] = (
                    measurement.raw_bytes + 3 * measurement.encoded_hint_bytes
                )
            required = (
                2 * response["raw_bytes"] + 3 * response["encoded_hint_bytes"] + 2 * len(payload)
            )
            if required > request["budget_bytes"]:
                response = {
                    "status": "capacity",
                    "task_id": result.task_id,
                    "required_bytes": required,
                    "serial_required_bytes": measurement.raw_bytes
                    + 3 * measurement.encoded_hint_bytes,
                    "decode_seconds": time.monotonic() - started,
                }
                sys.stdout.buffer.write(json.dumps(response).encode() + b"\n")
                sys.stdout.buffer.flush()
                del result, results, payload, prepared, extra
                continue
            sys.stdout.buffer.write(json.dumps(response).encode() + b"\n")
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
            del result, results, payload, prepared, extra
        except Exception as error:
            response = {
                "status": "error",
                "error_type": type(error).__name__,
                "message": str(error.args[1] if isinstance(error, TaskReplayError) else error)[
                    :1000
                ],
            }
            sys.stdout.buffer.write(json.dumps(response).encode() + b"\n")
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
