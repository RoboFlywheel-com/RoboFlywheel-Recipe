"""Bounded read-only replay processes; mutable Run state stays with the owner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BufferedWriter
from pathlib import Path
from typing import Any, cast

from recipe.common.core.layout import import_root
from recipe.govern.checkpoint.result_shards import ResultShardDescriptor, TaskReplayError
from recipe.govern.governance.replay_records import PreparedTaskReplay, ReplayEncodingSpec
from recipe.govern.stages.writers.governance import GovernanceTaskResult


@dataclass
class DecodedReplay:
    result: GovernanceTaskResult | PreparedTaskReplay | None
    required_bytes: int
    decode_seconds: float
    serial_required_bytes: int


class ReplayDecoder:
    """Decode admitted Tasks, sharing the owner's processing reservations."""

    workspace_factor = 2

    def __init__(self, checkpoint_path: Path, *, budget_bytes: int, max_workers: int) -> None:
        if type(max_workers) is not int or max_workers <= 0:
            raise ValueError("replay max_workers must be a positive integer")
        self._checkpoint_path = checkpoint_path.resolve()
        self._budget_bytes = budget_bytes
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="replay-decode")
        self._local = threading.local()
        self._lock = threading.Lock()
        self._processes: list[subprocess.Popen[bytes]] = []
        self._closed = False

    def submit(
        self,
        descriptor: ResultShardDescriptor,
        task_id: str,
        *,
        encoding_spec: ReplayEncodingSpec | None = None,
        budget_bytes: int | None = None,
    ) -> Future[DecodedReplay]:
        lease = self._budget_bytes if budget_bytes is None else budget_bytes
        if not 0 < lease <= self._budget_bytes:
            raise ValueError("invalid replay processing reservation")
        return self._pool.submit(self._decode, descriptor, task_id, encoding_spec, lease)

    def _process(self) -> subprocess.Popen[bytes]:
        process = getattr(self._local, "process", None)
        if process is None:
            source_root = str(import_root())
            environment = dict(os.environ)
            environment["PYTHONPATH"] = os.pathsep.join(
                (source_root, environment.get("PYTHONPATH", ""))
            )
            environment["OMP_NUM_THREADS"] = "1"
            with self._lock:
                if self._closed:
                    raise RuntimeError("replay decoder is closed")
                process = subprocess.Popen(
                    [sys.executable, "-m", "recipe.govern.pipeline._replay_worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    env=environment,
                    cwd=source_root,
                )
                self._processes.append(process)
            self._local.process = process
        return process

    def _decode(
        self,
        descriptor: ResultShardDescriptor,
        task_id: str,
        encoding_spec: ReplayEncodingSpec | None = None,
        budget_bytes: int | None = None,
    ) -> DecodedReplay:
        from ray import cloudpickle

        process = self._process()
        assert process.stdin is not None and process.stdout is not None
        request = {
            "checkpoint_path": str(self._checkpoint_path),
            "descriptor": descriptor.to_dict(),
            "task_id": task_id,
            "budget_bytes": self._budget_bytes if budget_bytes is None else budget_bytes,
        }
        if encoding_spec is not None:
            request["encoding_spec"] = encoding_spec.to_dict()
        process.stdin.write(json.dumps(request).encode() + b"\n")
        process.stdin.flush()
        line = process.stdout.readline(4096)
        if not line.endswith(b"\n"):
            raise RuntimeError(f"replay worker stopped or returned invalid reply task_id={task_id}")
        try:
            response: Any = json.loads(line)
        except ValueError as error:
            raise RuntimeError(f"invalid replay worker reply task_id={task_id}") from error
        if not isinstance(response, dict):
            raise RuntimeError("replay worker reply must be a mapping")
        if response.get("status") == "error":
            if response.get("error_type") == "FileNotFoundError":
                raise FileNotFoundError(
                    f"checkpoint replay task_id={task_id}: {response.get('message')}"
                )
            if response.get("error_type") == "PermissionError":
                raise PermissionError(
                    f"checkpoint replay task_id={task_id}: {response.get('message')}"
                )
            if response.get("error_type") == "TaskReplayError":
                raise TaskReplayError(task_id, str(response.get("message")))
            raise RuntimeError(
                f"replay worker failed task_id={task_id}: "
                f"{response.get('error_type')}: {response.get('message')}"
            )
        if response.get("status") == "capacity":
            if (
                set(response)
                != {
                    "status",
                    "task_id",
                    "required_bytes",
                    "serial_required_bytes",
                    "decode_seconds",
                }
                or response["task_id"] != task_id
                or any(
                    type(response[k]) is not int or response[k] <= 0
                    for k in ("required_bytes", "serial_required_bytes")
                )
            ):
                raise RuntimeError("invalid replay capacity reply")
            return DecodedReplay(
                None,
                response["required_bytes"],
                float(response["decode_seconds"]),
                response["serial_required_bytes"],
            )
        fields = {
            "status",
            "task_id",
            "rows",
            "raw_bytes",
            "encoded_hint_bytes",
            "payload_bytes",
            "decode_seconds",
        }
        if encoding_spec is not None:
            fields.add("serial_required_bytes")
        if set(response) != fields or response["status"] != "ok" or response["task_id"] != task_id:
            raise RuntimeError("replay worker Task identity or fields differ")
        if any(
            type(response[name]) is not int or response[name] <= 0
            for name in fields - {"status", "task_id", "decode_seconds"}
        ):
            raise RuntimeError("replay worker sizes are invalid")
        size = response["payload_bytes"]
        if size > request["budget_bytes"]:
            raise RuntimeError("replay worker transport exceeds processing budget")
        payload = process.stdout.read(size)
        if len(payload) != size:
            raise RuntimeError("replay worker payload is truncated")
        result = cloudpickle.loads(payload)
        if (
            not isinstance(
                result, GovernanceTaskResult if encoding_spec is None else PreparedTaskReplay
            )
            or result.task_id != task_id
            or len(result.rows) != response["rows"]
        ):
            raise RuntimeError("replay worker payload differs from reply")
        # Cover simultaneous child/parent objects and serialized transport buffers,
        # in addition to the existing downstream conversion workspace.
        required = 2 * response["raw_bytes"] + 3 * response["encoded_hint_bytes"] + 2 * size
        return DecodedReplay(
            result,
            required,
            float(response["decode_seconds"]),
            (
                response["raw_bytes"] + 3 * response["encoded_hint_bytes"]
                if encoding_spec is None
                else response["serial_required_bytes"]
            ),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            processes = tuple(self._processes)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._pool.shutdown(wait=True, cancel_futures=True)
        for process in processes:
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    # A failed request may still be buffered after child exit.
                    # Drop it and close the descriptor without flushing again.
                    cast(BufferedWriter, process.stdin).raw.close()
            if process.stdout is not None:
                process.stdout.close()
