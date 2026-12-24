"""Versioned sample statistics with bounded, deterministic per-role populations."""

from __future__ import annotations

import base64
import hashlib
import heapq
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from recipe.common.core.contracts import canonical_bytes, digest
from recipe.common.statistics import compute_statistics, merge_statistics

SAMPLE_CONTRACT = 3
SUPPORTED_SAMPLE_CONTRACTS = (2, 3)
QUANTILE_CAPACITY = 65_536
QUANTILE_SEED = 0
QUANTILE_ALGORITHM = "sha256-bottom-k-real-frame-v1"
WINDOW_QUANTILE_ALGORITHM = "sha256-bottom-k-window-action-v1"
_CANDIDATE_BLOCK_ROWS = 1024
ROLES = {"state": "observation.state", "action": "action"}
FRAME_COUNTING = "real_frames_once_before_windows_and_padding"
WINDOW_COUNTING = "valid_window_actions_without_padding_or_terminal"


def validate_sample_contract(value: object) -> int:
    if type(value) is not int or value not in SUPPORTED_SAMPLE_CONTRACTS:
        raise ValueError("unsupported sample contract; expected raw-sample v2 or v3")
    return value


def window_delta(delta: Mapping[str, Any] | None) -> bool:
    return delta is not None and delta.get("reference") == "window_start_state"


def action_population_count(frames: int, horizon: int, delta: Mapping[str, Any] | None) -> int:
    if not window_delta(delta):
        return frames
    width = min(frames, horizon)
    return frames * width - width * (width - 1) // 2


def validate_statistics_coverage(manifest: Mapping[str, Any], frame_counts: Iterable[int]) -> None:
    state = action = 0
    for frames in frame_counts:
        state += frames
        action += action_population_count(
            frames, manifest["action_horizon"], manifest["action_delta"]
        )
    if state != manifest["frame_count"] or (
        manifest["curator_library_schema"] == 3
        and manifest.get("statistics_counts") != {"state": state, "action": action}
    ):
        raise ValueError("sample statistics population differs from Episode coverage")


def frame_rank(dataset_id: str, episode_uid: str, frame_index: int) -> str:
    return hashlib.sha256(
        canonical_bytes([QUANTILE_SEED, dataset_id, episode_uid, frame_index])
    ).hexdigest()


def window_rank(dataset_id: str, episode_uid: str, anchor: int, offset: int) -> str:
    return hashlib.sha256(
        canonical_bytes([QUANTILE_SEED, dataset_id, episode_uid, anchor, offset])
    ).hexdigest()


def validate_episode_selection(
    selection: Mapping[str, Any],
    row: Mapping[str, Any],
    horizon: int,
    delta: Mapping[str, Any] | None,
) -> None:
    if (
        selection.get("schema_version") != 1
        or selection.get("dataset_id") != row["dataset_id"]
        or selection.get("episode_uid") != row["episode_uid"]
        or selection.get("frame_count") != row["frame_count"]
        or selection.get("action_horizon") != horizon
        or selection.get("action_delta") != delta
        or not isinstance(selection.get("plan_digest"), str)
        or len(selection["plan_digest"]) != 64
        or set(selection.get("positions", {})) != set(ROLES)
    ):
        raise ValueError("statistics selection identity/semantics differs")
    for role, positions in selection["positions"].items():
        if not isinstance(positions, list) or len(positions) > QUANTILE_CAPACITY:
            raise ValueError("invalid statistics selected positions")
        for position in positions:
            if (
                not isinstance(position, (list, tuple))
                or len(position) != 2
                or any(type(i) is not int for i in position)
                or not 0 <= position[0] < row["frame_count"]
                or not 0
                <= position[1]
                < (
                    min(horizon, row["frame_count"] - position[0])
                    if role == "action" and window_delta(delta)
                    else 1
                )
            ):
                raise ValueError("invalid statistics selected position")
        if len({tuple(p) for p in positions}) != len(positions):
            raise ValueError("duplicate statistics selected positions")


@dataclass(slots=True)
class _Candidate:
    key: tuple[str, str, str, int, int]
    slot: int = field(default=-1, compare=False)

    def __lt__(self, other: _Candidate) -> bool:
        # Reverse order so the min heap evicts the largest identity.
        return self.key > other.key


class _Population:
    def __init__(self, *, windows: bool) -> None:
        self.windows = windows
        self.moments: dict[str, Any] | None = None
        self.candidates: list[_Candidate] = []
        self.values: Any = None

    @property
    def count(self) -> int:
        return int(self.moments["count"][0]) if self.moments else 0

    @property
    def algorithm(self) -> str:
        return WINDOW_QUANTILE_ALGORITHM if self.windows else QUANTILE_ALGORITHM

    def _offer(self, row: Mapping[str, Any], position: tuple[int, int], value: Any) -> None:
        import numpy as np

        dataset, episode = row["dataset_id"], row["episode_uid"]
        anchor, offset = position
        rank = (
            window_rank(dataset, episode, anchor, offset)
            if self.windows
            else frame_rank(dataset, episode, anchor)
        )
        key = (rank, dataset, episode, anchor, offset)
        if len(self.candidates) == QUANTILE_CAPACITY and key >= self.candidates[0].key:
            return
        if self.values is None:
            self.values = np.empty((QUANTILE_CAPACITY, len(value)), dtype=np.float64)
        slot = (
            len(self.candidates)
            if len(self.candidates) < QUANTILE_CAPACITY
            else self.candidates[0].slot
        )
        self.values[slot] = value
        candidate = _Candidate(key, slot)
        if len(self.candidates) < QUANTILE_CAPACITY:
            heapq.heappush(self.candidates, candidate)
        else:
            heapq.heapreplace(self.candidates, candidate)

    def add_values(
        self, row: Mapping[str, Any], positions: list[tuple[int, int]], values: Any
    ) -> None:
        self.moments = merge_statistics(self.moments, compute_statistics(values, values.shape[1]))
        for position, value in zip(positions, values, strict=True):
            self._offer(row, position, value)

    def checkpoint(self) -> dict[str, Any]:
        candidates = sorted(self.candidates, key=lambda c: c.key)
        blocks = []
        for start in range(0, len(candidates), _CANDIDATE_BLOCK_ROWS):
            picked = candidates[start : start + _CANDIDATE_BLOCK_ROWS]
            values = self.values[[c.slot for c in picked]].astype("<f8")
            blocks.append(base64.b64encode(values.tobytes()).decode("ascii"))
        return {
            "algorithm": self.algorithm,
            "indices": [list(c.key[-2:]) for c in candidates],
            "values_b64": blocks,
        }

    def add_checkpoint(
        self,
        partial: Mapping[str, Any],
        moments: Mapping[str, Any],
        row: Mapping[str, Any],
        horizon: int,
        expected_count: int,
        selected: list[list[int]] | None = None,
    ) -> None:
        import numpy as np

        if partial.get("algorithm") != self.algorithm or any(
            type(n) is not int or n != expected_count for n in moments["count"]
        ):
            raise ValueError("statistics population count/algorithm differs")
        indices = partial["indices"]
        if len(indices) != (
            min(expected_count, QUANTILE_CAPACITY) if selected is None else len(selected)
        ) or any(
            not isinstance(p, (list, tuple))
            or len(p) != 2
            or any(type(i) is not int for i in p)
            or not 0 <= p[0] < row["frame_count"]
            or not 0 <= p[1] < (min(horizon, row["frame_count"] - p[0]) if self.windows else 1)
            for p in indices
        ):
            raise ValueError("invalid statistics candidate coverage")
        if len({tuple(p) for p in indices}) != len(indices):
            raise ValueError("duplicate statistics candidates")
        if selected is not None and sorted(indices) != sorted(selected):
            raise ValueError("statistics candidates differ from frozen selection")
        merged = merge_statistics(self.moments, moments)
        width = len(moments["count"])
        blocks = partial["values_b64"]
        if len(blocks) != (len(indices) + _CANDIDATE_BLOCK_ROWS - 1) // _CANDIDATE_BLOCK_ROWS:
            raise ValueError("invalid statistics candidate blocks")
        for block, start in zip(blocks, range(0, len(indices), _CANDIDATE_BLOCK_ROWS), strict=True):
            picked = indices[start : start + _CANDIDATE_BLOCK_ROWS]
            values = np.frombuffer(base64.b64decode(block, validate=True), dtype="<f8")
            if values.size != len(picked) * width or not np.isfinite(values).all():
                raise ValueError("invalid statistics candidate values")
            for position, value in zip(picked, values.reshape(len(picked), width), strict=True):
                self._offer(row, (position[0], position[1]), value)
        self.moments = merged

    def finish(self) -> tuple[dict[str, Any], dict[str, Any]]:
        import numpy as np

        if not self.moments or not self.candidates:
            raise ValueError("cannot publish statistics without values")
        candidates = sorted(self.candidates, key=lambda c: c.key)
        sample = self.values[[c.slot for c in candidates]]
        q = np.quantile(sample, [0.01, 0.99], axis=0, method="linear")
        metrics = {
            **{k: self.moments[k] for k in ("count", "mean", "min", "max")},
            "std": np.sqrt(np.asarray(self.moments["M2"]) / self.moments["count"]).tolist(),
            "q01": q[0].tolist(),
            "q99": q[1].tolist(),
        }
        quantiles = {
            "algorithm": self.algorithm,
            "seed": QUANTILE_SEED,
            "capacity": QUANTILE_CAPACITY,
            "sample_size": len(candidates),
            "all_values": len(candidates) == self.count,
            "interpolation": "linear",
            "candidate_digest": hashlib.sha256(
                canonical_bytes([c.key for c in candidates])
            ).hexdigest(),
        }
        return metrics, quantiles


def episode_statistics(
    row: Mapping[str, Any],
    arrays: Mapping[str, Any],
    *,
    action_delta: Mapping[str, Any] | None = None,
    action_horizon: int = 1,
    selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Same-frame deltas are already applied; anchor deltas use absolute action arrays."""
    count = row["frame_count"]
    if type(action_horizon) is not int or action_horizon <= 0:
        raise ValueError("statistics require a positive action_horizon")
    if any(len(arrays[role]) != count for role in ROLES) or count <= 0:
        raise ValueError("statistics frame coverage differs")
    populations = {
        role: _Population(windows=role == "action" and window_delta(action_delta)) for role in ROLES
    }
    if selection is not None:
        validate_episode_selection(selection, row, action_horizon, action_delta)
    for role, population in populations.items():
        selected_by_offset: dict[int, list[int]] = {}
        if selection is not None:
            for anchor, offset in selection["positions"][role]:
                selected_by_offset.setdefault(offset, []).append(anchor)
        for anchors in selected_by_offset.values():
            anchors.sort()
        offsets = range(min(count, action_horizon)) if population.windows else range(1)
        for offset in offsets:
            for start in range(0, count - offset, _CANDIDATE_BLOCK_ROWS):
                stop = min(start + _CANDIDATE_BLOCK_ROWS, count - offset)
                values = arrays[role][start + offset : stop + offset]
                if population.windows:
                    assert action_delta is not None
                    values = values.copy()
                    values[:, action_delta["action_indices"]] -= arrays["state"][
                        start:stop, action_delta["state_indices"]
                    ]
                if selection is None:
                    population.add_values(row, [(i, offset) for i in range(start, stop)], values)
                else:
                    # Preserve the exact original block and float64 moment fold order.
                    population.moments = merge_statistics(
                        population.moments, compute_statistics(values, values.shape[1])
                    )
                    anchors = selected_by_offset.get(offset, [])
                    for anchor in anchors[bisect_left(anchors, start) : bisect_left(anchors, stop)]:
                        population._offer(row, (anchor, offset), values[anchor - start])
    return {
        **({"selection_digest": digest(selection)} if selection is not None else {}),
        "schema_version": SAMPLE_CONTRACT,
        "dataset_id": row["dataset_id"],
        "episode_uid": row["episode_uid"],
        "frame_count": count,
        "action_horizon": action_horizon,
        "action_delta": dict(action_delta) if action_delta is not None else None,
        "moments": {role: p.moments for role, p in populations.items()},
        "candidates": {role: p.checkpoint() for role, p in populations.items()},
    }


class SampleStatistics:
    """Fold canonical Episode completions, keeping at most K candidates per role."""

    def __init__(
        self, *, action_delta: Mapping[str, Any] | None = None, action_horizon: int = 1
    ) -> None:
        self.action_delta = dict(action_delta) if action_delta is not None else None
        self.action_horizon = action_horizon
        self.populations = {
            role: _Population(windows=role == "action" and window_delta(action_delta))
            for role in ROLES
        }
        self.episode_count = 0
        self.frame_count = 0

    @property
    def counts(self) -> dict[str, int]:
        return {role: p.count for role, p in self.populations.items()}

    def add(
        self,
        partial: Mapping[str, Any],
        row: Mapping[str, Any],
        *,
        selection: Mapping[str, Any] | None = None,
    ) -> None:
        if selection is not None:
            validate_episode_selection(selection, row, self.action_horizon, self.action_delta)
        if partial.get("selection_digest") != (
            digest(selection) if selection is not None else None
        ):
            raise ValueError("statistics completion selection identity differs")
        if (
            partial.get("schema_version") != SAMPLE_CONTRACT
            or partial.get("action_delta") != self.action_delta
            or partial.get("action_horizon") != self.action_horizon
            or any(partial.get(k) != row[k] for k in ("dataset_id", "episode_uid", "frame_count"))
        ):
            raise ValueError("statistics completion identity/coverage/semantics differs")
        for role, population in self.populations.items():
            count = (
                action_population_count(row["frame_count"], self.action_horizon, self.action_delta)
                if role == "action"
                else row["frame_count"]
            )
            population.add_checkpoint(
                partial["candidates"][role],
                partial["moments"][role],
                row,
                self.action_horizon,
                count,
                None if selection is None else selection["positions"][role],
            )
        self.episode_count += 1
        self.frame_count += row["frame_count"]

    def finish(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        if (
            self.frame_count != manifest["frame_count"]
            or self.episode_count != manifest["episode_count"]
        ):
            raise ValueError("statistics library coverage differs")
        payload: dict[str, Any] = {}
        quantiles = {}
        for role, name in ROLES.items():
            payload[name], quantiles[role] = self.populations[role].finish()
        payload["_meta"] = {
            "schema_version": SAMPLE_CONTRACT,
            "library_id": manifest["library_digest"],
            "source_id": manifest["source_id"],
            "dataset_key": manifest["dataset"],
            "selection_digest": manifest["selection_digest"],
            "episode_count": self.episode_count,
            "frame_count": self.frame_count,
            "fields": manifest["fields"],
            "counting": {
                role: WINDOW_COUNTING if p.windows else FRAME_COUNTING
                for role, p in self.populations.items()
            },
            "counts": self.counts,
            "moments": "float64-chan-canonical-episode-order",
            "std_ddof": 0,
            "quantiles": quantiles,
        }
        validate_sample_statistics(payload, manifest)
        return payload


def _validate_quantiles(q: Mapping[str, Any], count: int, *, windows: bool, legacy: bool) -> None:
    expected = {
        "algorithm": WINDOW_QUANTILE_ALGORITHM if windows else QUANTILE_ALGORITHM,
        "seed": QUANTILE_SEED,
        "capacity": QUANTILE_CAPACITY,
        "sample_size": min(count, QUANTILE_CAPACITY),
        "all_frames" if legacy else "all_values": count <= QUANTILE_CAPACITY,
        "interpolation": "linear",
    }
    candidate_digest = q.get("candidate_digest")
    if (
        any(q.get(k) != v for k, v in expected.items())
        or not isinstance(candidate_digest, str)
        or len(candidate_digest) != 64
        or any(c not in "0123456789abcdef" for c in candidate_digest)
    ):
        raise ValueError("invalid sample quantile metadata")


def validate_sample_statistics(stats: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    """Read v2 using its original frame population; v3 declares each role separately."""
    import numpy as np

    if set(stats) != {"_meta", *ROLES.values()}:
        raise ValueError("invalid sample statistics fields")
    meta = stats["_meta"]
    version = validate_sample_contract(manifest.get("curator_library_schema"))
    if (
        type(meta.get("schema_version")) is not int
        or meta["schema_version"] != version
        or any(
            meta.get(k) != manifest[m]
            for k, m in {
                "library_id": "library_digest",
                "source_id": "source_id",
                "dataset_key": "dataset",
                "selection_digest": "selection_digest",
                "episode_count": "episode_count",
                "frame_count": "frame_count",
                "fields": "fields",
            }.items()
        )
    ):
        raise ValueError("sample statistics identity/semantics/coverage mismatch")
    if meta.get("std_ddof") != 0 or meta.get("moments") != "float64-chan-canonical-episode-order":
        raise ValueError("invalid sample statistics counting convention")
    anchored = window_delta(manifest.get("action_delta"))
    counts: Any
    if version == 2:
        if anchored or meta.get("counting") != FRAME_COUNTING:
            raise ValueError("invalid v2 sample statistics counting convention")
        counts = dict.fromkeys(ROLES, manifest["frame_count"])
        _validate_quantiles(meta["quantiles"], manifest["frame_count"], windows=False, legacy=True)
    else:
        counts = manifest.get("statistics_counts")
        if (
            not isinstance(counts, dict)
            or set(counts) != set(ROLES)
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or counts["state"] != manifest["frame_count"]
            or (not anchored and counts["action"] != counts["state"])
            or meta.get("counts") != counts
        ):
            raise ValueError("invalid sample statistics population counts")
        if meta.get("counting") != {
            "state": FRAME_COUNTING,
            "action": WINDOW_COUNTING if anchored else FRAME_COUNTING,
        }:
            raise ValueError("invalid sample statistics counting convention")
        if set(meta["quantiles"]) != set(ROLES):
            raise ValueError("invalid per-role sample quantiles")
        for role in ROLES:
            _validate_quantiles(
                meta["quantiles"][role],
                counts[role],
                windows=role == "action" and anchored,
                legacy=False,
            )
    for role, name in ROLES.items():
        metric = stats[name]
        if set(metric) != {"count", "mean", "std", "min", "max", "q01", "q99"}:
            raise ValueError("invalid sample statistics metrics")
        arrays = {k: np.asarray(v, dtype=np.float64) for k, v in metric.items()}
        if any(
            a.shape != (manifest[role + "_dim"],) or not np.isfinite(a).all()
            for a in arrays.values()
        ):
            raise ValueError("invalid sample statistics dimensions/values")
        if (
            (arrays["count"] != counts[role]).any()
            or (arrays["count"] <= 0).any()
            or (arrays["std"] < 0).any()
        ):
            raise ValueError("invalid sample statistics count/std")
        if (
            (arrays["min"] > arrays["q01"]).any()
            or (arrays["q01"] > arrays["q99"]).any()
            or (arrays["q99"] > arrays["max"]).any()
        ):
            raise ValueError("invalid sample statistics bounds/quantiles")
