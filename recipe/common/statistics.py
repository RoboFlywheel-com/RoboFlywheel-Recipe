"""Float64 per-frame statistics with stable population-moment merging."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from recipe.common.core.errors import EpisodeDataError


def compute_statistics(values: Any, width: int) -> dict[str, Any]:
    import numpy as np

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != width or not np.isfinite(array).all():
        raise EpisodeDataError(f"statistics require finite [frames,{width}] values")
    if not len(array):
        raise EpisodeDataError("cannot compute statistics for zero real frames")
    with np.errstate(over="raise", invalid="raise"):
        try:
            mean = array.mean(axis=0, dtype=np.float64)
            m2 = np.square(array - mean).sum(axis=0, dtype=np.float64)
        except FloatingPointError as error:
            raise EpisodeDataError("float64 statistics overflow") from error
    return {
        "count": [len(array)] * width,
        "mean": mean.tolist(),
        "M2": m2.tolist(),
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
    }


def merge_statistics(left: Mapping[str, Any] | None, right: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np

    b = {k: np.asarray(right[k], dtype=np.float64) for k in ("count", "mean", "M2", "min", "max")}
    shapes = {v.shape for v in b.values()}
    if len(shapes) != 1 or b["count"].ndim != 1 or not b["count"].size:
        raise ValueError("statistics dimensions differ")
    if any(not np.isfinite(v).all() for v in b.values()):
        raise ValueError("nonfinite statistics")
    if (b["count"] <= 0).any() or (b["count"] != np.floor(b["count"])).any():
        raise ValueError("statistics count must contain positive integers")
    if (b["M2"] < 0).any() or (b["min"] > b["max"]).any():
        raise ValueError("invalid statistics moments/bounds")
    if left is None:
        return {k: list(right[k]) for k in b}
    a = {k: np.asarray(left[k], dtype=np.float64) for k in b}
    if any(v.shape != b[k].shape for k, v in a.items()):
        raise ValueError("statistics dimensions differ")
    count = a["count"] + b["count"]
    delta = b["mean"] - a["mean"]
    return {
        "count": count.astype(np.int64).tolist(),
        "mean": (a["mean"] + delta * b["count"] / count).tolist(),
        "M2": (a["M2"] + b["M2"] + delta**2 * a["count"] * b["count"] / count).tolist(),
        "min": np.minimum(a["min"], b["min"]).tolist(),
        "max": np.maximum(a["max"], b["max"]).tolist(),
    }
