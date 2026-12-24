"""Small shared utilities without execution or storage dependencies."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal, localcontext

_PERSISTED_FLOAT_MIN_SIGNIFICANT_DIGITS = 6
_PERSISTED_FLOAT_MIN_DECIMAL_PLACES = 6


def round_persisted_float(value: float) -> float:
    """Keep at least six significant digits and six decimal places, half up."""
    if not math.isfinite(value):
        raise ValueError("persisted float must be finite")
    if value == 0:
        return value
    number = Decimal(str(value))
    places = max(
        _PERSISTED_FLOAT_MIN_DECIMAL_PLACES,
        _PERSISTED_FLOAT_MIN_SIGNIFICANT_DIGITS - 1 - number.adjusted(),
    )
    with localcontext() as context:
        context.prec = max(context.prec, number.adjusted() + places + 2)
        quantum = Decimal(1).scaleb(-places)
        return float(number.quantize(quantum, rounding=ROUND_HALF_UP))
