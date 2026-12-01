"""
Shared scoring primitives.

Every 0-100 score in this module is produced by one of the functions here from
a raw measured quantity and two configured anchor points. There are no magic
constants and no random values: given the same image and the same config, the
same score comes out every time.
"""

from __future__ import annotations

import math
from typing import Dict


def ramp_score(value: float, poor_below: float, good_above: float) -> float:
    """
    Map a raw metric onto 0-100 with a linear ramp between two anchors.

    Values at or below `poor_below` score 0, values at or above `good_above`
    score 100, everything between interpolates linearly. Handles inverted
    anchors (where lower is better) automatically.
    """
    if not math.isfinite(value):
        return 0.0

    if good_above == poor_below:
        return 100.0 if value >= good_above else 0.0

    if good_above > poor_below:
        t = (value - poor_below) / (good_above - poor_below)
    else:
        t = (poor_below - value) / (poor_below - good_above)

    return float(max(0.0, min(1.0, t)) * 100.0)


def log_ramp_score(value: float, poor_below: float, good_above: float) -> float:
    """
    Log-scaled ramp, for metrics that span orders of magnitude.

    Laplacian variance and gradient energy both behave this way: the difference
    between 10 and 40 matters far more than the difference between 400 and 430,
    so a linear ramp would compress all the useful discrimination into the
    bottom few percent of the range.
    """
    if not math.isfinite(value) or value <= 0:
        return 0.0
    eps = 1e-6
    return ramp_score(
        math.log10(max(value, eps)),
        math.log10(max(poor_below, eps)),
        math.log10(max(good_above, eps)),
    )


def band_score(value: float, ideal_low: float, ideal_high: float,
               hard_low: float, hard_high: float) -> float:
    """
    Score a quantity that has an ideal band rather than a "higher is better"
    direction. Mean retinal brightness is the motivating case: too dark and too
    bright are both failures.

    100 inside the ideal band, falling linearly to 0 at the hard limits.
    """
    if not math.isfinite(value):
        return 0.0
    if ideal_low <= value <= ideal_high:
        return 100.0
    if value < ideal_low:
        if value <= hard_low:
            return 0.0
        return float((value - hard_low) / max(ideal_low - hard_low, 1e-6) * 100.0)
    if value >= hard_high:
        return 0.0
    return float((hard_high - value) / max(hard_high - ideal_high, 1e-6) * 100.0)


def penalty(value: float, allowed_max: float, zero_at: float = None) -> float:
    """
    Multiplicative retention factor in [0, 1] for an unwanted quantity such as
    clipped-pixel percentage. 1.0 while within the allowance, decaying to 0.
    """
    if not math.isfinite(value) or value <= allowed_max:
        return 1.0
    zero_at = zero_at if zero_at is not None else allowed_max * 4.0
    if value >= zero_at:
        return 0.0
    return float(1.0 - (value - allowed_max) / max(zero_at - allowed_max, 1e-6))


def weighted_score(subscores: Dict[str, float], weights: Dict[str, float]) -> float:
    """
    Combine named subscores using named weights.

    Only keys present in both dicts contribute, and the result is renormalised
    by the weight actually used, so a missing subscore degrades gracefully
    instead of silently dragging the total toward zero.
    """
    total = 0.0
    used = 0.0
    for key, weight in weights.items():
        if key.startswith("_") or key not in subscores:
            continue
        total += subscores[key] * float(weight)
        used += float(weight)
    if used <= 0:
        return 0.0
    return float(max(0.0, min(100.0, total / used)))


def status_from_bands(score: float, good_at_or_above: float, fair_at_or_above: float) -> str:
    if score >= good_at_or_above:
        return "GOOD"
    if score >= fair_at_or_above:
        return "FAIR"
    return "POOR"
