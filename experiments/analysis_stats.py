"""Seed-level uncertainty; games are not independent training replicates."""

import math
from statistics import mean, stdev

from scipy.stats import t


def student_t_half_width(values, confidence=0.95):
    if not 0 < confidence < 1 or any(not math.isfinite(v) for v in values):
        raise ValueError("Confidence and observations must be finite and valid")
    if len(values) < 2:
        return None
    return float(t.ppf((1 + confidence) / 2, len(values) - 1) *
                 stdev(values) / math.sqrt(len(values)))


def student_t_interval(values, confidence=0.95):
    half_width = student_t_half_width(values, confidence)
    if half_width is None:
        return None
    center = mean(values)
    return [center - half_width, center + half_width]
