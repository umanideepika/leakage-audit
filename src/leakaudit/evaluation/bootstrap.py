"""BCa bootstrap confidence intervals over paired per-seed differences.

Wraps `scipy.stats.bootstrap(method="BCa")`, since the bias-correction and
acceleration terms (which need a jackknife) are easy to get wrong by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import bootstrap as scipy_bootstrap


@dataclass(frozen=True)
class ConfidenceInterval:
    point_estimate: float
    lower: float
    upper: float
    confidence_level: float


def bca_confidence_interval(
    values: np.ndarray, confidence_level: float, seed: int, n_resamples: int = 9999
) -> ConfidenceInterval:
    """BCa interval for the mean of `values` (one paired delta per seed).

    `seed` controls the bootstrap resampling only, not the seeds that produced
    `values`.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("cannot bootstrap an empty array of values")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    point_estimate = float(np.mean(values))

    if values.size == 1 or np.ptp(values) == 0.0:
        # One seed or zero variance (e.g. degradation exactly zero every
        # time): the BCa acceleration is undefined, so return a point interval.
        return ConfidenceInterval(point_estimate, point_estimate, point_estimate, confidence_level)

    result = scipy_bootstrap(
        (values,),
        np.mean,
        confidence_level=confidence_level,
        method="BCa",
        random_state=seed,
        n_resamples=n_resamples,
    )
    return ConfidenceInterval(
        point_estimate=point_estimate,
        lower=float(result.confidence_interval.low),
        upper=float(result.confidence_interval.high),
        confidence_level=confidence_level,
    )
