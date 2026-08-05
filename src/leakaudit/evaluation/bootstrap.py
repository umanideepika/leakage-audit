"""BCa bootstrap confidence intervals (methodology §6.6: "BCa bootstrap 95%
intervals ... over the paired per-seed differences").

Reuses `scipy.stats.bootstrap(method="BCa")` rather than a hand-rolled
implementation: BCa's bias-correction and acceleration constants are
statistically subtle to get right (they require a jackknife estimate), and a
mature, widely-used implementation is more trustworthy here than a bespoke
one written once for this project — the same reasoning `hashing.py` used for
perceptual image hashing in M0.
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
    """`values`: one delta per seed (methodology §6.6 — never independently-
    averaged scores). `seed` controls the bootstrap *resampling* process
    itself, a separate concern from whatever seeds produced `values` in the
    first place — no function here reads a global RNG.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        raise ValueError("cannot bootstrap an empty array of values")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")

    point_estimate = float(np.mean(values))

    if values.size == 1 or np.ptp(values) == 0.0:
        # A single seed, or zero variance across seeds (e.g. a leakage type
        # whose degradation is exactly zero every time): BCa's acceleration
        # constant is undefined here, and scipy already degenerates
        # gracefully to a point interval rather than raising -- confirmed
        # empirically before relying on it, not merely assumed.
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
