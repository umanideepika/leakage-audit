"""The §6.3 delta formulas: pure arithmetic over paired per-seed score
arrays, with no knowledge of where those scores came from. Nothing here
fits a model or reads a file — `R_leak`, `R_clean`, `T_leak`, `T_clean` are
whatever the caller supplies, matching methodology §6.3's own definition of
those four quantities as scores, not as fitting procedures.

`R_leak − T_leak` is *not* a valid estimate of inflation (§6.3): its two
terms are computed on different samples from deliberately different
distributions (the leaky arm's own contaminated test set vs. `D_ref`), so
the difference sums leakage optimism with the instrument's own offset. The
clean arm measures that offset directly, so inflation is estimated as a
difference in differences instead:

    Δ_inf = (R_leak − T_leak) − (R_clean − T_clean)
    Δ_deg = T_clean − T_leak
    Δ_tot = Δ_inf − Δ_deg = R_leak − R_clean

The last identity is a cheap, exact correctness check on the whole scheme
(methodology §6.3: "a useful check on the whole scheme") — `test_estimator.py`
verifies it holds to floating-point precision, not just that the formulas
"look right".

Per methodology §6.6, "Δ computed within seed, then aggregated" — a paired
difference, never a difference of independently-averaged scores. So every
input here is an array of one score per seed, and every output is an array
of one delta per seed; aggregating across seeds (a point estimate, a
bootstrap interval) is `evaluation.bootstrap`'s job, not this module's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Deltas:
    inf: np.ndarray  # per-seed inflation
    deg: np.ndarray  # per-seed degradation
    tot: np.ndarray  # per-seed total overstatement


def _validate_paired(*arrays: np.ndarray) -> None:
    lengths = {len(a) for a in arrays}
    if len(lengths) > 1:
        raise ValueError(
            f"R_leak, R_clean, T_leak, T_clean must be paired (equal length) per seed, "
            f"got lengths {[len(a) for a in arrays]}"
        )
    if lengths == {0}:
        raise ValueError("cannot compute deltas over empty score arrays")


def compute_deltas(
    r_leak: np.ndarray, r_clean: np.ndarray, t_leak: np.ndarray, t_clean: np.ndarray
) -> Deltas:
    r_leak, r_clean, t_leak, t_clean = (
        np.asarray(r_leak, dtype=float),
        np.asarray(r_clean, dtype=float),
        np.asarray(t_leak, dtype=float),
        np.asarray(t_clean, dtype=float),
    )
    # Explicit length check rather than relying on numpy broadcasting: a
    # length-1 array would silently broadcast against a length-20 one
    # instead of raising, which is exactly the kind of unvalidated-input
    # silent-wrong-result this project has repeatedly had to guard against.
    _validate_paired(r_leak, r_clean, t_leak, t_clean)

    inf = (r_leak - t_leak) - (r_clean - t_clean)
    deg = t_clean - t_leak
    tot = inf - deg

    return Deltas(inf=inf, deg=deg, tot=tot)


def standardized_inflation(delta_inf: np.ndarray, t_leak: np.ndarray) -> np.ndarray:
    """Δ_inf / (1 − T_leak) — methodology §6.3: "the fraction of remaining
    headroom that the leak fabricates", for metrics bounded above by 1 (e.g.
    AUROC). Defined only where it's meaningful; do not call this for RMSE or
    other unbounded metrics.

    The frozen methodology defines this formula as-is. It is known to be
    unstable as `t_leak` approaches 1 — exactly the regime leaky pipelines
    characteristically occupy — which is a recorded limitation of the
    methodology itself, not something this implementation can or should
    silently work around. Values are returned as computed, including
    arbitrarily large or infinite ones; callers must not treat a large
    magnitude here as evidence of a large effect without checking `t_leak`.
    """
    delta_inf, t_leak = np.asarray(delta_inf, dtype=float), np.asarray(t_leak, dtype=float)
    _validate_paired(delta_inf, t_leak)
    return delta_inf / (1.0 - t_leak)
