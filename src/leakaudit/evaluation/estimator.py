"""Leakage deltas from paired per-seed scores.

R is a pipeline's score on its own held-out fold and T its score on a fixed
reference set D_ref, for the leaky and clean arms. `R_leak - T_leak` alone is
not an estimate of inflation: the two terms come from different test
distributions, so the difference mixes leakage optimism with the offset
between them. The clean arm measures that offset, giving a difference in
differences:

    Δ_inf = (R_leak − T_leak) − (R_clean − T_clean)
    Δ_deg = T_clean − T_leak
    Δ_tot = Δ_inf − Δ_deg = R_leak − R_clean

The last identity is an exact consistency check, tested in
`test_estimator.py`.

Deltas are computed within each seed (paired), never from separately averaged
scores. Inputs and outputs are arrays with one value per seed; aggregation is
in `evaluation.bootstrap`.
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
    # Check lengths explicitly: numpy would broadcast a length-1 array
    # against a length-20 one without error.
    _validate_paired(r_leak, r_clean, t_leak, t_clean)

    inf = (r_leak - t_leak) - (r_clean - t_clean)
    deg = t_clean - t_leak
    tot = inf - deg

    return Deltas(inf=inf, deg=deg, tot=tot)


def standardized_inflation(delta_inf: np.ndarray, t_leak: np.ndarray) -> np.ndarray:
    """Δ_inf / (1 − T_leak): the fraction of remaining headroom the leak
    fabricates. Only meaningful for metrics bounded above by 1 (e.g. AUROC).

    Unstable as `t_leak` approaches 1, which is where leaky pipelines tend to
    sit. Values are returned as computed, including very large or infinite
    ones, so check `t_leak` before reading a large value as a large effect.
    """
    delta_inf, t_leak = np.asarray(delta_inf, dtype=float), np.asarray(t_leak, dtype=float)
    _validate_paired(delta_inf, t_leak)
    return delta_inf / (1.0 - t_leak)
