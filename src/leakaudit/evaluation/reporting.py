"""Assembles one quantification cell's results — the delta estimates, their
bootstrap intervals, and (optionally) their equivalence verdicts — into a
single structured, tabular record, carrying the provenance methodology
§10.1 requires ("every reported number traces to an experiment ID, a
resolved config, a git commit, and a seed").

This is the "§6 table" a future full audit report (methodology §8) would
cite as an extrapolation; it is not that report itself, which additionally
needs a detector layer and a declared deployment information set that don't
exist yet. `config_path` and `git_commit` are supplied by the caller rather
than auto-detected — consistent with `src/README.md` rule 1 (no hard-coded
paths) and with this module having no filesystem or git access of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leakaudit.evaluation.bootstrap import ConfidenceInterval, bca_confidence_interval
from leakaudit.evaluation.equivalence import EquivalenceResult, evaluate_equivalence
from leakaudit.evaluation.estimator import compute_deltas, standardized_inflation

_DELTA_CONFIDENCE_LEVEL = 0.95  # methodology §6.6: "BCa bootstrap 95% intervals"


@dataclass(frozen=True)
class QuantificationReport:
    dataset_name: str
    leakage_type: str
    severity: float
    n_seeds: int
    delta_inf: ConfidenceInterval
    delta_deg: ConfidenceInterval
    delta_tot: ConfidenceInterval
    standardized_inflation: ConfidenceInterval | None
    equivalence_inf: EquivalenceResult | None
    equivalence_deg: EquivalenceResult | None
    equivalence_tot: EquivalenceResult | None
    config_path: str
    git_commit: str
    seed_list: tuple

    def to_frame(self) -> pd.DataFrame:
        row = {
            "dataset_name": self.dataset_name,
            "leakage_type": self.leakage_type,
            "severity": self.severity,
            "n_seeds": self.n_seeds,
            "delta_inf_point": self.delta_inf.point_estimate,
            "delta_inf_ci_low": self.delta_inf.lower,
            "delta_inf_ci_high": self.delta_inf.upper,
            "delta_deg_point": self.delta_deg.point_estimate,
            "delta_deg_ci_low": self.delta_deg.lower,
            "delta_deg_ci_high": self.delta_deg.upper,
            "delta_tot_point": self.delta_tot.point_estimate,
            "delta_tot_ci_low": self.delta_tot.lower,
            "delta_tot_ci_high": self.delta_tot.upper,
            "config_path": self.config_path,
            "git_commit": self.git_commit,
            "seed_list": ",".join(str(s) for s in self.seed_list),
        }
        if self.standardized_inflation is not None:
            row["standardized_inflation_point"] = self.standardized_inflation.point_estimate
            row["standardized_inflation_ci_low"] = self.standardized_inflation.lower
            row["standardized_inflation_ci_high"] = self.standardized_inflation.upper
        for name, eq in (
            ("inf", self.equivalence_inf),
            ("deg", self.equivalence_deg),
            ("tot", self.equivalence_tot),
        ):
            if eq is not None:
                row[f"equivalence_{name}_outcome"] = eq.outcome
                row[f"equivalence_{name}_sesoi"] = eq.sesoi
        return pd.DataFrame([row])


def build_report(
    dataset_name: str,
    leakage_type: str,
    severity: float,
    r_leak: np.ndarray,
    r_clean: np.ndarray,
    t_leak: np.ndarray,
    t_clean: np.ndarray,
    seed_list: list,
    config_path: str,
    git_commit: str,
    bootstrap_seed: int,
    sesoi: float | None = None,
    standardize: bool = False,
) -> QuantificationReport:
    deltas = compute_deltas(r_leak, r_clean, t_leak, t_clean)
    if len(seed_list) != len(deltas.inf):
        raise ValueError(
            f"seed_list length ({len(seed_list)}) must match the number of paired "
            f"scores ({len(deltas.inf)}) -- methodology §6.6: one delta per seed"
        )

    delta_inf_ci = bca_confidence_interval(deltas.inf, _DELTA_CONFIDENCE_LEVEL, bootstrap_seed)
    delta_deg_ci = bca_confidence_interval(deltas.deg, _DELTA_CONFIDENCE_LEVEL, bootstrap_seed)
    delta_tot_ci = bca_confidence_interval(deltas.tot, _DELTA_CONFIDENCE_LEVEL, bootstrap_seed)

    std_inf_ci = None
    if standardize:
        std_inf = standardized_inflation(deltas.inf, np.asarray(t_leak, dtype=float))
        std_inf_ci = bca_confidence_interval(std_inf, _DELTA_CONFIDENCE_LEVEL, bootstrap_seed)

    eq_inf = eq_deg = eq_tot = None
    if sesoi is not None:
        eq_inf = evaluate_equivalence(deltas.inf, sesoi, bootstrap_seed)
        eq_deg = evaluate_equivalence(deltas.deg, sesoi, bootstrap_seed)
        eq_tot = evaluate_equivalence(deltas.tot, sesoi, bootstrap_seed)

    return QuantificationReport(
        dataset_name=dataset_name,
        leakage_type=leakage_type,
        severity=severity,
        n_seeds=len(seed_list),
        delta_inf=delta_inf_ci,
        delta_deg=delta_deg_ci,
        delta_tot=delta_tot_ci,
        standardized_inflation=std_inf_ci,
        equivalence_inf=eq_inf,
        equivalence_deg=eq_deg,
        equivalence_tot=eq_tot,
        config_path=config_path,
        git_commit=git_commit,
        seed_list=tuple(seed_list),
    )
