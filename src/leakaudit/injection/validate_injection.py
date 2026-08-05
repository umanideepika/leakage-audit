"""Validates the injection framework against methodology §6.4's mandatory
self-test: "ρ = 0 ... must reproduce the clean arm within noise ... if the
arms differ when nothing has been injected, the comparison is confounded."
Reuses `leakaudit.audits.structural.audit_structural_split` directly rather
than re-implementing a second notion of "did this leak" — the same function
that detects leakage in M2 is what proves the injected splits actually carry
the leakage they claim to.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from leakaudit.audits.structural import audit_structural_split
from leakaudit.injection.arms import construct_arms


@dataclass(frozen=True)
class DoseResponseReport:
    dataset_name: str
    leakage_type: str
    trials: pd.DataFrame  # one row per (severity, seed, arm)


def run_dose_response_validation(
    registry: pd.DataFrame,
    dataset_name: str,
    leakage_type: str,
    severities: list[float],
    seeds: list[int],
    test_fraction: float = 0.2,
) -> DoseResponseReport:
    rows = []
    for severity in severities:
        for seed in seeds:
            arms = construct_arms(registry, leakage_type, severity, seed, test_fraction)
            for arm_name, injected in (("clean", arms.clean_arm), ("leaky", arms.leaky_arm)):
                verdict = audit_structural_split(registry, injected.fold, leakage_type)
                rows.append(
                    {
                        "severity": severity,
                        "seed": seed,
                        "arm": arm_name,
                        "verdict": verdict.verdict,
                        "achieved_severity": injected.achieved_severity,
                        "n_violated_groups": injected.n_violated_groups,
                        "test_fraction_achieved": injected.test_fraction_achieved,
                    }
                )

    return DoseResponseReport(dataset_name=dataset_name, leakage_type=leakage_type, trials=pd.DataFrame(rows))


def check_rho0_self_test(trials: pd.DataFrame) -> bool:
    """True iff every trial at severity 0 (both arms) reports "clean" —
    methodology §6.4's mandatory self-test. `leaky`-arm rows at severity 0
    are the more direct instantiation of it: at ρ = 0 the leaky arm's split
    procedure is identical to the clean arm's, so it must verdict identically.
    """
    zero_severity = trials.loc[trials["severity"] == 0.0]
    return bool((zero_severity["verdict"] == "clean").all())


def leaky_rate_by_severity(trials: pd.DataFrame) -> pd.Series:
    """Fraction of leaky-arm trials verdicted "leaky", per severity level —
    the empirical dose-response curve."""
    leaky_arm = trials.loc[trials["arm"] == "leaky"]
    return leaky_arm.groupby("severity")["verdict"].apply(lambda s: (s == "leaky").mean())
