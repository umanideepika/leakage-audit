"""Dose-response validation of the injection harness.

Each injected split is checked with `audits.structural.audit_structural_split`,
the same detector used on real splits. At ρ = 0 both arms must come out
clean; otherwise the clean/leaky comparison is confounded.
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
    """True iff every severity-0 trial (both arms) is verdicted "clean".

    At ρ = 0 the leaky arm uses the same split procedure as the clean arm, so
    any difference indicates a bug in the harness.
    """
    zero_severity = trials.loc[trials["severity"] == 0.0]
    return bool((zero_severity["verdict"] == "clean").all())


def leaky_rate_by_severity(trials: pd.DataFrame) -> pd.Series:
    """Fraction of leaky-arm trials verdicted "leaky" at each severity."""
    leaky_arm = trials.loc[trials["arm"] == "leaky"]
    return leaky_arm.groupby("severity")["verdict"].apply(lambda s: (s == "leaky").mean())
