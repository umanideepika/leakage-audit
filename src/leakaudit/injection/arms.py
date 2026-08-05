"""Constructs the paired clean/leaky arms methodology §6.2 defines for L2 and
L3: "the split is the mechanism under test, so the arms cannot share one...
Pairing is defined one level up, at the base partition and seed — both arms
draw from the same working set with the same seed, and the split procedure
is the single thing that differs." `P_clean` is always severity 0 —
methodology §6.4's ρ = 0 self-test target — and `P_leak` is the requested
severity; both come from the same `inject_severity_split` call with the same
seed, so "the split procedure is the single thing that differs" is exact,
not approximate.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from leakaudit.injection.severity_split import InjectedSplit, inject_severity_split
from leakaudit.leakage_types import REQUIRED_GROUP_TYPE, resolve_registry_group_type


@dataclass(frozen=True)
class LeakageArms:
    leakage_type: str  # "L2" | "L3"
    seed: int
    clean_arm: InjectedSplit  # severity 0
    leaky_arm: InjectedSplit  # severity = requested


def construct_arms(
    registry: pd.DataFrame, leakage_type: str, severity: float, seed: int, test_fraction: float = 0.2
) -> LeakageArms:
    if leakage_type not in REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")

    actual_group_type = resolve_registry_group_type(registry)
    if actual_group_type != REQUIRED_GROUP_TYPE[leakage_type]:
        # Unlike audits/structural.py, this is not a legitimate "undecidable"
        # verdict to record -- there is nothing to construct arms out of, so
        # a caller error should be loud, not returned as a result object.
        raise ValueError(
            f"cannot construct {leakage_type} arms from a registry of group_type "
            f"{actual_group_type!r} (requires {REQUIRED_GROUP_TYPE[leakage_type]!r})"
        )

    clean_arm = inject_severity_split(registry, severity=0.0, seed=seed, test_fraction=test_fraction)
    leaky_arm = inject_severity_split(registry, severity=severity, seed=seed, test_fraction=test_fraction)
    return LeakageArms(leakage_type=leakage_type, seed=seed, clean_arm=clean_arm, leaky_arm=leaky_arm)
