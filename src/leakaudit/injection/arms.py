"""Paired clean/leaky arms for L2 and L3 injection.

Both arms are built by `inject_severity_split` from the same registry and
seed. The clean arm uses severity 0 and the leaky arm uses the requested
severity, so the split is the only thing that differs between them.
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
        # Unlike detection, there is no "undecidable" result here: nothing to
        # build arms from, so treat it as a caller error.
        raise ValueError(
            f"cannot construct {leakage_type} arms from a registry of group_type "
            f"{actual_group_type!r} (requires {REQUIRED_GROUP_TYPE[leakage_type]!r})"
        )

    clean_arm = inject_severity_split(registry, severity=0.0, seed=seed, test_fraction=test_fraction)
    leaky_arm = inject_severity_split(registry, severity=severity, seed=seed, test_fraction=test_fraction)
    return LeakageArms(leakage_type=leakage_type, seed=seed, clean_arm=clean_arm, leaky_arm=leaky_arm)
