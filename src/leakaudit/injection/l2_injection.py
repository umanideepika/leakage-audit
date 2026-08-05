"""L2 (duplicate contamination) arm construction: pairs a clean split
(severity 0) with a split at the requested duplicate-crossing severity.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.injection.arms import LeakageArms, construct_arms


def inject_l2_arms(registry: pd.DataFrame, severity: float, seed: int, test_fraction: float = 0.2) -> LeakageArms:
    return construct_arms(registry, "L2", severity, seed, test_fraction)
