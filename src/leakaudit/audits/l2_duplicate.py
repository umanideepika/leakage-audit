"""L2 (duplicate contamination) structural detector: does any duplicate
cluster from an M1 content-duplicate registry cross the train/test split?
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult, audit_structural_split


def audit_l2(registry: pd.DataFrame, split: pd.Series) -> StructuralAuditResult:
    return audit_structural_split(registry, split, "L2")
