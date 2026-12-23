"""L3 (group leakage) detector: does any subject have records on both sides
of the train/test split?
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult, audit_structural_split


def audit_l3(registry: pd.DataFrame, split: pd.Series) -> StructuralAuditResult:
    return audit_structural_split(registry, split, "L3")
