"""Trivial baselines: always-clean and always-leaky detectors. They set the
floor a real detector must beat on the negative and positive controls.

Both use the `audit_structural_split` signature, so they run through
`run_detector_validation` via its `detector_fn` argument.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.leakage_types import REQUIRED_GROUP_TYPE, resolve_registry_group_type


def _resolved_size(registry: pd.DataFrame, leakage_type: str) -> tuple[int, str | None]:
    """Apply the same undecidable conditions as audit_structural_split, so the
    baselines abstain on exactly the inputs the real detector does.
    """
    if leakage_type not in REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")
    group_type = resolve_registry_group_type(registry)
    return len(registry), group_type


def audit_always_clean(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
    n_records, group_type = _resolved_size(registry, leakage_type)
    if group_type is None or group_type != REQUIRED_GROUP_TYPE[leakage_type]:
        return StructuralAuditResult(leakage_type, "undecidable", n_records, 0, 0, 0, ())
    return StructuralAuditResult(leakage_type, "clean", n_records, 0, 0, 0, ())


def audit_always_leaky(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
    n_records, group_type = _resolved_size(registry, leakage_type)
    if group_type is None or group_type != REQUIRED_GROUP_TYPE[leakage_type]:
        return StructuralAuditResult(leakage_type, "undecidable", n_records, 0, 0, 0, ())
    return StructuralAuditResult(leakage_type, "leaky", n_records, 0, 0, 0, ())
