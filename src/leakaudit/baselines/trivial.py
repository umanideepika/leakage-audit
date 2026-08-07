"""The two trivial baselines methodology §7.2 requires and that this
project's own peer review found missing: "A detector is only credible if it
has been run against pipelines whose ground truth we control ... A detection
rate reported without a baseline is not a result." An always-clean detector
fixes the floor a real detector must clear on the negative-control side; an
always-leaky detector is the symmetric floor on the positive-control side.

Both share `audit_structural_split`'s exact call shape — `(registry, split,
leakage_type) -> StructuralAuditResult` — so they run through the unmodified
`audits.validate_detector.run_detector_validation` harness via its
`detector_fn` parameter, not a second harness.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.leakage_types import REQUIRED_GROUP_TYPE, resolve_registry_group_type


def _resolved_size(registry: pd.DataFrame, leakage_type: str) -> tuple[int, str | None]:
    """Mirrors audit_structural_split's own undecidable conditions, so a
    baseline is undecidable on exactly the same inputs the real detector is
    -- a trivial baseline must not look artificially more capable than the
    real detector by skipping a check the real detector performs.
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
