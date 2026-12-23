"""Structural leakage detector: decides leakage from split indices and
entity identity alone, with no model fit.

L2 and L3 reduce to the same question, "does any entity have records on both
sides of the split?", where the entity is a duplicate cluster (L2) or a
subject (L3). `l2_duplicate.py` and `l3_group.py` are thin wrappers. The
answer is a yes/no verdict, so no confidence interval is attached.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from leakaudit.leakage_types import REQUIRED_GROUP_TYPE, resolve_registry_group_type


@dataclass(frozen=True)
class StructuralAuditResult:
    leakage_type: str  # "L2" | "L3"
    verdict: str  # "leaky" | "clean" | "undecidable"
    n_records: int
    n_groups: int
    n_violating_groups: int
    n_violating_records: int
    violating_group_ids: tuple = field(default_factory=tuple)


def audit_structural_split(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
    """Check whether any group in `registry` spans more than one fold.

    `registry` is an identity registry (image_uid, group_id, group_type, ...).
    `split` is a Series of fold labels indexed by image_uid; two or more folds
    are supported. Returns `undecidable` when the registry's group type does
    not match the leakage type.
    """
    if leakage_type not in REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")

    actual_group_type = resolve_registry_group_type(registry)
    if actual_group_type is None:
        # Empty registry: report undecidable rather than a vacuous "clean".
        return StructuralAuditResult(leakage_type, "undecidable", 0, 0, 0, 0, ())

    if actual_group_type != REQUIRED_GROUP_TYPE[leakage_type]:
        return StructuralAuditResult(leakage_type, "undecidable", len(registry), 0, 0, 0, ())

    merged = registry[["image_uid", "group_id"]].merge(
        split.rename("fold"), left_on="image_uid", right_index=True, how="left"
    )
    if merged["fold"].isna().any():
        missing = int(merged["fold"].isna().sum())
        raise ValueError(f"{missing} registry records have no fold assignment in `split`")

    fold_counts = merged.groupby("group_id")["fold"].nunique()
    violating = fold_counts.loc[fold_counts > 1]
    violating_records = merged.loc[merged["group_id"].isin(violating.index)]

    verdict = "leaky" if len(violating) > 0 else "clean"
    return StructuralAuditResult(
        leakage_type=leakage_type,
        verdict=verdict,
        n_records=len(merged),
        n_groups=merged["group_id"].nunique(),
        n_violating_groups=len(violating),
        n_violating_records=len(violating_records),
        violating_group_ids=tuple(sorted(violating.index)[:20]),
    )
