"""Exact-duplicate baseline for L2: flags leakage only when byte-identical
files (same sha256) fall on both sides of the split. This is the common
"check for duplicate files" practice and misses near-duplicates. On the
Kaggle corpus those are 1,386 near-duplicate clusters covering 3,549 images
(8.07%), see docs/decisions/0001.

Returns `undecidable` for leakage types other than L2, since file identity
says nothing about subject identity.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.leakage_types import REQUIRED_GROUP_TYPE


def audit_exact_duplicate_only(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
    """`registry` must have a nullable `exact_cluster_id` column (the sha256
    cluster id from the data inventory), joined in by the caller.
    """
    if leakage_type not in REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")
    if "exact_cluster_id" not in registry.columns:
        raise ValueError("registry must carry an exact_cluster_id column for this baseline")

    if leakage_type != "L2":
        return StructuralAuditResult(leakage_type, "undecidable", len(registry), 0, 0, 0, ())

    merged = registry[["image_uid", "exact_cluster_id"]].merge(
        split.rename("fold"), left_on="image_uid", right_index=True, how="left"
    )
    if merged["fold"].isna().any():
        missing = int(merged["fold"].isna().sum())
        raise ValueError(f"{missing} registry records have no fold assignment in `split`")

    known = merged.loc[merged["exact_cluster_id"].notna()]
    if known.empty:
        return StructuralAuditResult(leakage_type, "clean", len(merged), 0, 0, 0, ())

    fold_counts = known.groupby("exact_cluster_id")["fold"].nunique()
    violating = fold_counts.loc[fold_counts > 1]
    violating_records = known.loc[known["exact_cluster_id"].isin(violating.index)]

    verdict = "leaky" if len(violating) > 0 else "clean"
    return StructuralAuditResult(
        leakage_type=leakage_type,
        verdict=verdict,
        n_records=len(merged),
        n_groups=known["exact_cluster_id"].nunique(),
        n_violating_groups=len(violating),
        n_violating_records=len(violating_records),
        violating_group_ids=tuple(sorted(violating.index)[:20]),
    )
