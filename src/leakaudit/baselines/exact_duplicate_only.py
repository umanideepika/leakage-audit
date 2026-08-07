"""A heuristic L2 baseline: flags leakage only when two records are exact
byte-for-byte duplicates (matching `sha256`), the common "check for
duplicate files across train/test" practice, blind to near-duplicates
entirely. This is meaningfully weaker than LeakAudit's own L2 detector,
whose `group_id` (M1's content-duplicate registry) coalesces near-duplicate
clusters with exact ones — M0's own validated corpus statistics put the gap
at 8.07% of the Kaggle corpus (1,386 near-duplicate clusters covering 3,549
images, `docs/decisions/0001`) that this baseline cannot see at all.

Only meaningful for L2: "exact file duplicate" carries no relationship to
subject identity, so this baseline is `undecidable` for any other type,
mirroring `audit_structural_split`'s own discipline of refusing rather than
guessing.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.audits.structural import StructuralAuditResult
from leakaudit.leakage_types import REQUIRED_GROUP_TYPE


def audit_exact_duplicate_only(registry: pd.DataFrame, split: pd.Series, leakage_type: str) -> StructuralAuditResult:
    """`registry` must carry an `exact_cluster_id` column (nullable) — the
    raw sha256-based exact-duplicate cluster id from M0's inventory, joined
    in by the caller; this baseline never computes hashes itself.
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
