"""The "Structural" detector family (methodology §7.1): decides leakage from
split indices and entity identity alone — no model fit required. The frozen
methodology lists L2 and L3 under one shared mechanism ("split indices,
subject keys, content hashes"), and they really are one mechanism here: "does
any entity's records land on both sides of the split?" `l2_duplicate.py` and
`l3_group.py` are the type-specific entry points this module is called
through, satisfying `src/README.md`'s "one module per leakage type"
convention without duplicating the logic itself.

Structural detectors are decidable, per methodology §7.1: "they inspect what
happened and answer yes or no" — no confidence interval is attached here,
unlike the statistical/behavioral families.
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
    """`registry`: an M1 identity registry (image_uid, group_id, group_type,
    ...). `split`: a Series indexed by image_uid, values are fold labels
    (e.g. "train"/"test"); any number of folds >= 2 is supported.
    """
    if leakage_type not in REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")

    actual_group_type = resolve_registry_group_type(registry)
    if actual_group_type is None:
        # No rows means no group_type to check against -- conservatively
        # undecidable, not vacuously "clean".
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
