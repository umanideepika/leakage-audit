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

# Which M1 group_type each leakage type requires. A mismatch — e.g. asking
# for L3 (subject) leakage against Kaggle's content-duplicate registry —
# returns "undecidable" rather than a computed answer, which is what keeps
# methodology §5/§8's frozen "Kaggle is undecidable for L3" finding true of
# the detector's behavior, not just of the prose.
_REQUIRED_GROUP_TYPE = {"L2": "content_duplicate", "L3": "subject"}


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
    if leakage_type not in _REQUIRED_GROUP_TYPE:
        raise ValueError(f"unknown leakage_type: {leakage_type!r}")

    if registry.empty:
        # No rows means no group_type to check against -- conservatively
        # undecidable, not vacuously "clean".
        return StructuralAuditResult(leakage_type, "undecidable", 0, 0, 0, 0, ())

    if registry["group_id"].isna().any():
        # groupby() silently drops null keys below -- an unguarded null
        # group_id would let that record cross the split with no violation
        # ever recorded against it, a silent false negative rather than a
        # visible failure.
        n_missing = int(registry["group_id"].isna().sum())
        raise ValueError(f"{n_missing} registry records have a null group_id")

    distinct_group_types = registry["group_type"].unique()
    if len(distinct_group_types) > 1:
        # Trusting row 0 alone here would silently apply one dataset's
        # decidability verdict to another dataset's rows if a caller ever
        # merged registries -- loud failure instead of a wrong conclusion.
        raise ValueError(f"registry has more than one group_type: {sorted(distinct_group_types)}")

    actual_group_type = distinct_group_types[0]
    if actual_group_type != _REQUIRED_GROUP_TYPE[leakage_type]:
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
