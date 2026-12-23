"""Train/test splits with a controlled severity ρ ∈ [0, 1] of group leakage.

ρ is the fraction of eligible (size > 1) groups that are split across the
boundary, with at least one member on each side. Singleton groups and
unviolated groups are kept whole and packed into test with
`_greedily_pack_groups_to_target`. Applies to L2 (duplicate groups) and L3
(subject groups).

At ρ = 0 no group is split, so the result has the same guarantee as
`grouped_split`. `injection.validate_injection` checks this on real data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leakaudit.leakage_types import validate_group_id_present
from leakaudit.splits.strategies import _greedily_pack_groups_to_target


@dataclass(frozen=True)
class InjectedSplit:
    fold: pd.Series
    requested_severity: float
    achieved_severity: float | None  # None when there are no eligible groups to violate at all
    n_eligible_groups: int
    n_violated_groups: int
    n_records: int
    test_fraction_achieved: float


def inject_severity_split(
    registry: pd.DataFrame, severity: float, seed: int, test_fraction: float = 0.2
) -> InjectedSplit:
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if registry.empty:
        raise ValueError("cannot inject a split into an empty registry")
    # Also checked in `construct_arms`, repeated here for direct callers.
    validate_group_id_present(registry)

    rng = np.random.default_rng(seed)
    sizes = registry.groupby("group_id").size()
    total_records = int(sizes.sum())
    target_test_records = total_records * test_fraction

    eligible = sizes.loc[sizes > 1].index.to_numpy(dtype=object)
    singletons = sizes.loc[sizes == 1].index.to_numpy(dtype=object)

    shuffled_eligible = eligible.copy()
    rng.shuffle(shuffled_eligible)
    n_violated = round(len(shuffled_eligible) * severity)
    violated_groups = shuffled_eligible[:n_violated]
    whole_eligible_groups = shuffled_eligible[n_violated:]

    # Vectorized: a per-group `.get_group()` loop is too slow on Kaggle's
    # ~41,800 groups. The only Python loop is over violated groups, which is
    # bounded by the eligible count (1,386 for Kaggle).
    fold = pd.Series("train", index=registry.index, dtype=object)
    test_records_from_violated = 0

    violated_mask = registry["group_id"].isin(violated_groups)
    if violated_mask.any():
        violated_df = registry.loc[violated_mask, ["group_id"]].copy()
        violated_df = violated_df.iloc[rng.permutation(len(violated_df))]
        violated_df["_rank_in_group"] = violated_df.groupby("group_id").cumcount()

        # 1 <= k <= size-1 keeps both sides non-empty; k varies per group.
        k_by_group = {gid: int(rng.integers(1, int(sizes[gid]))) for gid in violated_groups}
        violated_df["_k"] = violated_df["group_id"].map(k_by_group)

        violated_fold = np.where(violated_df["_rank_in_group"] < violated_df["_k"], "test", "train")
        fold.loc[violated_df.index] = violated_fold
        test_records_from_violated = int((violated_fold == "test").sum())

    whole_group_ids = np.concatenate([whole_eligible_groups, singletons]).astype(object)
    remaining_target = max(0.0, target_test_records - test_records_from_violated)
    test_groups = _greedily_pack_groups_to_target(sizes, rng, remaining_target, group_ids=whole_group_ids)

    whole_mask = registry["group_id"].isin(whole_group_ids)
    fold.loc[whole_mask] = np.where(registry.loc[whole_mask, "group_id"].isin(test_groups), "test", "train")

    fold.index = registry["image_uid"].to_numpy()
    fold.name = "fold"

    n_eligible = len(eligible)
    return InjectedSplit(
        fold=fold,
        requested_severity=severity,
        achieved_severity=(n_violated / n_eligible) if n_eligible > 0 else None,
        n_eligible_groups=n_eligible,
        n_violated_groups=int(n_violated),
        n_records=total_records,
        test_fraction_achieved=float((fold == "test").mean()),
    )
