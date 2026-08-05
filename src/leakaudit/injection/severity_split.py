"""Severity-parameterized split injection (methodology §6.2, §6.4): the
mechanism that constructs a train/test split with a controlled, continuous
severity ρ ∈ [0, 1] of group-crossing violation — the dose-response knob
methodology §5 defines for L2 ("fraction of test rows with a train
duplicate") and L3 ("fraction of groups spanning folds"), the two leakage
types whose severity is a property of split construction relative to an M1
identity registry, and therefore the only two injectable without
`features/`, `models/`, or `evaluation/`.

ρ is the fraction of *eligible* (size > 1) groups deliberately violated: for
each such group, members are shuffled and split so that at least one lands on
each side of the boundary. Singleton groups can never be violated — there is
nothing to split — and are always packed whole, exactly like every
un-violated eligible group, reusing `splits.strategies`'s
`_greedily_pack_groups_to_target` rather than a second copy of the same
bin-packing logic.

At ρ = 0, no group is deliberately violated, so this reduces exactly to
`grouped_split`'s guarantee: methodology §6.4's mandatory self-test ("ρ = 0
must reproduce the clean arm within noise") is a structural property here,
not an empirical hope. `injection.validate_injection` checks it against real
data rather than only asserting it in this docstring.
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
    # `construct_arms` already checks this before calling in, but this
    # function is itself a public, directly-importable entry point -- a
    # caller that bypasses `construct_arms` must not silently get a record
    # that always defaults to "train" regardless of requested severity.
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

    # Vectorized throughout: `.get_group()` in a per-group loop over tens of
    # thousands of groups (Kaggle has ~41,800, most of them singletons) does
    # a fresh sub-frame construction on every call and does not scale --
    # confirmed by this implementation stalling on the real Kaggle corpus.
    # The Python-level loop below is bounded by `violated_groups`, which is
    # always small (at most the number of *eligible*, i.e. multi-member,
    # groups -- 1,386 for Kaggle even at severity=1.0), never by the full
    # group count.
    fold = pd.Series("train", index=registry.index, dtype=object)
    test_records_from_violated = 0

    violated_mask = registry["group_id"].isin(violated_groups)
    if violated_mask.any():
        violated_df = registry.loc[violated_mask, ["group_id"]].copy()
        violated_df = violated_df.iloc[rng.permutation(len(violated_df))]
        violated_df["_rank_in_group"] = violated_df.groupby("group_id").cumcount()

        # 1 <= k <= size-1: guarantees both sides non-empty regardless of
        # group size, varied per group and seed rather than fixed at 1.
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
