"""Split strategies.

`random_split` ignores entity structure and is the leaky baseline for the
structural detectors. `grouped_split` keeps each identity-registry group on
one side and is the clean arm. Temporal splits are not implemented: L4 is out
of scope and neither dataset has a time key. Every function takes an
explicit seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_split(image_uids: list[str], seed: int, test_fraction: float = 0.2) -> pd.Series:
    """Record-level random split, as a naive pipeline would produce.

    Duplicates and a subject's scans can land on both sides.
    """
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.array(image_uids, dtype=object))
    n_test = round(len(shuffled) * test_fraction)
    test_ids = set(shuffled[:n_test].tolist())
    return pd.Series(
        ["test" if uid in test_ids else "train" for uid in image_uids],
        index=list(image_uids),
        name="fold",
    )


def _greedily_pack_groups_to_target(
    sizes: pd.Series,
    rng: np.random.Generator,
    target_test_records: float,
    group_ids: np.ndarray | None = None,
) -> set:
    """Shuffle groups and add whole groups to test until `target_test_records`.

    `group_ids` restricts which groups are considered (default: all groups in
    `sizes`). Used by `grouped_split` and `injection.severity_split`.
    """
    ids = group_ids if group_ids is not None else sizes.index.to_numpy(dtype=object)
    ids = ids.copy()
    rng.shuffle(ids)

    test_groups: set = set()
    running = 0
    for gid in ids:
        if running >= target_test_records:
            break
        test_groups.add(gid)
        running += int(sizes[gid])
    return test_groups


def grouped_split(registry: pd.DataFrame, seed: int, test_fraction: float = 0.2) -> pd.Series:
    """Group-aware split: each `group_id` goes entirely to train or test.

    The test fraction is measured in records, not groups, because group sizes
    vary (Kaggle duplicate clusters reach 18 members, OASIS subjects have 3-4).
    """
    rng = np.random.default_rng(seed)
    sizes = registry.groupby("group_id").size()
    target_test = int(sizes.sum()) * test_fraction
    test_groups = _greedily_pack_groups_to_target(sizes, rng, target_test)

    fold_values = np.where(registry["group_id"].isin(test_groups), "test", "train")
    return pd.Series(fold_values, index=registry["image_uid"].to_numpy(), name="fold")


def stratified_grouped_split(
    registry: pd.DataFrame, strata: pd.Series, seed: int, test_fraction: float = 0.2
) -> pd.Series:
    """Group-aware split that also preserves class balance.

    Groups are packed into test separately within each stratum (for example,
    diagnosis class). A stratum with only one group stays in train so the
    class is still learnable. `strata` is indexed by group_id and must cover
    every group.
    """
    rng = np.random.default_rng(seed)
    sizes = registry.groupby("group_id").size()
    missing = set(sizes.index) - set(strata.index)
    if missing:
        raise ValueError(f"{len(missing)} group(s) have no stratum, e.g. {sorted(missing)[:3]}")
    test_groups: set = set()
    for stratum in sorted(strata.loc[sizes.index].unique(), key=str):
        ids = np.array(sorted(g for g in sizes.index if strata[g] == stratum), dtype=object)
        if len(ids) < 2:
            continue
        chosen = _greedily_pack_groups_to_target(sizes, rng, sizes[ids].sum() * test_fraction, group_ids=ids)
        if len(chosen) == len(ids):  # never move a whole stratum to test
            chosen.discard(sorted(chosen, key=str)[0])
        test_groups |= chosen
    fold_values = np.where(registry["group_id"].isin(test_groups), "test", "train")
    return pd.Series(fold_values, index=registry["image_uid"].to_numpy(), name="fold")
