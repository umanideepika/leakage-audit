"""Split strategies: random (ignores entity structure — the naive baseline
that serves as the positive control for the structural leakage detectors in
`leakaudit.audits`) and grouped (respects the M1 identity registry's
`group_id` — the corresponding clean arm, by construction).

Temporal splitting is not implemented: L4 is out of scope for the frozen
benchmark (methodology §3), and neither dataset has a temporal key.

Every function takes an explicit seed and builds its own generator — no
function here reads a global RNG (`src/README.md` rule 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def random_split(image_uids: list[str], seed: int, test_fraction: float = 0.2) -> pd.Series:
    """A record-level random split, indifferent to any entity structure —
    the split a naive pipeline would produce. Nothing here prevents a
    duplicate or a subject's records from landing on both sides, which is
    exactly what makes it the leaky arm for structural L2/L3 detection.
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
    """Shuffle `group_ids` (or every group in `sizes` if not given) and add
    whole groups to a "test" set until `target_test_records` is reached.
    Never splits a group -- the caller decides which groups are even
    eligible to be considered here by restricting `group_ids`. Shared by
    `grouped_split` (packs every group) and `injection.severity_split`
    (packs only the groups it did not already deliberately violate).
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
    """A group-aware split: whole groups (by `group_id`) are assigned to
    train or test, never split across the boundary. Groups are shuffled and
    greedily assigned to test until the target fraction of *records* (not
    groups) is reached, since group sizes vary widely (methodology §5 — a
    Kaggle duplicate cluster ranges up to 18 members; an OASIS subject, 3-4).

    This is the clean arm for the structural detectors: by construction it
    cannot trigger a finding for the identity `registry` represents.
    """
    rng = np.random.default_rng(seed)
    sizes = registry.groupby("group_id").size()
    target_test = int(sizes.sum()) * test_fraction
    test_groups = _greedily_pack_groups_to_target(sizes, rng, target_test)

    fold_values = np.where(registry["group_id"].isin(test_groups), "test", "train")
    return pd.Series(fold_values, index=registry["image_uid"].to_numpy(), name="fold")
