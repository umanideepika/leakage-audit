"""Builds the per-record identity registry each dataset needs for partition
safety: the mapping from every record to the entity that must never be split
across a train/test boundary.

The two datasets reconstruct genuinely different kinds of identity, and this
module keeps them labeled as such rather than producing one column that
silently means two different things depending on which dataset it came from:

- **OASIS-1** has an explicit *subject* identity (methodology §5 L3): the
  cohort's real grouping key, already derived in M0 (`scan_oasis.py`) from the
  session folder name. Nothing is inferred here — this module validates and
  repackages a value that already exists.
- The **Kaggle** corpus has no patient identifier at all, and this module does
  not manufacture one — methodology §5/§8 already settled that Kaggle is
  `undecidable` for L3, and that finding is frozen. What Kaggle does have is
  measured duplicate structure (M0's exact- and near-duplicate clusters), and
  the connected-component closure over that structure gives a *content*
  identity: the entity that must not cross a split for the corpus's actual
  role, per methodology §6.5 — L2 detector evaluation, not a reference-set
  grouping key (§6.5 is explicit that Kaggle "hosts no reference set").
  Treating a duplicate cluster as if it meant "same patient" would misuse this
  registry in exactly the way the frozen methodology does not license, hence
  the separate `group_type` label.
"""

from __future__ import annotations

import pandas as pd

IDENTITY_REGISTRY_COLUMNS = (
    "image_uid",
    "dataset_name",
    "dataset_digest",
    "group_id",
    "group_type",  # "subject" | "content_duplicate"
    "group_size",
    "is_singleton",
)


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    sizes = df.groupby("group_id")["image_uid"].transform("size")
    df["group_size"] = sizes
    df["is_singleton"] = sizes == 1
    return df[list(IDENTITY_REGISTRY_COLUMNS)]


def build_oasis_identity(imaging_inventory: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """group_id = subject_id. A subject's four acquisitions (or however many
    are present — methodology §5 notes not every session has four) all land
    in the same group by construction, since they share one subject_id.
    """
    if imaging_inventory.empty:
        return pd.DataFrame(columns=IDENTITY_REGISTRY_COLUMNS)

    df = imaging_inventory[["image_uid", "dataset_digest", "subject_id"]].copy()
    df = df.rename(columns={"subject_id": "group_id"})
    df["dataset_name"] = dataset_name
    df["group_type"] = "subject"
    return _finalize(df)


def build_kaggle_identity(inventory: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """group_id coalesces `near_dup_cluster_id`, then `exact_cluster_id`, then
    the record's own `image_uid` for anything in neither cluster.

    Coalescing onto the near-duplicate cluster alone is sufficient — not an
    approximation — because `sha256` and `dhash256` are both pure functions of
    a file's decoded bytes: two exact duplicates necessarily decode to
    identical pixels and therefore land in the same near-duplicate cluster
    too. So `near_dup_cluster_id` already is the connected-component closure
    over "exact-duplicate or near-duplicate"; no union-find over the two
    relations is needed. `validate_identity.py`'s `check_exact_nested_in_near`
    checks this property empirically rather than only asserting it here.
    """
    if inventory.empty:
        return pd.DataFrame(columns=IDENTITY_REGISTRY_COLUMNS)

    df = inventory[["image_uid", "dataset_digest", "exact_cluster_id", "near_dup_cluster_id"]].copy()
    df["group_id"] = df["near_dup_cluster_id"].fillna(df["exact_cluster_id"]).fillna(df["image_uid"])
    df["dataset_name"] = dataset_name
    df["group_type"] = "content_duplicate"
    return _finalize(df)


def build_kaggle_subject_identity(
    assignments: pd.DataFrame, inventory: pd.DataFrame, dataset_name: str
) -> pd.DataFrame:
    """Subject registry for Kaggle from *recovered* OASIS-1 subject ids
    (`subject_assignments.csv`; decision 0003).

    group_type is "subject" so the L3 detector accepts it, but the ids are
    reconstructed, not shipped: see `subject_source` in the assignments
    table for how each was obtained. Images with no recovered subject become
    their own singleton group (group_id = image_uid). A singleton can never
    cross a split, so every L3 count computed from this registry is a LOWER
    bound on true patient leakage.
    """
    if assignments["image_uid"].duplicated().any():
        raise ValueError("assignments must have one row per image_uid")
    df = inventory[["image_uid", "dataset_digest"]].merge(
        assignments[["image_uid", "subject_id"]], on="image_uid", how="left"
    )
    df["group_id"] = df["subject_id"].fillna(df["image_uid"])
    df["dataset_name"] = dataset_name
    df["group_type"] = "subject"
    return _finalize(df.drop(columns="subject_id"))
