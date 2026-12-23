"""Per-record identity registry: maps each record to the group that must not
be split across train and test.

The two datasets carry different kinds of identity, recorded in `group_type`:

- OASIS-1 has a real subject id, parsed from the session folder name during
  inventory. It is validated and repackaged, not inferred.
- The Kaggle corpus ships no patient id. Its exact and near-duplicate
  clusters give a content identity used for L2. A duplicate cluster does not
  mean "same patient", so it is labeled `content_duplicate`, not `subject`.
  Recovered subject ids for Kaggle are handled by
  `build_kaggle_subject_identity`.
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
    """group_id = subject_id, so all of a subject's acquisitions share a group."""
    if imaging_inventory.empty:
        return pd.DataFrame(columns=IDENTITY_REGISTRY_COLUMNS)

    df = imaging_inventory[["image_uid", "dataset_digest", "subject_id"]].copy()
    df = df.rename(columns={"subject_id": "group_id"})
    df["dataset_name"] = dataset_name
    df["group_type"] = "subject"
    return _finalize(df)


def build_kaggle_identity(inventory: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """group_id is `near_dup_cluster_id`, else `exact_cluster_id`, else the
    record's own `image_uid`.

    Exact duplicates decode to identical pixels, so they always share a
    near-duplicate cluster and no union-find over the two relations is
    needed. `check_exact_nested_in_near` verifies this on the data.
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
    """Kaggle subject registry from recovered OASIS-1 subject ids
    (`subject_assignments.csv`; see decision 0003).

    The ids are reconstructed, not shipped with the data; `subject_source`
    records how each was obtained. Images with no recovered subject become
    singleton groups, which can never cross a split, so L3 counts from this
    registry are a lower bound on true patient leakage.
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
