"""Exact and near-duplicate clustering over a Kaggle-style image inventory.

Two tiers: exact byte match (`sha256`) and exact perceptual-hash match
(`dhash256`). Threshold-based fuzzy clustering lives in
`identity.fuzzy_clusters`.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.data.schema import DUPLICATE_CLUSTER_COLUMNS


def _cluster_by_column(df: pd.DataFrame, hash_column: str, cluster_type: str) -> tuple[pd.Series, pd.DataFrame]:
    """Group rows sharing a value in `hash_column` into clusters of size >= 2.

    Returns (per-row cluster_id Series aligned to df.index, cluster summary).
    """
    known = df.loc[df[hash_column].notna()]
    sizes = known.groupby(hash_column)[hash_column].transform("size")
    dup_hashes = sorted(known.loc[sizes > 1, hash_column].unique())
    cluster_id_map = {h: f"{cluster_type}-{i:06d}" for i, h in enumerate(dup_hashes)}

    cluster_id = df[hash_column].map(cluster_id_map)

    summary_rows = []
    for value, cluster_id_str in cluster_id_map.items():
        members = df[df[hash_column] == value]
        class_labels = sorted(members["class_label"].unique())
        summary_rows.append(
            {
                "cluster_id": cluster_id_str,
                "cluster_type": cluster_type,
                "member_count": len(members),
                "class_labels": ",".join(class_labels),
                "spans_multiple_classes": len(class_labels) > 1,
            }
        )
    summary = pd.DataFrame.from_records(summary_rows, columns=list(DUPLICATE_CLUSTER_COLUMNS))
    return cluster_id, summary


def compute_duplicate_clusters(inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add `exact_cluster_id` and `near_dup_cluster_id` to a copy of `inventory`.

    Returns (inventory_with_clusters, cluster_summary). Each exact cluster is
    contained in a near-duplicate cluster, since identical bytes give
    identical pixels.
    """
    df = inventory.copy()
    exact_ids, exact_summary = _cluster_by_column(df, "sha256", "exact")
    near_ids, near_summary = _cluster_by_column(df, "dhash256", "near")
    df["exact_cluster_id"] = exact_ids
    df["near_dup_cluster_id"] = near_ids
    clusters = pd.concat([exact_summary, near_summary], ignore_index=True)
    return df, clusters
