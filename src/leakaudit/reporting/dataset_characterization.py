"""Fig. 1 — Kaggle Alzheimer's 4-class corpus duplicate structure.

Reads only `data/processed/kaggle_alzheimer_4class/inventory.csv` (M0's
already-verified, committed inventory). Computes no new statistic beyond
counting already-assigned `exact_cluster_id`/`near_dup_cluster_id` values.

**Question answered:** how much redundant content does the benchmark
corpus this project's L2 (duplicate-contamination) results are measured on
actually contain, and how is it split between byte-identical and
merely-similar copies?

**Where it belongs:** Methods / Data section, alongside Table 1 (dataset
characteristics) — this is the figure a reader needs before any L2 result
(baseline comparison, structural detector validation) can be interpreted,
since every one of those results is measuring sensitivity to exactly this
structure.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.reporting.style import COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve


def generate() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    root = find_repo_root()
    inventory = pd.read_csv(resolve("data/processed/kaggle_alzheimer_4class/inventory.csv", root))

    total = len(inventory)
    n_exact_clusters = inventory["exact_cluster_id"].dropna().nunique()
    n_exact_records = int(inventory["exact_cluster_id"].notna().sum())
    n_near_clusters = inventory["near_dup_cluster_id"].dropna().nunique()
    n_near_records = int(inventory["near_dup_cluster_id"].notna().sum())
    n_unique = total - n_near_records  # near_dup_cluster_id is a superset of exact-duplicate records

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    ax = axes[0]
    categories = ["Unique\n(no duplicate)", "Near-duplicate\n(not byte-identical)", "Exact duplicate\n(byte-identical)"]
    counts = [n_unique, n_near_records - n_exact_records, n_exact_records]
    colors = [COLORS["grey"], COLORS["sky_blue"], COLORS["vermillion"]]
    bars = ax.bar(categories, counts, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(top=total * 3)  # headroom for labels; linear scale here would make the small bars unreadable
    ax.set_ylabel("Number of images (log scale)")
    ax.set_title(f"Image-level redundancy (N = {total:,})")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, count * 1.15, f"{count:,}\n({100*count/total:.1f}%)", ha="center"
        )

    ax = axes[1]
    cluster_categories = ["Near-duplicate\nclusters", "Exact-duplicate\nclusters"]
    cluster_counts = [n_near_clusters, n_exact_clusters]
    ax.bar(cluster_categories, cluster_counts, color=[COLORS["sky_blue"], COLORS["vermillion"]])
    ax.set_ylabel("Number of clusters")
    ax.set_title("Duplicate cluster counts")
    for i, count in enumerate(cluster_counts):
        ax.text(i, count + 15, f"{count:,}", ha="center")

    fig.suptitle("Kaggle Alzheimer's 4-class corpus: measured duplicate structure")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    savefig(fig, 1, "kaggle-duplicate-structure")

    print(
        f"fig01: total={total} exact_clusters={n_exact_clusters} exact_records={n_exact_records} "
        f"near_clusters={n_near_clusters} near_records={n_near_records} ({100*n_near_records/total:.2f}%)"
    )


if __name__ == "__main__":
    generate()
