"""Propagate OASIS subject ids from directly cross-linked Kaggle images to
the rest of their fuzzy content cluster, and measure how pure those clusters
are while doing it.

Only the 176x208 Kaggle originals can be matched to an OASIS slice directly
(`oasis_crosslink.py`). The ~37,600 augmented copies are resampled, rotated
or otherwise altered and cannot be. They can inherit a subject through the
fuzzy near-duplicate clusters (`fuzzy_clusters.py`) if a cluster contains a
linked original.

Two propagation modes:

  "one_hop" (default): an unlinked image inherits a subject only if it has a
      confirmed fuzzy edge *directly* to a linked image of that subject, the
      two are in the same fuzzy cluster, and that cluster has at most
      `max_cluster_size` members. Images adjacent to linked images of two
      different subjects are `conflict` and get nothing.
  "cluster": every member of a fuzzy cluster whose linked members all share
      one subject inherits it (transitive). Kept for comparison only.

Why one-hop is the default (measured on OASIS-1 disc 1, 2026-11-15): with
whole-cluster propagation, only 81.5% of 809 propagated images carried the
class their subject's CDR implies. The errors came from 6 large, chained
clusters (up to 114 images) that mixed classes. One-hop with
max_cluster_size=20 propagated 534 images at 99.25% agreement. The cap of 20
is the pre-existing `max_expected_cluster_size`, not a new tuned value. But
the choice between modes WAS made by looking at label agreement on disc 1,
so disc 1 is a tuning set for this rule; held-out subjects (discs 2-12) must
be used to report its precision.

Conflicts are never resolved by majority vote: an image whose neighbours
span two subjects is evidence of a false merge, and assigning either
subject would be a guess.

The same data gives a ground-truth purity measurement for the fuzzy
clusters on real images: among clusters with >= 2 directly linked members,
the fraction that contain exactly one subject.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SUBJECT_COLUMNS = (
    "image_uid",
    "fuzzy_cluster_id",
    "subject_id",
    "subject_source",  # "direct" | "propagated" | "conflict" | "unresolved"
    "cluster_n_linked_subjects",
)


@dataclass(frozen=True)
class PropagationResult:
    assignments: pd.DataFrame  # SUBJECT_COLUMNS, one row per clustered image
    cluster_report: pd.DataFrame  # one row per cluster with >= 1 linked member
    summary: dict


def _one_hop_subjects(
    pairs: pd.DataFrame, cluster_of: pd.Series, cluster_size: pd.Series, link: pd.Series, max_cluster_size: int
) -> pd.DataFrame:
    """For every unlinked image with a confirmed, same-cluster edge to a
    linked image (cluster size <= cap): the distinct neighbouring subjects."""
    confirmed = pairs[pairs["passes_confirmation"].astype(bool)]
    a, b = confirmed["image_uid_a"], confirmed["image_uid_b"]
    edges = pd.concat(
        [pd.DataFrame({"u": a.values, "v": b.values}), pd.DataFrame({"u": b.values, "v": a.values})],
        ignore_index=True,
    )
    edges = edges[~edges["u"].isin(link.index) & edges["v"].isin(link.index)]
    edges = edges[edges["u"].map(cluster_of) == edges["v"].map(cluster_of)]
    edges = edges[edges["u"].map(cluster_of).map(cluster_size) <= max_cluster_size]
    edges = edges.assign(subject=edges["v"].map(link))
    return edges.groupby("u")["subject"].agg(n_subjects="nunique", subject="first")


def propagate_subjects(
    clusters: pd.DataFrame,
    crosslink: pd.DataFrame,
    pairs: pd.DataFrame | None = None,
    mode: str = "one_hop",
    max_cluster_size: int = 20,
) -> PropagationResult:
    """`clusters`: image_uid, fuzzy_cluster_id (every image, singletons
    included). `crosslink`: image_uid, linked (bool), linked_subject_id.
    `pairs`: confirmed fuzzy edges (image_uid_a, image_uid_b,
    passes_confirmation), required for mode="one_hop"."""
    if mode not in ("one_hop", "cluster"):
        raise ValueError(f"mode must be 'one_hop' or 'cluster', got {mode!r}")
    required = [
        ("clusters", clusters, ("image_uid", "fuzzy_cluster_id")),
        ("crosslink", crosslink, ("image_uid", "linked", "linked_subject_id")),
    ]
    if mode == "one_hop":
        if pairs is None:
            raise ValueError("mode='one_hop' needs the confirmed fuzzy pairs table")
        required.append(("pairs", pairs, ("image_uid_a", "image_uid_b", "passes_confirmation")))
    for name, df, cols in required:
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f"{name} is missing columns {sorted(missing)}")
    if clusters["image_uid"].duplicated().any():
        raise ValueError("clusters must have exactly one row per image_uid")

    direct = crosslink.loc[crosslink["linked"].astype(bool), ["image_uid", "linked_subject_id"]]
    df = clusters[["image_uid", "fuzzy_cluster_id"]].merge(direct, on="image_uid", how="left")

    per_cluster = (
        df.dropna(subset=["linked_subject_id"])
        .groupby("fuzzy_cluster_id")
        .agg(
            n_linked_members=("image_uid", "size"),
            n_linked_subjects=("linked_subject_id", "nunique"),
            subjects=("linked_subject_id", lambda s: ";".join(sorted(set(s)))),
        )
    )
    sizes = df.groupby("fuzzy_cluster_id")["image_uid"].size().rename("cluster_size")
    per_cluster = per_cluster.join(sizes).reset_index()

    n_subj = df["fuzzy_cluster_id"].map(per_cluster.set_index("fuzzy_cluster_id")["n_linked_subjects"]).fillna(0)
    single = per_cluster[per_cluster["n_linked_subjects"] == 1].set_index("fuzzy_cluster_id")["subjects"]

    df["cluster_n_linked_subjects"] = n_subj.astype(int)
    df["subject_id"] = df["linked_subject_id"]
    df["subject_source"] = "unresolved"
    df.loc[df["linked_subject_id"].notna(), "subject_source"] = "direct"

    unlinked = df["linked_subject_id"].isna()
    if mode == "cluster":
        inherit = unlinked & (df["cluster_n_linked_subjects"] == 1)
        df.loc[inherit, "subject_id"] = df.loc[inherit, "fuzzy_cluster_id"].map(single)
        conflict = unlinked & (df["cluster_n_linked_subjects"] > 1)
    else:
        link = df.dropna(subset=["linked_subject_id"]).set_index("image_uid")["linked_subject_id"]
        hop = _one_hop_subjects(
            pairs, df.set_index("image_uid")["fuzzy_cluster_id"], sizes, link, max_cluster_size
        )
        n_hop = df["image_uid"].map(hop["n_subjects"]).fillna(0)
        inherit = unlinked & (n_hop == 1)
        df.loc[inherit, "subject_id"] = df.loc[inherit, "image_uid"].map(hop["subject"])
        conflict = unlinked & (n_hop > 1)
    df.loc[inherit, "subject_source"] = "propagated"
    df.loc[conflict, "subject_source"] = "conflict"

    testable = per_cluster[per_cluster["n_linked_members"] >= 2]
    counts = df["subject_source"].value_counts()
    summary = {
        "mode": mode,
        "max_cluster_size": max_cluster_size if mode == "one_hop" else None,
        "n_images": int(len(df)),
        "n_direct": int(counts.get("direct", 0)),
        "n_propagated": int(counts.get("propagated", 0)),
        "n_conflict_unassigned": int(counts.get("conflict", 0)),
        "n_unresolved": int(counts.get("unresolved", 0)),
        "n_with_subject": int(df["subject_id"].notna().sum()),
        "n_clusters_with_link": int(len(per_cluster)),
        "n_conflict_clusters": int((per_cluster["n_linked_subjects"] > 1).sum()),
        "n_purity_testable_clusters": int(len(testable)),
        "purity_single_subject_fraction": (
            round(float((testable["n_linked_subjects"] == 1).mean()), 4) if len(testable) else None
        ),
    }
    return PropagationResult(df[list(SUBJECT_COLUMNS)], per_cluster, summary)


def class_consistency(assignments: pd.DataFrame, kaggle_class: pd.Series, subject_class: pd.Series) -> pd.DataFrame:
    """Per subject_source: how many assigned images carry the Kaggle class
    implied by their subject's CDR. For propagated images this is an
    independent precision check (labels were never used to cluster or link).
    `kaggle_class` is indexed by image_uid, `subject_class` by subject id
    (null where the subject has no CDR)."""
    a = assignments[assignments["subject_id"].notna()].copy()
    a["kaggle_class"] = a["image_uid"].map(kaggle_class)
    a["expected_class"] = a["subject_id"].map(subject_class)
    a = a[a["expected_class"].notna()]
    a["agrees"] = a["kaggle_class"] == a["expected_class"]
    return (
        a.groupby("subject_source")["agrees"]
        .agg(n_checked="size", n_agree="sum")
        .assign(agreement=lambda t: (t["n_agree"] / t["n_checked"]).round(4))
        .reset_index()
    )
