import pandas as pd

from leakaudit.data.duplicates import compute_duplicate_clusters


def _inventory(rows):
    return pd.DataFrame(rows, columns=["image_uid", "class_label", "sha256", "dhash256"])


def test_no_clusters_when_every_hash_is_unique():
    inventory = _inventory(
        [
            ["u1", "NonDemented", "sha_a", "dhash_a"],
            ["u2", "NonDemented", "sha_b", "dhash_b"],
            ["u3", "MildDemented", "sha_c", "dhash_c"],
        ]
    )

    df, clusters = compute_duplicate_clusters(inventory)

    assert clusters.empty
    assert df["exact_cluster_id"].isna().all()
    assert df["near_dup_cluster_id"].isna().all()


def test_exact_duplicates_within_one_class_form_a_pure_cluster():
    inventory = _inventory(
        [
            ["u1", "NonDemented", "sha_shared", "dhash_1"],
            ["u2", "NonDemented", "sha_shared", "dhash_2"],
            ["u3", "MildDemented", "sha_other", "dhash_3"],
        ]
    )

    df, clusters = compute_duplicate_clusters(inventory)

    exact_clusters = clusters.loc[clusters["cluster_type"] == "exact"]
    assert len(exact_clusters) == 1
    assert exact_clusters.iloc[0]["member_count"] == 2
    assert exact_clusters.iloc[0]["spans_multiple_classes"] is False
    assert df.loc[df["image_uid"].isin(["u1", "u2"]), "exact_cluster_id"].nunique() == 1


def test_near_duplicate_cluster_spanning_classes_is_flagged():
    # A positive control: a dHash collision manufactured to span two class
    # labels, to prove the purity check would actually catch the real
    # methodology-critical failure mode if it ever occurred.
    inventory = _inventory(
        [
            ["u1", "NonDemented", "sha_1", "dhash_shared"],
            ["u2", "MildDemented", "sha_2", "dhash_shared"],
        ]
    )

    _, clusters = compute_duplicate_clusters(inventory)

    near_clusters = clusters.loc[clusters["cluster_type"] == "near"]
    assert len(near_clusters) == 1
    assert near_clusters.iloc[0]["spans_multiple_classes"] is True


def test_exact_cluster_is_subset_of_near_cluster_by_construction():
    inventory = _inventory(
        [
            ["u1", "NonDemented", "sha_shared", "dhash_shared"],
            ["u2", "NonDemented", "sha_shared", "dhash_shared"],
            ["u3", "NonDemented", "sha_other", "dhash_shared"],
        ]
    )

    df, _ = compute_duplicate_clusters(inventory)

    # u1/u2 share both hashes; u3 shares only the perceptual hash.
    assert df.loc[df["image_uid"] == "u1", "near_dup_cluster_id"].iloc[0] == (
        df.loc[df["image_uid"] == "u3", "near_dup_cluster_id"].iloc[0]
    )
    assert df.loc[df["image_uid"] == "u1", "exact_cluster_id"].iloc[0] != (
        df.loc[df["image_uid"] == "u3", "exact_cluster_id"].iloc[0]
    )


def test_rows_with_no_hash_are_never_clustered():
    inventory = _inventory(
        [
            ["u1", "NonDemented", None, None],
            ["u2", "NonDemented", None, None],
        ]
    )

    df, clusters = compute_duplicate_clusters(inventory)

    assert clusters.empty
    assert df["exact_cluster_id"].isna().all()
