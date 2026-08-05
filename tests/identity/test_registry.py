import pandas as pd

from leakaudit.identity.registry import (
    IDENTITY_REGISTRY_COLUMNS,
    build_kaggle_identity,
    build_oasis_identity,
)


def _oasis_inventory(rows):
    return pd.DataFrame(rows, columns=["image_uid", "dataset_digest", "subject_id"])


def _kaggle_inventory(rows):
    return pd.DataFrame(
        rows, columns=["image_uid", "dataset_digest", "exact_cluster_id", "near_dup_cluster_id"]
    )


def test_build_oasis_identity_groups_by_subject_not_session():
    # Four acquisitions of one subject's one session must land in one group —
    # exactly the severity axis methodology §5 L3 describes.
    inventory = _oasis_inventory(
        [
            ["u1", "digest1", "OAS1_0001"],
            ["u2", "digest1", "OAS1_0001"],
            ["u3", "digest1", "OAS1_0001"],
            ["u4", "digest1", "OAS1_0001"],
            ["u5", "digest1", "OAS1_0002"],
        ]
    )

    registry = build_oasis_identity(inventory, "oasis1")

    assert set(registry.columns) == set(IDENTITY_REGISTRY_COLUMNS)
    assert (registry["group_type"] == "subject").all()
    subj1 = registry.loc[registry["image_uid"].isin(["u1", "u2", "u3", "u4"])]
    assert (subj1["group_id"] == "OAS1_0001").all()
    assert (subj1["group_size"] == 4).all()
    assert (~subj1["is_singleton"]).all()
    subj2 = registry.loc[registry["image_uid"] == "u5"].iloc[0]
    assert subj2["group_size"] == 1
    assert subj2["is_singleton"]


def test_build_oasis_identity_handles_empty_input():
    registry = build_oasis_identity(_oasis_inventory([]), "oasis1")
    assert list(registry.columns) == list(IDENTITY_REGISTRY_COLUMNS)
    assert registry.empty


def test_build_kaggle_identity_prefers_near_dup_cluster():
    inventory = _kaggle_inventory(
        [
            ["u1", "digest1", "exact-000000", "near-000000"],
            ["u2", "digest1", "exact-000000", "near-000000"],
            ["u3", "digest1", None, "near-000000"],  # near-dup but not byte-identical
        ]
    )

    registry = build_kaggle_identity(inventory, "kaggle_alzheimer_4class")

    assert (registry["group_type"] == "content_duplicate").all()
    assert (registry["group_id"] == "near-000000").all()
    assert (registry["group_size"] == 3).all()


def test_build_kaggle_identity_falls_back_to_exact_cluster_when_near_is_null():
    # Defensive path: this shouldn't occur on real data (verified empirically
    # in validate_identity.py), but the coalescing must still behave sensibly
    # if an exact cluster ever appeared without a near-duplicate cluster.
    inventory = _kaggle_inventory(
        [
            ["u1", "digest1", "exact-000001", None],
            ["u2", "digest1", "exact-000001", None],
        ]
    )

    registry = build_kaggle_identity(inventory, "kaggle_alzheimer_4class")

    assert (registry["group_id"] == "exact-000001").all()
    assert (registry["group_size"] == 2).all()


def test_build_kaggle_identity_singleton_falls_back_to_own_image_uid():
    inventory = _kaggle_inventory([["u1", "digest1", None, None]])

    registry = build_kaggle_identity(inventory, "kaggle_alzheimer_4class")

    row = registry.iloc[0]
    assert row["group_id"] == "u1"
    assert row["group_size"] == 1
    assert row["is_singleton"]


def test_build_kaggle_identity_handles_empty_input():
    registry = build_kaggle_identity(_kaggle_inventory([]), "kaggle_alzheimer_4class")
    assert list(registry.columns) == list(IDENTITY_REGISTRY_COLUMNS)
    assert registry.empty


def test_singleton_group_ids_never_collide_with_real_cluster_ids():
    # image_uid values are uuid5 strings; cluster ids are "exact-NNNNNN" /
    # "near-NNNNNN" — structurally disjoint formats, so a singleton's
    # self-assigned group_id can never accidentally alias a real cluster.
    inventory = _kaggle_inventory(
        [
            ["11111111-1111-1111-1111-111111111111", "digest1", None, None],
            ["u2", "digest1", "exact-000000", "near-000000"],
            ["u3", "digest1", "exact-000000", "near-000000"],
        ]
    )

    registry = build_kaggle_identity(inventory, "kaggle_alzheimer_4class")

    singleton_group = registry.loc[registry["image_uid"] == "11111111-1111-1111-1111-111111111111", "group_id"].iloc[0]
    assert singleton_group not in set(registry.loc[registry["image_uid"] != "11111111-1111-1111-1111-111111111111", "group_id"])
