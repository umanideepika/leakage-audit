import pandas as pd

from leakaudit.experiment.oasis_l3_data import (
    FEATURE_COLUMNS,
    build_labeled_registry_and_features,
    restrict_reference_set,
)


def _registry():
    rows = []
    for subj in ["s1", "s2", "s3"]:
        for m in range(3):
            rows.append({"image_uid": f"{subj}_m{m}", "group_id": subj, "group_type": "subject"})
    return pd.DataFrame(rows)


def _clinical():
    return pd.DataFrame(
        {
            "subject_id": ["s1", "s2", "s3", "s4"],
            "has_imaging": [True, True, True, False],
            "CDR": [0.0, 0.5, None, 1.0],  # s3 has no usable label; s4 has no imaging
            "Age": [70, 75, 80, 90],
            "eTIV": [1400, 1450, 1500, 1600],
            "nWBV": [0.75, 0.70, 0.65, 0.60],
            "ASF": [1.2, 1.25, 1.3, 1.35],
        }
    )


def test_only_labeled_and_imaged_subjects_are_kept():
    registry_labeled, feature_table = build_labeled_registry_and_features(_registry(), _clinical())

    assert set(registry_labeled["group_id"]) == {"s1", "s2"}  # s3 no CDR, s4 no imaging
    assert set(feature_table["subject_id"]) == {"s1", "s2"}


def test_feature_columns_are_correctly_joined_from_the_subject():
    _, feature_table = build_labeled_registry_and_features(_registry(), _clinical())

    s1_rows = feature_table[feature_table["subject_id"] == "s1"]
    assert (s1_rows["Age"] == 70).all()
    assert (s1_rows["eTIV"] == 1400).all()
    assert set(FEATURE_COLUMNS) <= set(feature_table.columns)


def test_label_is_correctly_binarized():
    _, feature_table = build_labeled_registry_and_features(_registry(), _clinical())

    s1_label = feature_table.loc[feature_table["subject_id"] == "s1", "demented"].unique()
    s2_label = feature_table.loc[feature_table["subject_id"] == "s2", "demented"].unique()
    assert list(s1_label) == [0]  # CDR = 0.0
    assert list(s2_label) == [1]  # CDR = 0.5 > 0


def test_a_subjects_rows_all_share_identical_features_and_label():
    _, feature_table = build_labeled_registry_and_features(_registry(), _clinical())

    s1_rows = feature_table[feature_table["subject_id"] == "s1"]
    assert len(s1_rows) == 3  # pseudo-replicated across the subject's 3 acquisitions
    assert s1_rows["demented"].nunique() == 1


def test_restrict_reference_set_keeps_only_labeled_image_uids():
    registry_labeled, _ = build_labeled_registry_and_features(_registry(), _clinical())
    d_ref_partition = pd.DataFrame(
        {
            "image_uid": ["s1_m0", "s1_m1", "s1_m2", "s2_m0", "s2_m1", "s2_m2", "s3_m0", "s3_m1", "s3_m2"],
            "partition": ["working_set"] * 6 + ["d_ref"] * 3,
        }
    )

    restricted = restrict_reference_set(d_ref_partition, registry_labeled)

    assert set(restricted.index) == {"s1_m0", "s1_m1", "s1_m2", "s2_m0", "s2_m1", "s2_m2"}
    assert "s3_m0" not in restricted.index  # s3 was excluded (no usable label)
