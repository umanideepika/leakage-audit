"""OASIS-1 L3 classification task: join the identity registry to the
clinical metadata, keep subjects with a non-null CDR, and restrict the fixed
D_ref partition to the same subjects.

Binary target: any dementia (CDR > 0) vs. none, from Age, eTIV, nWBV, ASF.
Only imaging-linked subjects are used (39 subjects, 25 with a label), because
the registry, D_ref, and arm construction are defined over them. The larger
235-row clinical-only cohort is not used here. This sample is small.

All acquisitions of a subject share the same clinical features and label, so
rows within a subject are pseudo-replicates. Grouped splits keep them on one
side, so this does not leak, but it lowers the effective sample size.
"""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = ("Age", "eTIV", "nWBV", "ASF")
LABEL_COLUMN = "demented"
POSITIVE_LABEL = 1


def build_labeled_registry_and_features(
    registry: pd.DataFrame, clinical: pd.DataFrame
) -> tuple:
    """Return (registry_labeled, feature_table).

    `registry_labeled` is the registry restricted to subjects with a label.
    Pass it (restricted to the working set) to `construct_arms` instead of the
    full registry, so arms only contain usable subjects.

    `feature_table` has one row per `registry_labeled` record with the
    subject's clinical features and binary label.
    """
    imaging_clinical = clinical.loc[clinical["has_imaging"] & clinical["CDR"].notna()].copy()
    labeled_subjects = set(imaging_clinical["subject_id"])

    registry_labeled = registry.loc[registry["group_id"].isin(labeled_subjects)].copy()

    subject_features = imaging_clinical.drop_duplicates("subject_id").set_index("subject_id")
    feature_table = registry_labeled[["image_uid", "group_id"]].rename(columns={"group_id": "subject_id"})
    for col in FEATURE_COLUMNS:
        feature_table[col] = feature_table["subject_id"].map(subject_features[col])
    feature_table[LABEL_COLUMN] = (feature_table["subject_id"].map(subject_features["CDR"]) > 0).astype(int)

    return registry_labeled, feature_table


def restrict_reference_set(d_ref_partition: pd.DataFrame, registry_labeled: pd.DataFrame) -> pd.Series:
    """Restrict the committed D_ref partition to the labeled subset.

    Returns a Series indexed by image_uid. D_ref is fixed once per dataset and
    is never re-derived here.
    """
    restricted = d_ref_partition.loc[d_ref_partition["image_uid"].isin(registry_labeled["image_uid"])]
    return restricted.set_index("image_uid")["partition"]
