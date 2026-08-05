"""Builds the OASIS-1 L3 classification task: joins the M1 identity registry
to M0's clinical metadata, restricted to subjects with a usable label (a
non-null CDR), and restricts the already-committed M4a D_ref partition to
the same subjects.

The task is binary: predict "any dementia" (CDR > 0) vs. none, from
Age/eTIV/nWBV/ASF — the same framing and feature set validated in M5's
real-data run. Restricted to the registry-linked subset (39 subjects, 25
with a usable label) rather than M5's larger 235-row clinical-only cohort,
because the registry/D_ref/arms machinery this experiment reuses is only
ever defined over the imaging-linked subjects. This is genuinely small —
honestly reported as a limitation, not concealed.

A subject's multiple acquisitions all carry identical clinical features
(Age/eTIV/nWBV/ASF/label come from the subject, not the image), so this
produces pseudo-replicated rows within a subject. That is not a leakage
risk — the group-respecting split machinery already guarantees a subject's
rows never cross a fold boundary — but it is a real statistical caveat on
the effective sample size, recorded rather than hidden.
"""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = ("Age", "eTIV", "nWBV", "ASF")
LABEL_COLUMN = "demented"
POSITIVE_LABEL = 1


def build_labeled_registry_and_features(
    registry: pd.DataFrame, clinical: pd.DataFrame
) -> tuple:
    """Returns (registry_labeled, feature_table).

    `registry_labeled` is M1's registry restricted to subjects with a usable
    label — pass this (after further restricting to the working set) to
    `construct_arms`, never the full registry, so arms are only ever built
    over subjects the classification task can actually use.

    `feature_table` has one row per `registry_labeled` record, joined with
    that subject's clinical features and binarized label.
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
    """Restricts the already-committed M4a D_ref partition to the labeled
    subset, returned as a Series indexed by image_uid. Never re-derives
    D_ref — methodology §6.1 partitions each dataset exactly once, and this
    experiment must reuse that committed partition, not regenerate it.
    """
    restricted = d_ref_partition.loc[d_ref_partition["image_uid"].isin(registry_labeled["image_uid"])]
    return restricted.set_index("image_uid")["partition"]
