"""Slice-level OASIS-1 dataset for the Yagis et al. 2021 reproduction.

Extracts slices from each subject's raw MPRAGE volume, then builds a subject
registry with `build_oasis_identity` and pixel features with
`extract_pixel_features`, the same functions used for acquisition-level
data.

Uses the 25 subjects in `experiment/oasis_l3_data.py` (imaging plus a
non-null CDR) and only each subject's first acquisition (`mpr-1`); the
reproduction's README explains why repeat acquisitions are not pooled.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from leakaudit.data.hashing import dataset_digest, sha256_file
from leakaudit.data.schema import stable_uid
from leakaudit.experiment.oasis_l3_data import LABEL_COLUMN
from leakaudit.features.image_features import PIXEL_FEATURE_COLUMNS, extract_pixel_features
from leakaudit.identity.registry import build_oasis_identity
from leakaudit.reproductions.yagis2021.analyze_format import load_analyze_volume
from leakaudit.reproductions.yagis2021.slice_extraction import N_SLICES, SLICE_RANGE, extract_and_write_slices

DATASET_NAME = "oasis1-yagis2021-slices"


def _labeled_subjects(clinical: pd.DataFrame) -> pd.DataFrame:
    imaging_clinical = clinical.loc[clinical["has_imaging"] & clinical["CDR"].notna()].copy()
    return imaging_clinical.drop_duplicates("subject_id").set_index("subject_id")


def build_slice_dataset(clinical: pd.DataFrame, raw_dir: Path, interim_dir: Path,
                        slice_range: tuple = SLICE_RANGE, n_slices: int = N_SLICES) -> tuple:
    """Returns (registry, feature_table, skipped_subjects).

    `registry`: identity registry (`IDENTITY_REGISTRY_COLUMNS`) with
    `group_id=subject_id`, one row per slice.

    `feature_table`: one row per slice with `image_uid`, `subject_id`, the
    five pixel statistics and the `demented` label (CDR > 0, as in
    `oasis_l3_data.py`).

    `skipped_subjects`: labeled subjects with no `mpr-1` scan on disk.
    """
    subject_features = _labeled_subjects(clinical)

    imaging_rows: list[dict] = []
    file_hashes: list[tuple[str, str]] = []
    skipped_subjects: list[str] = []

    for subject_id in sorted(subject_features.index):
        img_path = raw_dir / f"{subject_id}_MR1" / "RAW" / f"{subject_id}_MR1_mpr-1_anon.img"
        if not img_path.is_file():
            skipped_subjects.append(subject_id)
            continue

        volume = load_analyze_volume(img_path)
        out_dir = interim_dir / subject_id
        slice_rows = extract_and_write_slices(volume, out_dir, stem=f"{subject_id}_MR1_mpr-1",
                                              slice_range=slice_range, n_slices=n_slices)

        for row in slice_rows:
            rel_path = str(row["path"].relative_to(interim_dir))
            image_uid = stable_uid(DATASET_NAME, rel_path)
            file_hashes.append((rel_path, sha256_file(row["path"])))
            imaging_rows.append(
                {
                    "image_uid": image_uid,
                    "subject_id": subject_id,
                    "slice_index": row["slice_index"],
                    "path": row["path"],
                }
            )

    if not imaging_rows:
        raise ValueError("no slices extracted -- no labeled subject had an mpr-1 raw acquisition on disk")

    digest = dataset_digest(file_hashes)
    imaging_inventory = pd.DataFrame.from_records(imaging_rows)
    imaging_inventory["dataset_digest"] = digest

    registry = build_oasis_identity(imaging_inventory, DATASET_NAME)

    feature_rows = []
    for _, row in imaging_inventory.iterrows():
        features = extract_pixel_features(row["path"])
        features["image_uid"] = row["image_uid"]
        features["subject_id"] = row["subject_id"]
        feature_rows.append(features)
    feature_table = pd.DataFrame.from_records(feature_rows)[
        ["image_uid", "subject_id", *PIXEL_FEATURE_COLUMNS]
    ]
    feature_table[LABEL_COLUMN] = (
        feature_table["subject_id"].map(subject_features["CDR"]) > 0
    ).astype(int)

    return registry, feature_table, tuple(skipped_subjects)


def restrict_reference_set_by_subject(d_ref_partition: pd.DataFrame, registry_labeled: pd.DataFrame) -> pd.Series:
    """Map the committed D_ref partition onto the slice-level registry.

    The join is on subject id, because the partition is keyed by acquisition
    and slice `image_uid`s do not appear in it. D_ref itself is not rebuilt.
    """
    subject_partition = d_ref_partition.drop_duplicates("subject_id").set_index("subject_id")["partition"]
    restricted = registry_labeled[["image_uid", "group_id"]].copy()
    restricted["partition"] = restricted["group_id"].map(subject_partition)

    missing = restricted.loc[restricted["partition"].isna(), "group_id"].unique()
    if len(missing) > 0:
        raise ValueError(f"subjects not present in the committed D_ref partition: {sorted(missing)}")

    return restricted.set_index("image_uid")["partition"]
