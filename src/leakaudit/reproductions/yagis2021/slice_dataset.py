"""Builds the slice-level dataset this reproduction runs LeakAudit's own
machinery over: extracts each subject's slices (`slice_extraction.py`) from
their raw MPRAGE volume (`analyze_format.py`), then hands the results to
**unmodified** M0/M1/M5 functions exactly as M0/M1 already do for OASIS's
acquisition-level data — `build_oasis_identity` (M1) needs only
`image_uid`/`dataset_digest`/`subject_id` columns to produce a valid
`group_id=subject_id` registry, and `extract_pixel_features` (M5) needs only
a file path, so a slice is, to both functions, indistinguishable from any
other image record. No changes to either module were needed.

Restricted to the same 25 subjects `experiment/oasis_l3_data.py` already
uses (imaging + a non-null CDR label) and to each subject's first raw
acquisition (`mpr-1`) only — see the reproduction's README for why not all
3-4 repeated acquisitions are pooled in.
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

    `registry`: M1-shaped (`identity.registry.IDENTITY_REGISTRY_COLUMNS`),
    `group_id=subject_id`, `group_type="subject"` — one row per written slice.

    `feature_table`: one row per slice, `image_uid` + M5's five pixel
    statistics + `subject_id` + the binarized `demented` label (identical
    criterion to `oasis_l3_data.py`: CDR > 0).

    `skipped_subjects`: labeled subjects with no `mpr-1` raw acquisition on
    disk — reported, never silently dropped.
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
    """Restricts the already-committed M4a `D_ref` partition
    (`data/processed/splits/oasis1/d_ref_partition.csv`) to this
    reproduction's slice-level registry, joined via `subject_id` rather than
    `image_uid`: M4a's partition has one row per *acquisition*, and this
    registry's `image_uid`s are new, slice-specific identifiers that never
    appear in it. The partition itself is never regenerated -- only re-keyed
    onto the subject identity it already assigns each subject to wholesale
    (methodology §6.1: `D_ref` is constructed exactly once per dataset).
    """
    subject_partition = d_ref_partition.drop_duplicates("subject_id").set_index("subject_id")["partition"]
    restricted = registry_labeled[["image_uid", "group_id"]].copy()
    restricted["partition"] = restricted["group_id"].map(subject_partition)

    missing = restricted.loc[restricted["partition"].isna(), "group_id"].unique()
    if len(missing) > 0:
        raise ValueError(f"subjects not present in the committed D_ref partition: {sorted(missing)}")

    return restricted.set_index("image_uid")["partition"]
