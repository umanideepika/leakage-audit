"""Column schemas and stable-identifier construction shared by both dataset
scanners. No I/O and no dataset-specific parsing lives here — see `scan_kaggle.py`
and `scan_oasis.py` for that.
"""

from __future__ import annotations

import uuid

# Fixed namespace for this project's UUID5 identifiers. Deterministic from a
# documented seed string (via the standard `uuid.NAMESPACE_URL` namespace), so
# every run on every machine derives the same constant without storing it.
LEAKAUDIT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/leakaudit")


def stable_uid(*parts: str) -> str:
    """Deterministic identifier from `:`-joined parts: the same input always
    produces the same output, with no external state and no randomness. Used
    for `image_uid` / `subject_uid` so a record's identity survives a rerun.

    Deliberately keyed on the record's location (dataset name + relative path),
    not its content: two files with identical bytes at different paths are two
    distinct records with two distinct uids. If a file's *content* changes in
    place, its uid stays the same while `dataset_digest` changes underneath it
    — that mismatch is the signal raw data was edited, not something to hide by
    also changing the uid.
    """
    return str(uuid.uuid5(LEAKAUDIT_NAMESPACE, ":".join(parts)))


KAGGLE_CLASS_LABELS = (
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented",
)

OASIS_CLINICAL_COLUMNS = (
    "ID",
    "M/F",
    "Hand",
    "Age",
    "Educ",
    "SES",
    "MMSE",
    "CDR",
    "eTIV",
    "nWBV",
    "ASF",
    "Delay",
)

KAGGLE_INVENTORY_COLUMNS = (
    "image_uid",
    "dataset_digest",
    "relative_path",
    "class_label",
    "filename_kind",
    "aug_source_token",
    "decodable",
    "sha256",
    "dhash256",
    "width",
    "height",
    "mode",
    "file_size_bytes",
)

OASIS_IMAGING_INVENTORY_COLUMNS = (
    "image_uid",
    "dataset_digest",
    "subject_id",
    "session_id",
    "scan_number",
    "img_relative_path",
    "hdr_relative_path",
    "sha256",
    "file_size_bytes",
    "has_clinical_row",
)

OASIS_CLINICAL_INVENTORY_COLUMNS = (
    ("session_uid", "subject_id", "dataset_digest")
    + OASIS_CLINICAL_COLUMNS
    + ("has_imaging",)
)

DUPLICATE_CLUSTER_COLUMNS = (
    "cluster_id",
    "cluster_type",
    "member_count",
    "class_labels",
    "spans_multiple_classes",
)
