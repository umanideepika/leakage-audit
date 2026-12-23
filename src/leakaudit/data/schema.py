"""Column schemas and stable record identifiers shared by the dataset
scanners.
"""

from __future__ import annotations

import uuid

# Fixed UUID5 namespace, derived from a constant string so every machine gets
# the same value.
LEAKAUDIT_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://github.com/leakaudit")


def stable_uid(*parts: str) -> str:
    """Deterministic UUID5 from `:`-joined parts, used for `image_uid` and
    `subject_uid` so identifiers are stable across runs.

    Keyed on location (dataset name and relative path), not content: identical
    files at different paths get different uids. If a file is edited in place
    its uid stays the same and `dataset_digest` changes, which flags the edit.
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
