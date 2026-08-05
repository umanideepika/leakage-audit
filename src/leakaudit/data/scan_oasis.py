"""Inventory scanner for the OASIS-1 cross-sectional collection.

`ID` in the clinical spreadsheet, and the per-subject folder name, are both a
*session* identifier (`OAS1_0001_MR1`), not a subject identifier: 20 of the 436
clinical rows are second sessions (`_MR2`) for a subject also seen at `_MR1`.
The grouping key that must not cross a fold boundary (§5 L3 of the frozen
methodology) is the subject alone (`OAS1_0001`), so `subject_id` and
`session_id` are kept as two separate columns rather than one — collapsing
them would silently let one subject's two sessions land in different folds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from leakaudit.data.hashing import dataset_digest, sha256_file
from leakaudit.data.schema import (
    OASIS_CLINICAL_COLUMNS,
    OASIS_CLINICAL_INVENTORY_COLUMNS,
    OASIS_IMAGING_INVENTORY_COLUMNS,
    stable_uid,
)

_SESSION_DIR_RE = re.compile(r"^(OAS1_\d{4})_MR\d+$")
_ACQUISITION_RE = re.compile(r"^OAS1_\d{4}_MR\d+_mpr-(\d+)_anon\.img$")
_IGNORED_FILES = {".DS_Store"}


@dataclass(frozen=True)
class OasisScanConfig:
    dataset_name: str
    raw_dir: Path
    clinical_xlsx_name: str


def _discover_session_dirs(raw_dir: Path) -> list[tuple[Path, str, str]]:
    """Return (dir_path, subject_id, session_id) for every session folder.
    Raises on any entry that doesn't match the expected naming — a structural
    mismatch, not a per-record data-quality question.
    """
    out = []
    for entry in sorted(raw_dir.iterdir()):
        if not entry.is_dir() or entry.name in _IGNORED_FILES:
            continue
        match = _SESSION_DIR_RE.match(entry.name)
        if not match:
            raise ValueError(f"unexpected subject folder name: {entry.name}")
        out.append((entry, match.group(1), entry.name))
    return out


def _scan_acquisitions(
    session_dir: Path, subject_id: str, session_id: str, raw_root: Path, dataset_name: str
) -> list[dict]:
    raw_subdir = session_dir / "RAW"
    if not raw_subdir.is_dir():
        return []

    rows = []
    for img_path in sorted(raw_subdir.glob("*_mpr-*_anon.img")):
        match = _ACQUISITION_RE.match(img_path.name)
        if not match:
            continue
        hdr_path = img_path.with_suffix(".hdr")
        img_rel = str(img_path.relative_to(raw_root))
        hdr_rel = str(hdr_path.relative_to(raw_root)) if hdr_path.is_file() else None

        rows.append(
            {
                "image_uid": stable_uid(dataset_name, img_rel),
                "subject_id": subject_id,
                "session_id": session_id,
                "scan_number": int(match.group(1)),
                "img_relative_path": img_rel,
                "hdr_relative_path": hdr_rel,
                "sha256": sha256_file(img_path),
                "file_size_bytes": img_path.stat().st_size,
            }
        )
    return rows


def _read_clinical_table(raw_dir: Path, xlsx_name: str) -> pd.DataFrame:
    df = pd.read_excel(raw_dir / xlsx_name, engine="openpyxl")
    actual_columns = tuple(df.columns)
    if actual_columns != OASIS_CLINICAL_COLUMNS:
        raise ValueError(
            f"OASIS clinical schema drift: expected {OASIS_CLINICAL_COLUMNS}, got {actual_columns}"
        )
    return df


def scan_oasis(config: OasisScanConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (imaging_inventory, clinical_inventory) — one row per raw MPRAGE
    acquisition file, and one row per clinical record, respectively.
    """
    clinical = _read_clinical_table(config.raw_dir, config.clinical_xlsx_name)

    imaging_rows: list[dict] = []
    file_hashes: list[tuple[str, str]] = []
    for session_dir, subject_id, session_id in _discover_session_dirs(config.raw_dir):
        rows = _scan_acquisitions(session_dir, subject_id, session_id, config.raw_dir, config.dataset_name)
        imaging_rows.extend(rows)
        file_hashes.extend((r["img_relative_path"], r["sha256"]) for r in rows)

    xlsx_rel = config.clinical_xlsx_name
    file_hashes.append((xlsx_rel, sha256_file(config.raw_dir / xlsx_rel)))
    digest = dataset_digest(file_hashes)

    clinical_ids = set(clinical["ID"])
    imaging_session_ids = {r["session_id"] for r in imaging_rows}

    for row in imaging_rows:
        row["has_clinical_row"] = row["session_id"] in clinical_ids
        row["dataset_digest"] = digest

    if imaging_rows:
        imaging_df = pd.DataFrame.from_records(imaging_rows)[list(OASIS_IMAGING_INVENTORY_COLUMNS)]
    else:
        imaging_df = pd.DataFrame(columns=OASIS_IMAGING_INVENTORY_COLUMNS)

    clinical = clinical.copy()
    clinical["session_uid"] = clinical["ID"].apply(
        lambda session_id: stable_uid(config.dataset_name, "session", session_id)
    )
    clinical["subject_id"] = clinical["ID"].str.extract(_SESSION_DIR_RE)[0]
    clinical["dataset_digest"] = digest
    clinical["has_imaging"] = clinical["ID"].isin(imaging_session_ids)
    clinical = clinical[list(OASIS_CLINICAL_INVENTORY_COLUMNS)]

    return imaging_df, clinical
