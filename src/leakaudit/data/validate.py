"""Validation checks for M0 ingestion.

Two kinds of problem are handled at two different places, deliberately:

- Structural mismatches (a missing class folder, an unrecognized subject
  folder name, a clinical-sheet schema drift) mean the config or the raw data
  itself doesn't match what the scanner expects. Those raise immediately
  inside `scan_kaggle.py` / `scan_oasis.py` — this module never sees them.
- Content-quality questions (an undecodable image, a duplicate cluster that
  spans class labels, a session with fewer than four acquisitions) are
  judgment calls about data that scanned successfully. Those are this
  module's job, and they produce a report rather than a crash, so one bad
  record doesn't hide every other finding.

Per this milestone's scope, there is no live "run the scan twice and diff"
determinism check here: every hash function this pipeline calls is a pure
function of file bytes and a fixed path, with no reliance on filesystem
iteration order (all directory walks are sorted). That property is proven
once, cheaply, by the unit tests against synthetic fixtures, rather than by
re-hashing the full multi-gigabyte corpus a second time on every ingestion
run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

_IGNORED_FILES = {".DS_Store"}
_EXPECTED_ACQUISITIONS_PER_SESSION = 4


@dataclass
class CheckResult:
    name: str
    status: str  # "pass" | "warn" | "fail"
    detail: str


@dataclass
class ValidationReport:
    dataset_name: str
    checks: list[CheckResult] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str) -> None:
        self.checks.append(CheckResult(name, status, detail))

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def ok(self) -> bool:
        return not self.failed

    def raise_if_failed(self) -> None:
        if not self.ok:
            lines = "\n".join(f"  - {c.name}: {c.detail}" for c in self.failed)
            raise ValidationError(f"{self.dataset_name} failed validation:\n{lines}")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [{"name": c.name, "status": c.status, "detail": c.detail} for c in self.checks]
        )


class ValidationError(RuntimeError):
    pass


def snapshot_raw_dir(raw_dir: Path) -> dict[str, float]:
    """Relative path -> mtime for every file under `raw_dir`, excluding OS
    cruft. Compared before/after a run to prove raw data was not modified —
    the "Never. Read-only" rule in `data/README.md`, checked rather than
    trusted.
    """
    return {
        str(p.relative_to(raw_dir)): p.stat().st_mtime
        for p in raw_dir.rglob("*")
        if p.is_file() and p.name not in _IGNORED_FILES
    }


def check_raw_immutability(
    before: dict[str, float], after: dict[str, float], report: ValidationReport
) -> None:
    if before == after:
        report.add("raw_immutability", "pass", "raw directory listing and mtimes unchanged")
        return
    added = set(after) - set(before)
    removed = set(before) - set(after)
    changed = {p for p in before.keys() & after.keys() if before[p] != after[p]}
    report.add(
        "raw_immutability",
        "fail",
        f"added={len(added)} removed={len(removed)} mtime_changed={len(changed)}",
    )


def check_kaggle_decodability(inventory: pd.DataFrame, report: ValidationReport) -> None:
    bad = inventory.loc[~inventory["decodable"]]
    if bad.empty:
        report.add("kaggle_decodability", "pass", f"all {len(inventory)} images decoded")
    else:
        sample = list(bad["relative_path"].head(10))
        report.add("kaggle_decodability", "fail", f"{len(bad)} undecodable files, e.g. {sample}")


def check_kaggle_filename_classification(inventory: pd.DataFrame, report: ValidationReport) -> None:
    bad = inventory.loc[inventory["filename_kind"] == "unrecognized"]
    if bad.empty:
        report.add(
            "kaggle_filename_classification", "pass", "every filename matched a known naming scheme"
        )
    else:
        sample = list(bad["relative_path"].head(10))
        report.add(
            "kaggle_filename_classification",
            "fail",
            f"{len(bad)} unrecognized filenames, e.g. {sample}",
        )


def check_duplicate_cluster_purity(clusters: pd.DataFrame, report: ValidationReport) -> None:
    spanning = clusters.loc[clusters["spans_multiple_classes"]]
    if spanning.empty:
        report.add(
            "duplicate_cluster_purity", "pass", "no duplicate cluster spans more than one class label"
        )
    else:
        sample = list(spanning["cluster_id"].head(10))
        report.add(
            "duplicate_cluster_purity",
            "fail",
            f"{len(spanning)} clusters span multiple classes, e.g. {sample}",
        )


def check_oasis_hdr_presence(imaging_inventory: pd.DataFrame, report: ValidationReport) -> None:
    missing = imaging_inventory.loc[imaging_inventory["hdr_relative_path"].isna()]
    if missing.empty:
        report.add("oasis_hdr_presence", "pass", "every raw acquisition has a matching .hdr file")
    else:
        sample = list(missing["img_relative_path"].head(10))
        report.add("oasis_hdr_presence", "fail", f"{len(missing)} acquisitions missing an .hdr, e.g. {sample}")


def check_oasis_acquisition_completeness(imaging_inventory: pd.DataFrame, report: ValidationReport) -> None:
    """Non-fatal by design: a session with fewer than four raw acquisitions is
    a known, expected condition in this cohort (methodology §5, L3), not a
    data-integrity defect. Reported so the deviation is visible and countable,
    not silently averaged away.
    """
    counts = imaging_inventory.groupby("session_id")["scan_number"].nunique()
    deviating = counts.loc[counts != _EXPECTED_ACQUISITIONS_PER_SESSION]
    if deviating.empty:
        report.add(
            "oasis_acquisition_completeness",
            "pass",
            f"every session has exactly {_EXPECTED_ACQUISITIONS_PER_SESSION} acquisitions",
        )
    else:
        report.add(
            "oasis_acquisition_completeness",
            "warn",
            f"{len(deviating)} of {len(counts)} sessions deviate from "
            f"{_EXPECTED_ACQUISITIONS_PER_SESSION} acquisitions: {deviating.to_dict()}",
        )


def check_oasis_clinical_crossref(
    imaging_inventory: pd.DataFrame, clinical_inventory: pd.DataFrame, report: ValidationReport
) -> None:
    orphaned = imaging_inventory.loc[~imaging_inventory["has_clinical_row"], "session_id"].unique()
    if len(orphaned) > 0:
        report.add(
            "oasis_clinical_crossref",
            "fail",
            f"{len(orphaned)} imaging sessions have no clinical row: {sorted(orphaned)[:10]}",
        )
        return

    uncovered = int((~clinical_inventory["has_imaging"]).sum())
    report.add(
        "oasis_clinical_crossref",
        "pass",
        f"every imaging session has a clinical row; "
        f"{uncovered} of {len(clinical_inventory)} clinical rows have no imaging (expected — "
        f"imaging is a partial subset of the cohort)",
    )


def validate_kaggle(inventory: pd.DataFrame, clusters: pd.DataFrame) -> ValidationReport:
    report = ValidationReport(dataset_name="kaggle_alzheimer_4class")
    check_kaggle_decodability(inventory, report)
    check_kaggle_filename_classification(inventory, report)
    check_duplicate_cluster_purity(clusters, report)
    return report


def validate_oasis(imaging_inventory: pd.DataFrame, clinical_inventory: pd.DataFrame) -> ValidationReport:
    report = ValidationReport(dataset_name="oasis1")
    check_oasis_hdr_presence(imaging_inventory, report)
    check_oasis_acquisition_completeness(imaging_inventory, report)
    check_oasis_clinical_crossref(imaging_inventory, clinical_inventory, report)
    return report
