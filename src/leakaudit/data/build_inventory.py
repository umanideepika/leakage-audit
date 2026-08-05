"""CLI entry point for M0: scan -> (duplicates, Kaggle only) -> validate ->
write processed outputs -> print a manifest draft.

    python -m leakaudit.data.build_inventory --dataset kaggle_alzheimer_4class
    python -m leakaudit.data.build_inventory --dataset oasis1

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from leakaudit.data.duplicates import compute_duplicate_clusters
from leakaudit.data.manifest import render_manifest_entry
from leakaudit.data.scan_kaggle import KaggleScanConfig, scan_kaggle
from leakaudit.data.scan_oasis import OasisScanConfig, scan_oasis
from leakaudit.data.validate import (
    ValidationReport,
    check_raw_immutability,
    snapshot_raw_dir,
    validate_kaggle,
    validate_oasis,
)
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SUMMARY_PATH_REL = "data/processed/inventory_summary.csv"
_IGNORED_FILES = {".DS_Store"}


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _update_summary_row(root: Path, row: dict) -> None:
    """Upsert this dataset's row in the shared cross-dataset summary table —
    each dataset is ingested by a separate CLI invocation, so this must merge
    rather than overwrite. Merges via a dict keyed by dataset_name rather than
    `pd.concat`, so a column that's all-NA for one dataset (e.g. Kaggle has no
    `n_groups`) never forces a cross-frame dtype inference.
    """
    summary_path = resolve(_SUMMARY_PATH_REL, root)
    rows_by_dataset: dict[str, dict] = {}
    if summary_path.is_file():
        for _, existing_row in pd.read_csv(summary_path).iterrows():
            rows_by_dataset[existing_row["dataset_name"]] = existing_row.to_dict()
    rows_by_dataset[row["dataset_name"]] = row

    combined = pd.DataFrame(sorted(rows_by_dataset.values(), key=lambda r: r["dataset_name"]))
    _write_csv(combined, summary_path)


def _earliest_mtime(raw_dir: Path) -> str:
    mtimes = [p.stat().st_mtime for p in raw_dir.rglob("*") if p.is_file() and p.name not in _IGNORED_FILES]
    return dt.datetime.fromtimestamp(min(mtimes)).isoformat() if mtimes else "unknown"


def build_kaggle(root: Path) -> tuple[ValidationReport, str]:
    cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    raw_dir = resolve(cfg["raw_dir"], root)
    processed_dir = resolve(cfg["processed_dir"], root)

    before = snapshot_raw_dir(raw_dir)
    inventory = scan_kaggle(KaggleScanConfig(cfg["dataset_name"], raw_dir, tuple(cfg["class_labels"])))
    after = snapshot_raw_dir(raw_dir)
    inventory, clusters = compute_duplicate_clusters(inventory)

    report = validate_kaggle(inventory, clusters)
    check_raw_immutability(before, after, report)

    _write_csv(inventory, processed_dir / "inventory.csv")
    _write_csv(clusters, processed_dir / "duplicate_clusters.csv")
    _write_csv(report.to_frame(), processed_dir / "validation_report.csv")

    n = len(inventory)
    n_exact = int(clusters.loc[clusters["cluster_type"] == "exact", "member_count"].sum())
    n_near = int(clusters.loc[clusters["cluster_type"] == "near", "member_count"].sum())
    digest = inventory["dataset_digest"].iloc[0] if n else ""

    _update_summary_row(
        root,
        {
            "dataset_name": cfg["dataset_name"],
            "n_records": n,
            "n_groups": None,
            "grouping_key_present": False,
            "temporal_key_present": False,
            "exact_dup_rate": (n_exact / n) if n else 0.0,
            "near_dup_rate": (n_near / n) if n else 0.0,
            "dataset_digest": digest,
        },
    )

    class_counts = ", ".join(f"{k}={v}" for k, v in inventory["class_label"].value_counts().items())
    manifest_entry = render_manifest_entry(
        dataset_name=cfg["dataset_name"],
        dataset_digest=digest,
        size_summary=f"{n} images across {inventory['class_label'].nunique()} classes: {class_counts}",
        grouping_key="none — no patient identifier is derivable; undecidable for L3 (methodology §5, §8)",
        temporal_key="none — no EXIF/date metadata present; out of scope for L4 (methodology §3)",
        report=report,
        earliest_mtime=_earliest_mtime(raw_dir),
    )
    return report, manifest_entry


def build_oasis(root: Path) -> tuple[ValidationReport, str]:
    cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    raw_dir = resolve(cfg["raw_dir"], root)
    processed_dir = resolve(cfg["processed_dir"], root)

    before = snapshot_raw_dir(raw_dir)
    imaging, clinical = scan_oasis(OasisScanConfig(cfg["dataset_name"], raw_dir, cfg["clinical_xlsx_name"]))
    after = snapshot_raw_dir(raw_dir)

    report = validate_oasis(imaging, clinical)
    check_raw_immutability(before, after, report)

    _write_csv(imaging, processed_dir / "imaging_inventory.csv")
    _write_csv(clinical, processed_dir / "clinical_metadata.csv")
    _write_csv(report.to_frame(), processed_dir / "validation_report.csv")

    digest = imaging["dataset_digest"].iloc[0] if not imaging.empty else clinical["dataset_digest"].iloc[0]
    grouping_key_present = bool(not imaging.empty and imaging["subject_id"].notna().all())

    _update_summary_row(
        root,
        {
            "dataset_name": cfg["dataset_name"],
            "n_records": len(imaging),
            "n_groups": imaging["subject_id"].nunique() if not imaging.empty else 0,
            "grouping_key_present": grouping_key_present,
            "temporal_key_present": False,
            "exact_dup_rate": None,
            "near_dup_rate": None,
            "dataset_digest": digest,
        },
    )

    manifest_entry = render_manifest_entry(
        dataset_name=cfg["dataset_name"],
        dataset_digest=digest,
        size_summary=(
            f"{len(imaging)} raw acquisitions across {imaging['subject_id'].nunique()} subjects and "
            f"{imaging['session_id'].nunique()} sessions ({len(clinical)} clinical rows total, "
            f"{int(clinical['has_imaging'].sum())} with imaging)"
        ),
        grouping_key=(
            "subject_id — derived from the session folder name, stripped of its _MRy suffix "
            "(methodology §5 L3; a session identifier alone would conflate two sessions of one "
            "subject — see scan_oasis.py's module docstring)"
        ),
        temporal_key="none — no acquisition date field present; out of scope for L4 (methodology §3)",
        report=report,
        earliest_mtime=_earliest_mtime(raw_dir),
    )
    return report, manifest_entry


_BUILDERS = {
    "kaggle_alzheimer_4class": build_kaggle,
    "oasis1": build_oasis,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the M0 dataset inventory.")
    parser.add_argument("--dataset", required=True, choices=sorted(_BUILDERS))
    args = parser.parse_args()

    root = find_repo_root()
    report, manifest_entry = _BUILDERS[args.dataset](root)

    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.detail}")
    print()
    print("--- draft data/MANIFEST.md entry (review before pasting in) ---")
    print(manifest_entry)

    report.raise_if_failed()


if __name__ == "__main__":
    main()
