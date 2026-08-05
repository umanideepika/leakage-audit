"""CLI entry point for M1: read M0's processed inventory tables, build the
identity registry, validate it, write output.

    python -m leakaudit.identity.build_identity --dataset kaggle_alzheimer_4class
    python -m leakaudit.identity.build_identity --dataset oasis1

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from leakaudit.data.validate import ValidationReport
from leakaudit.identity.registry import build_kaggle_identity, build_oasis_identity
from leakaudit.identity.validate_identity import validate_kaggle_identity, validate_oasis_identity
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SUMMARY_PATH_REL = "data/processed/identity_summary.csv"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _update_summary_row(root: Path, row: dict) -> None:
    """Upsert this dataset's row in a dedicated M1 summary table — kept
    separate from M0's `inventory_summary.csv` rather than adding columns to
    it, since M0 is not to be modified for anything short of a bug fix.
    """
    summary_path = resolve(_SUMMARY_PATH_REL, root)
    rows_by_dataset: dict[str, dict] = {}
    if summary_path.is_file():
        for _, existing_row in pd.read_csv(summary_path).iterrows():
            rows_by_dataset[existing_row["dataset_name"]] = existing_row.to_dict()
    rows_by_dataset[row["dataset_name"]] = row

    combined = pd.DataFrame(sorted(rows_by_dataset.values(), key=lambda r: r["dataset_name"]))
    _write_csv(combined, summary_path)


def _require_m0_output(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found — run M0 first: "
            f"python -m leakaudit.data.build_inventory --dataset <name>"
        )
    return pd.read_csv(path)


def _summary_row(dataset_name: str, group_type: str, registry: pd.DataFrame) -> dict:
    return {
        "dataset_name": dataset_name,
        "group_type": group_type,
        "n_records": len(registry),
        "n_groups": int(registry["group_id"].nunique()) if not registry.empty else 0,
        "n_singleton_groups": int(registry["is_singleton"].sum()) if not registry.empty else 0,
        "largest_group_size": int(registry["group_size"].max()) if not registry.empty else 0,
    }


def build_kaggle(root: Path) -> ValidationReport:
    cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    inventory = _require_m0_output(processed_dir / "inventory.csv")

    registry = build_kaggle_identity(inventory, cfg["dataset_name"])
    report = validate_kaggle_identity(registry, inventory)

    _write_csv(registry, processed_dir / "identity_registry.csv")
    _write_csv(report.to_frame(), processed_dir / "identity_validation_report.csv")
    _update_summary_row(root, _summary_row(cfg["dataset_name"], "content_duplicate", registry))
    return report


def build_oasis(root: Path) -> ValidationReport:
    cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    imaging = _require_m0_output(processed_dir / "imaging_inventory.csv")

    registry = build_oasis_identity(imaging, cfg["dataset_name"])
    report = validate_oasis_identity(registry, imaging)

    _write_csv(registry, processed_dir / "identity_registry.csv")
    _write_csv(report.to_frame(), processed_dir / "identity_validation_report.csv")
    _update_summary_row(root, _summary_row(cfg["dataset_name"], "subject", registry))
    return report


_BUILDERS = {
    "kaggle_alzheimer_4class": build_kaggle,
    "oasis1": build_oasis,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the M1 identity registry.")
    parser.add_argument("--dataset", required=True, choices=sorted(_BUILDERS))
    args = parser.parse_args()

    root = find_repo_root()
    report = _BUILDERS[args.dataset](root)

    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.detail}")

    report.raise_if_failed()


if __name__ == "__main__":
    main()
