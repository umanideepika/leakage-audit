"""CLI entry point for M2: read M1's identity registries, validate the
structural detector on real data via positive/negative controls (methodology
§7.2), write results.

    python -m leakaudit.audits.run_structural_audit

Runs all four (dataset, leakage_type) combinations the frozen methodology's
own dataset-role assignment implies: OASIS-1 is the L3 benchmark and Kaggle
the L2 benchmark (§5, §6.5). The other two combinations — L2 on OASIS (no
duplicate-cluster structure was ever built for it in M0) and L3 on Kaggle (no
patient identifier exists, per §5/§8) — are run anyway, deliberately, as a
live check that the detector's `undecidable` guard actually fires on real
data rather than only in synthetic tests.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from leakaudit.audits.validate_detector import run_detector_validation
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SEEDS = list(range(20))  # matches the 20-seeds-per-cell convention fixed in methodology §6.6
_TEST_FRACTION = 0.2
_SUMMARY_PATH_REL = "data/processed/detector_validation_summary.csv"

_DATASETS_AND_TYPES = [
    ("oasis1", "L3"),
    ("oasis1", "L2"),
    ("kaggle_alzheimer_4class", "L2"),
    ("kaggle_alzheimer_4class", "L3"),
]


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_registry(root: Path, dataset_name: str) -> tuple[pd.DataFrame, Path]:
    cfg = load_yaml(resolve(f"configs/data/{dataset_name}.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    path = processed_dir / "identity_registry.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found — run M1 first: "
            f"python -m leakaudit.identity.build_identity --dataset {dataset_name}"
        )
    return pd.read_csv(path), processed_dir


def main() -> None:
    root = find_repo_root()
    summary_rows = []

    for dataset_name, leakage_type in _DATASETS_AND_TYPES:
        registry, processed_dir = _load_registry(root, dataset_name)
        report = run_detector_validation(registry, dataset_name, leakage_type, _SEEDS, _TEST_FRACTION)

        _write_csv(report.trials, processed_dir / f"structural_audit_{leakage_type.lower()}_trials.csv")
        summary_rows.append(
            {
                "dataset_name": report.dataset_name,
                "leakage_type": report.leakage_type,
                "n_seeds": report.n_seeds,
                "detection_rate": report.detection_rate,
                "false_positive_rate": report.false_positive_rate,
                "n_undecidable": report.n_undecidable,
            }
        )
        print(
            f"[{dataset_name} / {leakage_type}] "
            f"detection_rate={report.detection_rate} false_positive_rate={report.false_positive_rate} "
            f"undecidable={report.n_undecidable}/{2 * len(_SEEDS)}"
        )

    _write_csv(pd.DataFrame(summary_rows), resolve(_SUMMARY_PATH_REL, root))


if __name__ == "__main__":
    main()
