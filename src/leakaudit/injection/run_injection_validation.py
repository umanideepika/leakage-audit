"""CLI entry point for M3: read M1's identity registries, run the §6.4
dose-response self-test for L3 (OASIS-1) and L2 (Kaggle) — the two leakage
types injectable from M0-M2 alone, per the frozen methodology's own
dataset-role assignment (§5, §6.5) — and write results.

    python -m leakaudit.injection.run_injection_validation

Fails loudly if the ρ = 0 self-test fails anywhere: per methodology §6.4,
that means the comparison is confounded and the cell must be discarded, not
silently reported.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from leakaudit.injection.validate_injection import (
    check_rho0_self_test,
    leaky_rate_by_severity,
    run_dose_response_validation,
)
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SEVERITIES = [0.0, 0.25, 0.5, 0.75, 1.0]  # methodology §6.4: "at least five levels ... including ρ = 0"
_SEEDS = list(range(20))  # methodology §6.6's 20-seeds-per-cell convention
_TEST_FRACTION = 0.2
_SUMMARY_PATH_REL = "data/processed/injection_validation_summary.csv"

_DATASETS_AND_TYPES = [
    ("oasis1", "L3"),
    ("kaggle_alzheimer_4class", "L2"),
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
    failures = []

    for dataset_name, leakage_type in _DATASETS_AND_TYPES:
        registry, processed_dir = _load_registry(root, dataset_name)
        report = run_dose_response_validation(
            registry, dataset_name, leakage_type, _SEVERITIES, _SEEDS, _TEST_FRACTION
        )
        _write_csv(
            report.trials, processed_dir / f"injection_dose_response_{leakage_type.lower()}_trials.csv"
        )

        self_test_passed = check_rho0_self_test(report.trials)
        rates = leaky_rate_by_severity(report.trials)

        print(f"[{dataset_name} / {leakage_type}] rho=0 self-test: {'PASS' if self_test_passed else 'FAIL'}")
        for severity, rate in rates.items():
            print(f"    severity={severity}: leaky_rate={rate:.2f}")

        summary_row = {
            "dataset_name": dataset_name,
            "leakage_type": leakage_type,
            "self_test_passed": self_test_passed,
        }
        for severity, rate in rates.items():
            summary_row[f"leaky_rate_at_{severity}"] = rate
        summary_rows.append(summary_row)

        if not self_test_passed:
            failures.append(f"{dataset_name}/{leakage_type}")

    _write_csv(pd.DataFrame(summary_rows), resolve(_SUMMARY_PATH_REL, root))

    if failures:
        raise RuntimeError(
            f"rho=0 self-test failed for {failures} -- per methodology §6.4 the injection "
            f"harness is confounded for these cells and must not be used to report results"
        )


if __name__ == "__main__":
    main()
