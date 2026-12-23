"""Compare the structural detector with trivial and heuristic baselines on
both datasets.

    python -m leakaudit.baselines.run_baseline_comparison

Kaggle/L2: structural detector vs. always-clean, always-leaky, and an
exact-duplicate-only heuristic, which cannot see the near-duplicates that
make up 8.07% of the corpus (docs/decisions/0001).

OASIS-1/L3: structural detector vs. always-clean, always-leaky, and a score
threshold ("anomaly") baseline on the same working set and features as the
OASIS L3 experiment. The 0.90 AUROC threshold sits above the 0.782 AUROC
this clinical feature set reaches on the full 235-row cohort.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from leakaudit.audits.structural import audit_structural_split
from leakaudit.baselines.anomaly_threshold import make_anomaly_threshold_detector
from leakaudit.baselines.exact_duplicate_only import audit_exact_duplicate_only
from leakaudit.baselines.trivial import audit_always_clean, audit_always_leaky
from leakaudit.baselines.validate_baselines import compare_detectors, compare_detectors_at_severities
from leakaudit.experiment.oasis_l3_data import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    POSITIVE_LABEL,
    build_labeled_registry_and_features,
    restrict_reference_set,
)
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SEEDS = list(range(20))  # 20 seeds per cell, as in the other validation runs
_TEST_FRACTION = 0.2
_ANOMALY_THRESHOLD = 0.90
# At severity 1.0 (a fully random split) of the 44,000-record corpus, a split
# almost surely separates at least one of the 462 exact-duplicate records, so
# exact_duplicate_only looks as good as the structural detector even though it
# misses the 1,386 near-duplicate clusters (3,549 records). The difference
# shows at low severity: 1/1386 breaks exactly one near-duplicate group per
# trial, and only 195 of those groups contain an exact-duplicate pair.
_KAGGLE_SEVERITIES = [1 / 1386, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _kaggle_detectors_and_registry(root: Path):
    cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    inventory = pd.read_csv(processed_dir / "inventory.csv")

    augmented = registry.merge(inventory[["image_uid", "exact_cluster_id"]], on="image_uid", how="left")

    detectors = {
        "leakaudit_structural": audit_structural_split,
        "always_clean": audit_always_clean,
        "always_leaky": audit_always_leaky,
        "exact_duplicate_only": audit_exact_duplicate_only,
    }
    return cfg["dataset_name"], augmented, detectors


def _oasis_detectors_and_registry(root: Path):
    cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    clinical = pd.read_csv(processed_dir / "clinical_metadata.csv")
    d_ref_partition = pd.read_csv(resolve("data/processed/splits/oasis1/d_ref_partition.csv", root))

    registry_labeled, feature_table = build_labeled_registry_and_features(registry, clinical)
    d_ref_fold = restrict_reference_set(d_ref_partition, registry_labeled)
    working_set_ids = set(d_ref_fold.index[d_ref_fold == "working_set"])
    registry_working_set = registry_labeled.loc[registry_labeled["image_uid"].isin(working_set_ids)]

    anomaly_detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=lambda: StandardScaler(feature_cols=FEATURE_COLUMNS),
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="image_uid",
        label_col=LABEL_COLUMN,
        metric="auroc",
        threshold=_ANOMALY_THRESHOLD,
        positive_label=POSITIVE_LABEL,
    )

    detectors = {
        "leakaudit_structural": audit_structural_split,
        "always_clean": audit_always_clean,
        "always_leaky": audit_always_leaky,
        "anomaly_threshold": anomaly_detector,
    }
    return cfg["dataset_name"], registry_working_set, detectors


def main() -> None:
    root = find_repo_root()

    kaggle_name, kaggle_registry, kaggle_detectors = _kaggle_detectors_and_registry(root)
    oasis_name, oasis_registry, oasis_detectors = _oasis_detectors_and_registry(root)

    kaggle_result = compare_detectors(kaggle_name, "L2", kaggle_registry, kaggle_detectors, _SEEDS, _TEST_FRACTION)
    oasis_result = compare_detectors(oasis_name, "L3", oasis_registry, oasis_detectors, _SEEDS, _TEST_FRACTION)

    combined = pd.concat([oasis_result, kaggle_result], ignore_index=True)
    print(combined.to_string(index=False))

    # The structural and exact-duplicate detectors tie on Kaggle/L2 at the
    # fixed endpoints; a severity sweep shows whether the tie is real.
    severity_detectors = {
        "leakaudit_structural": kaggle_detectors["leakaudit_structural"],
        "exact_duplicate_only": kaggle_detectors["exact_duplicate_only"],
    }
    kaggle_severity_result = compare_detectors_at_severities(
        kaggle_name, "L2", kaggle_registry, severity_detectors, _KAGGLE_SEVERITIES, _SEEDS, _TEST_FRACTION
    )
    print()
    print(kaggle_severity_result.to_string(index=False))

    out_dir = resolve("outputs/baseline-comparison", root)
    _write_csv(combined, out_dir / "metrics" / "baseline_comparison.csv")
    _write_csv(kaggle_severity_result, out_dir / "metrics" / "kaggle_l2_severity_sweep.csv")

    table_lines = [
        "| Dataset | Leakage type | Detector | Detection rate | False positive rate | n undecidable |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in combined.iterrows():
        det = f"{row['detection_rate']:.2f}" if pd.notna(row["detection_rate"]) else "—"
        fpr = f"{row['false_positive_rate']:.2f}" if pd.notna(row["false_positive_rate"]) else "—"
        table_lines.append(
            f"| {row['dataset_name']} | {row['leakage_type']} | {row['detector']} | {det} | {fpr} | {row['n_undecidable']} |"
        )
    table_path = out_dir / "tables" / "baseline_comparison.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text("\n".join(table_lines) + "\n")

    severity_table_lines = [
        "| Severity | Detector | Detection rate | False positive rate | n undecidable |",
        "|---|---|---|---|---|",
    ]
    for _, row in kaggle_severity_result.iterrows():
        severity_table_lines.append(
            f"| {row['severity']:.3f} | {row['detector']} | {row['detection_rate']:.2f} | "
            f"{row['false_positive_rate']:.2f} | {row['n_undecidable']} |"
        )
    severity_table_path = out_dir / "tables" / "kaggle_l2_severity_sweep.md"
    severity_table_path.write_text("\n".join(severity_table_lines) + "\n")

    print(f"\nwrote results to {out_dir}")


if __name__ == "__main__":
    main()
