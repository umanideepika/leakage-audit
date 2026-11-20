"""CLI entry point for methodology §7.4, "Organic leakage validation":
evaluates LeakAudit against a real, independently-documented leakage case
(Yagis et al. 2021, Scientific Reports 11:22624 — see
`literature/notes/yagis-2021-brain-mri-leakage.md`), never a synthetic
injection, and reports the result **separately** from every injected-control
experiment (`002-subject-wise-split/`, `003-yagis2021-reproduction/`,
`004-multi-model-comparison/`) per §7.4's own binding rule: "Organic results
are reported separately and never pooled with §7.2."

    python -m leakaudit.organic_validation.run_organic_validation \\
        --config configs/experiment/005-organic-leakage-validation.yaml

Reuses, entirely unmodified:
- `reproductions.yagis2021.slice_dataset` (the real OASIS-1 slice-level
  dataset built for `003-yagis2021-reproduction/` — the "reproduction of
  the original pipeline" §7.4 requires);
- `reproductions.yagis2021.accuracy_scoring.compare_accuracy_under_split_regimes`
  and `splits.strategies.random_split`/`grouped_split` (M2) for the
  detection and accuracy evidence — zero synthetic injection;
- `audits.validate_detector.run_detector_validation` (M2) and
  `baselines.anomaly_threshold` (the earlier baselines milestone) for the
  detector layer;
- `organic_validation.organic_quantification.run_organic_quantification`
  (new this milestone, itself only a new combination of M2's splits with
  M6's `score_arm` and M4b's `build_report`) for Δ_inf/Δ_deg/Δ_tot;
- `experiment.cell_runner.run_quantification_cell` (M3/M4/M6, unmodified)
  for one injected reference point (severity=1.0), kept only to show how
  much the organic and injected mechanisms agree — explicitly not counted
  as organic evidence itself.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from leakaudit.audits.structural import audit_structural_split
from leakaudit.audits.validate_detector import run_detector_validation
from leakaudit.baselines.anomaly_threshold import make_anomaly_threshold_detector
from leakaudit.experiment.cell_runner import run_quantification_cell
from leakaudit.experiment.oasis_l3_data import LABEL_COLUMN, POSITIVE_LABEL
from leakaudit.features.image_features import PIXEL_FEATURE_COLUMNS
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.organic_validation.figures import plot_detector_comparison, plot_organic_vs_injected_delta
from leakaudit.organic_validation.organic_quantification import run_organic_quantification
from leakaudit.reproductions.yagis2021.accuracy_scoring import compare_accuracy_under_split_regimes
from leakaudit.reproductions.yagis2021.figures import plot_accuracy_comparison
from leakaudit.reproductions.yagis2021.slice_dataset import (
    DATASET_NAME,
    build_slice_dataset,
    restrict_reference_set_by_subject,
)
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

# Inherited unchanged from the earlier baselines milestone's hand-reasoned
# choice ("above M5's real 0.782 AUROC on the full clinical-feature
# cohort") -- NOT separately calibrated for this pixel-feature slice task.
# This is exactly why this detector's organic result is flagged
# §7.3-non-compliant below rather than presented on equal footing with the
# threshold-free structural detector.
_ANOMALY_THRESHOLD = 0.90


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _transform_factory():
    return StandardScaler(feature_cols=PIXEL_FEATURE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run methodology §7.4's organic leakage validation stage.")
    parser.add_argument("--config", required=True, help="Path to a configs/experiment/*.yaml file")
    args = parser.parse_args()

    root = find_repo_root()
    config_path = Path(args.config)
    config_path = config_path if config_path.is_absolute() else resolve(args.config, root)
    cfg = load_yaml(config_path)

    dataset_cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(dataset_cfg["processed_dir"], root)
    clinical = pd.read_csv(processed_dir / "clinical_metadata.csv")
    d_ref_partition = pd.read_csv(resolve("data/processed/splits/oasis1/d_ref_partition.csv", root))
    raw_dir = resolve(dataset_cfg["raw_dir"], root)
    interim_dir = resolve(cfg["slice_interim_dir"], root)

    print("building the organic case's slice-level dataset (real OASIS-1 MRI volumes, cached after first run)...")
    registry, feature_table, skipped_subjects = build_slice_dataset(clinical, raw_dir, interim_dir)
    if skipped_subjects:
        print(f"  skipped subjects with no mpr-1 acquisition: {skipped_subjects}")

    d_ref_fold = restrict_reference_set_by_subject(d_ref_partition, registry)
    working_set_ids = set(d_ref_fold.index[d_ref_fold == "working_set"])
    d_ref_ids = set(d_ref_fold.index[d_ref_fold == "d_ref"])
    registry_ws = registry.loc[registry["image_uid"].isin(working_set_ids)]
    d_ref_ft = feature_table.loc[feature_table["image_uid"].isin(d_ref_ids)]
    print(
        f"working set: {registry_ws['image_uid'].nunique()} slices / {registry_ws['group_id'].nunique()} subjects | "
        f"D_ref: {len(d_ref_ft)} slices / {d_ref_ft['subject_id'].nunique()} subjects"
    )

    git_commit = _git_commit(root)
    out_dir = resolve(f"outputs/{cfg['experiment_id']}", root)

    # -- 1. Detector layer: zero synthetic injection (random_split/grouped_split, M2) --
    structural_report = run_detector_validation(
        registry_ws, DATASET_NAME, "L3", cfg["seeds"], cfg["test_fraction"], detector_fn=audit_structural_split
    )
    print(
        f"structural detector: detection_rate={structural_report.detection_rate} "
        f"false_positive_rate={structural_report.false_positive_rate} n_undecidable={structural_report.n_undecidable}"
    )

    anomaly_detector = make_anomaly_threshold_detector(
        feature_table=feature_table,
        transform_factory=_transform_factory,
        model_factory=lambda: LogisticRegressionModel(seed=0),
        record_id_col="image_uid",
        label_col=LABEL_COLUMN,
        metric="auroc",
        threshold=_ANOMALY_THRESHOLD,
        positive_label=POSITIVE_LABEL,
    )
    anomaly_report = run_detector_validation(
        registry_ws, DATASET_NAME, "L3", cfg["seeds"], cfg["test_fraction"], detector_fn=anomaly_detector
    )
    print(
        f"anomaly-threshold detector (§7.3 NOT met -- see module docstring): "
        f"detection_rate={anomaly_report.detection_rate} false_positive_rate={anomaly_report.false_positive_rate} "
        f"n_undecidable={anomaly_report.n_undecidable}"
    )

    detector_rows = [
        {
            "detector": "structural (M2)",
            "detection_rate": structural_report.detection_rate,
            "false_positive_rate": structural_report.false_positive_rate,
            "n_undecidable": structural_report.n_undecidable,
            "sec73_compliant": True,  # threshold-free: nothing to tune, so "tune on held-out data" is vacuously met
        },
        {
            "detector": "anomaly-threshold (baseline)",
            "detection_rate": anomaly_report.detection_rate,
            "false_positive_rate": anomaly_report.false_positive_rate,
            "n_undecidable": anomaly_report.n_undecidable,
            "sec73_compliant": False,  # threshold hand-set, not tuned on a held-out subset
        },
    ]
    _write_csv(pd.DataFrame(detector_rows), out_dir / "metrics" / "detector_outputs.csv")

    # -- 2. Accuracy under the literal organic split mechanism (Yagis et al.'s own metric) --
    clean_accs, leaky_accs = compare_accuracy_under_split_regimes(
        registry_ws, feature_table, _transform_factory, lambda seed: LogisticRegressionModel(seed=seed),
        cfg["seeds"], cfg["test_fraction"], "image_uid", LABEL_COLUMN,
    )
    accuracy_df = pd.DataFrame(
        {"seed": cfg["seeds"], "accuracy_subject_level_clean": clean_accs, "accuracy_slice_level_leaky": leaky_accs}
    )
    _write_csv(accuracy_df, out_dir / "metrics" / "accuracy_comparison.csv")
    print(
        f"accuracy: clean={sum(clean_accs)/len(clean_accs):.4f} | leaky={sum(leaky_accs)/len(leaky_accs):.4f}"
    )

    # -- 3. Organic Δ_inf/Δ_deg/Δ_tot: zero synthetic injection --
    organic_report, organic_failed, organic_group, organic_group_error = run_organic_quantification(
        dataset_name=DATASET_NAME,
        leakage_type="L3",
        registry_working_set=registry_ws,
        feature_table=feature_table,
        d_ref_feature_table=d_ref_ft,
        transform_factory=_transform_factory,
        model_factory_by_seed=lambda seed: LogisticRegressionModel(seed=seed),
        record_id_col="image_uid",
        label_col=LABEL_COLUMN,
        metric=cfg["metric"],
        seeds=cfg["seeds"],
        test_fraction=cfg["test_fraction"],
        config_path=args.config,
        git_commit=git_commit,
        bootstrap_seed=cfg["bootstrap_seed"],
        positive_label=POSITIVE_LABEL,
        sesoi=cfg.get("sesoi"),
        group_col="subject_id",
    )
    if organic_report is not None:
        print(
            f"organic Δ_inf={organic_report.delta_inf.point_estimate:.4f} "
            f"[{organic_report.delta_inf.lower:.4f}, {organic_report.delta_inf.upper:.4f}] "
            f"({organic_report.n_seeds}/{len(cfg['seeds'])} seeds ok)"
        )
        organic_row = organic_report.to_frame()
        organic_row["group_bootstrap_error"] = organic_group_error
        if organic_group is not None:  # subject-level intervals next to the seed-level ones (same columns as 002-004)
            for name, ci in organic_group.intervals.items():
                organic_row[f"group_delta_{name}_lower"] = ci.lower
                organic_row[f"group_delta_{name}_upper"] = ci.upper
            organic_row["group_n_subjects"] = organic_group.n_groups
            organic_row["group_n_resamples_used"] = organic_group.n_resamples_used
            print(
                f"organic Δ_inf subject-level interval [{organic_group.intervals['inf'].lower:.4f}, "
                f"{organic_group.intervals['inf'].upper:.4f}] ({organic_group.n_groups} subjects)"
            )
        _write_csv(organic_row, out_dir / "metrics" / "organic_quantification.csv")
    else:
        print(f"organic quantification undecided: only {len(cfg['seeds']) - len(organic_failed)} seeds survived")
    for seed, reason in organic_failed:
        print(f"    seed {seed} failed: {reason}")

    # -- 4. Injected reference point (severity=1.0) -- NOT organic evidence, kept only for comparison --
    injected_cell = run_quantification_cell(
        dataset_name=DATASET_NAME,
        leakage_type="L3",
        registry_working_set=registry_ws,
        feature_table=feature_table,
        d_ref_feature_table=d_ref_ft,
        transform_factory=_transform_factory,
        model_factory_by_seed=lambda seed: LogisticRegressionModel(seed=seed),
        record_id_col="image_uid",
        label_col=LABEL_COLUMN,
        metric=cfg["metric"],
        severity=1.0,
        seeds=cfg["seeds"],
        test_fraction=cfg["test_fraction"],
        config_path=args.config,
        git_commit=git_commit,
        bootstrap_seed=cfg["bootstrap_seed"],
        positive_label=POSITIVE_LABEL,
        sesoi=cfg.get("sesoi"),
    )
    injected_report = injected_cell.report
    if injected_report is not None:
        print(
            f"[reference only, NOT organic evidence] injected severity=1.0 Δ_inf="
            f"{injected_report.delta_inf.point_estimate:.4f} "
            f"[{injected_report.delta_inf.lower:.4f}, {injected_report.delta_inf.upper:.4f}]"
        )
        _write_csv(injected_report.to_frame(), out_dir / "metrics" / "injected_reference_quantification.csv")

    # -- Tables --
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    detector_table_lines = [
        "| Detector | Detection rate | False positive rate | n undecidable | §7.3 held-out threshold tuning |",
        "|---|---|---|---|---|",
    ]
    for row in detector_rows:
        compliant = "met (threshold-free)" if row["sec73_compliant"] else "**not met** (hand-set threshold)"
        detector_table_lines.append(
            f"| {row['detector']} | {row['detection_rate']} | {row['false_positive_rate']} | "
            f"{row['n_undecidable']} | {compliant} |"
        )
    (tables_dir / "detector_outputs.md").write_text("\n".join(detector_table_lines) + "\n")

    clean_mean, leaky_mean = sum(clean_accs) / len(clean_accs), sum(leaky_accs) / len(leaky_accs)
    our_inflation_pct = 100.0 * (leaky_mean - clean_mean) / clean_mean if clean_mean > 0 else float("nan")
    accuracy_table = (
        "| Regime | Mean accuracy | n seeds |\n"
        "|---|---|---|\n"
        f"| Subject-level split (clean) | {clean_mean:.4f} | {len(clean_accs)} |\n"
        f"| Slice-level split (leaky) | {leaky_mean:.4f} | {len(leaky_accs)} |\n"
        f"| **Accuracy inflation (this organic case)** | **{our_inflation_pct:+.1f}%** | — |\n"
        f"| Accuracy inflation, OASIS (Yagis et al. 2021, reported) | **+30%** | — |\n"
    )
    (tables_dir / "accuracy_comparison.md").write_text(accuracy_table)

    def _fmt_report(rep):
        if rep is None:
            return "undecided"
        return (
            f"Δ_inf={rep.delta_inf.point_estimate:.4f} [{rep.delta_inf.lower:.4f}, {rep.delta_inf.upper:.4f}] | "
            f"Δ_deg={rep.delta_deg.point_estimate:.4f} [{rep.delta_deg.lower:.4f}, {rep.delta_deg.upper:.4f}] | "
            f"Δ_tot={rep.delta_tot.point_estimate:.4f} [{rep.delta_tot.lower:.4f}, {rep.delta_tot.upper:.4f}]"
        )

    quant_table = (
        "| Source | Synthetic injection used | Result |\n"
        "|---|---|---|\n"
        f"| Organic (random_split/grouped_split) | **no** | {_fmt_report(organic_report)} |\n"
        f"| Injected reference, severity=1.0 | yes (construct_arms, M3) | {_fmt_report(injected_report)} |\n"
    )
    (tables_dir / "quantification_comparison.md").write_text(quant_table)

    # -- Figures --
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_comparison(clean_accs, leaky_accs, figures_dir / "accuracy_comparison.png")
    plot_detector_comparison(detector_rows, figures_dir / "detector_comparison.png")
    plot_organic_vs_injected_delta(organic_report, injected_report, figures_dir / "organic_vs_injected_delta.png")

    # -- Provenance --
    resolved = dict(cfg)
    resolved["git_commit"] = git_commit
    resolved["organic_case"] = "Yagis et al. 2021, Scientific Reports 11:22624 (doi:10.1038/s41598-021-01681-w)"
    resolved["skipped_subjects"] = list(skipped_subjects)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))

    print(f"\nwrote results to {out_dir}")


if __name__ == "__main__":
    main()
