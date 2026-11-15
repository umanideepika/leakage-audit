"""CLI entry point for the Yagis et al. 2021 reproduction: builds a
slice-level OASIS-1 dataset (`slice_dataset.py`) and runs it through
LeakAudit's own, entirely unmodified M1-M6 machinery, to compare:

- **reported performance** -- Yagis et al. 2021's published accuracy
  inflation (slice-level vs. subject-level split), hardcoded in
  `figures.YAGIS_REPORTED_INFLATION_PCT` from the verified literature note;
- **this reproduction's own accuracy** under the same two split regimes,
  using `splits.strategies.random_split`/`grouped_split` (M2) directly --
  the literal record-pooled-random-split / whole-subject-grouped mechanism
  Yagis et al. describe;
- **LeakAudit's Δ_inf / Δ_deg / Δ_tot** (M4/M6's difference-in-differences
  estimator against `D_ref`), which requires the severity-parameterized
  `construct_arms` (M3) rather than the literal `random_split` above -- a
  necessary, explicitly-flagged deviation, not a silent substitution;
- **LeakAudit's own structural detector's verdicts** (M2's
  `run_detector_validation`, unmodified) on the same random/grouped splits.

    python -m leakaudit.reproductions.yagis2021.run_reproduction \\
        --config configs/experiment/003-yagis2021-reproduction.yaml

See experiments/003-yagis2021-reproduction/README.md for the full account of
what is an exact reproduction, what is a necessary deviation, and what
remains a limitation.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from leakaudit.audits.validate_detector import run_detector_validation
from leakaudit.experiment.cell_runner import run_quantification_cell
from leakaudit.experiment.run_experiment import _add_group_bootstrap_columns
from leakaudit.experiment.oasis_l3_data import LABEL_COLUMN, POSITIVE_LABEL
from leakaudit.experiment.tables import render_markdown_table
from leakaudit.features.image_features import PIXEL_FEATURE_COLUMNS
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.reproductions.yagis2021.accuracy_scoring import compare_accuracy_under_split_regimes
from leakaudit.reproductions.yagis2021.figures import (
    plot_accuracy_comparison,
    plot_delta_severity_sweep,
    plot_example_slices,
)
from leakaudit.reproductions.yagis2021.slice_dataset import (
    DATASET_NAME,
    build_slice_dataset,
    restrict_reference_set_by_subject,
)
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve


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
    parser = argparse.ArgumentParser(description="Run the Yagis et al. 2021 reproduction.")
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

    print("building slice-level dataset from raw MRI volumes (cached to data/interim/ after the first run)...")
    registry, feature_table, skipped_subjects = build_slice_dataset(clinical, raw_dir, interim_dir)
    if skipped_subjects:
        print(f"  skipped {len(skipped_subjects)} labeled subject(s) with no mpr-1 acquisition on disk: {skipped_subjects}")

    d_ref_fold = restrict_reference_set_by_subject(d_ref_partition, registry)
    working_set_ids = set(d_ref_fold.index[d_ref_fold == "working_set"])
    d_ref_ids = set(d_ref_fold.index[d_ref_fold == "d_ref"])
    registry_ws = registry.loc[registry["image_uid"].isin(working_set_ids)]
    d_ref_feature_table = feature_table.loc[feature_table["image_uid"].isin(d_ref_ids)]

    print(
        f"working set: {registry_ws['image_uid'].nunique()} slices / {registry_ws['group_id'].nunique()} subjects | "
        f"D_ref: {len(d_ref_feature_table)} slices / {d_ref_feature_table['subject_id'].nunique()} subjects"
    )

    git_commit = _git_commit(root)
    out_dir = resolve(f"outputs/{cfg['experiment_id']}", root)

    # -- 1. Accuracy comparison (Yagis et al.'s own metric and split mechanism) --
    clean_accs, leaky_accs = compare_accuracy_under_split_regimes(
        registry_ws, feature_table, _transform_factory, lambda seed: LogisticRegressionModel(seed=seed),
        cfg["seeds"], cfg["test_fraction"], "image_uid", LABEL_COLUMN,
    )
    accuracy_df = pd.DataFrame(
        {"seed": cfg["seeds"], "accuracy_subject_level_clean": clean_accs, "accuracy_slice_level_leaky": leaky_accs}
    )
    _write_csv(accuracy_df, out_dir / "metrics" / "accuracy_comparison.csv")
    clean_mean, leaky_mean = float(np.mean(clean_accs)), float(np.mean(leaky_accs))
    our_inflation_pct = 100.0 * (leaky_mean - clean_mean) / clean_mean if clean_mean > 0 else float("nan")
    print(
        f"accuracy: clean={clean_mean:.4f} (sd={np.std(clean_accs):.4f}) | "
        f"leaky={leaky_mean:.4f} (sd={np.std(leaky_accs):.4f}) | inflation={our_inflation_pct:+.1f}%"
    )

    # -- 2. Detector outputs (M2, unmodified, same random/grouped mechanism) --
    detector_report = run_detector_validation(
        registry_ws, DATASET_NAME, "L3", cfg["seeds"], cfg["test_fraction"]
    )
    detector_df = pd.DataFrame(
        [
            {
                "dataset_name": DATASET_NAME,
                "leakage_type": "L3",
                "n_seeds": detector_report.n_seeds,
                "detection_rate": detector_report.detection_rate,
                "false_positive_rate": detector_report.false_positive_rate,
                "n_undecidable": detector_report.n_undecidable,
            }
        ]
    )
    _write_csv(detector_df, out_dir / "metrics" / "detector_outputs.csv")
    print(
        f"detector: detection_rate={detector_report.detection_rate} "
        f"false_positive_rate={detector_report.false_positive_rate} n_undecidable={detector_report.n_undecidable}"
    )

    # -- 3. Delta quantification: severity sweep (M3/M4/M6, unmodified) --
    quant_results = []
    for severity in cfg["severities"]:
        result = run_quantification_cell(
            dataset_name=DATASET_NAME,
            leakage_type="L3",
            registry_working_set=registry_ws,
            feature_table=feature_table,
            d_ref_feature_table=d_ref_feature_table,
            transform_factory=_transform_factory,
            model_factory_by_seed=lambda seed: LogisticRegressionModel(seed=seed),
            record_id_col="image_uid",
            label_col=LABEL_COLUMN,
            metric=cfg["metric"],
            severity=severity,
            seeds=cfg["seeds"],
            test_fraction=cfg["test_fraction"],
            config_path=args.config,
            git_commit=git_commit,
            bootstrap_seed=cfg["bootstrap_seed"],
            positive_label=POSITIVE_LABEL,
            sesoi=cfg.get("sesoi"),
            group_col="subject_id",
            group_bootstrap_resamples=cfg.get("group_bootstrap_resamples", 2000),
        )
        quant_results.append(result)
        status = f"Δ_inf={result.report.delta_inf.point_estimate:.4f}" if result.report else "undecided"
        print(f"[severity={severity}] seeds {result.n_seeds_succeeded}/{result.n_seeds_requested} ok | {status}")

    metrics_rows = []
    for r in quant_results:
        if r.report is not None:
            row = r.report.to_frame()
            row["n_seeds_succeeded"] = r.n_seeds_succeeded
            row["n_seeds_requested"] = r.n_seeds_requested
        else:
            row = pd.DataFrame(
                [
                    {
                        "dataset_name": r.dataset_name,
                        "leakage_type": r.leakage_type,
                        "severity": r.severity,
                        "n_seeds_succeeded": r.n_seeds_succeeded,
                        "n_seeds_requested": r.n_seeds_requested,
                    }
                ]
            )
        row = _add_group_bootstrap_columns(row, r)
        metrics_rows.append(row)
    _write_csv(pd.concat(metrics_rows, ignore_index=True), out_dir / "metrics" / "quantification.csv")

    # -- Tables --
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "quantification.md").write_text(render_markdown_table(quant_results))

    accuracy_table = (
        "| Regime | Mean accuracy | SD | n seeds |\n"
        "|---|---|---|---|\n"
        f"| Subject-level split (clean) | {clean_mean:.4f} | {np.std(clean_accs):.4f} | {len(clean_accs)} |\n"
        f"| Slice-level split (leaky) | {leaky_mean:.4f} | {np.std(leaky_accs):.4f} | {len(leaky_accs)} |\n"
        f"| **Accuracy inflation (this reproduction)** | **{our_inflation_pct:+.1f}%** | — | — |\n"
        f"| Accuracy inflation, OASIS (Yagis et al. 2021, reported) | **+30%** | — | — |\n"
    )
    (tables_dir / "accuracy_comparison.md").write_text(accuracy_table)

    detector_table = (
        "| Dataset | Leakage type | Detection rate | False positive rate | n undecidable |\n"
        "|---|---|---|---|---|\n"
        f"| {DATASET_NAME} | L3 | {detector_report.detection_rate} | "
        f"{detector_report.false_positive_rate} | {detector_report.n_undecidable} |\n"
    )
    (tables_dir / "detector_outputs.md").write_text(detector_table)

    # -- Figures --
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_comparison(clean_accs, leaky_accs, figures_dir / "accuracy_comparison.png")
    plot_delta_severity_sweep(quant_results, figures_dir / "delta_inf_severity_sweep.png")

    example_subjects = sorted(registry_ws["group_id"].unique())[:3]
    slice_paths_by_subject = {}
    for subject_id in example_subjects:
        subject_dir = interim_dir / subject_id
        paths = sorted(subject_dir.glob("*.png"))
        slice_paths_by_subject[subject_id] = paths
    plot_example_slices(slice_paths_by_subject, figures_dir / "example_slices.png")

    # -- Provenance --
    resolved = dict(cfg)
    resolved["git_commit"] = git_commit
    resolved["skipped_subjects"] = list(skipped_subjects)
    resolved["n_working_set_slices"] = int(registry_ws["image_uid"].nunique())
    resolved["n_working_set_subjects"] = int(registry_ws["group_id"].nunique())
    resolved["n_d_ref_slices"] = int(len(d_ref_feature_table))
    resolved["n_d_ref_subjects"] = int(d_ref_feature_table["subject_id"].nunique())
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))

    print(f"wrote results to {out_dir}")


if __name__ == "__main__":
    main()
