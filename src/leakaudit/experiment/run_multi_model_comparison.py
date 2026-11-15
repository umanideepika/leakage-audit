"""CLI entry point: runs M6's existing quantification pipeline
(`cell_runner.run_quantification_cell`, unmodified) once per model family,
over the same dataset, splits, `D_ref`, and severities `run_experiment.py`
already uses for `experiments/002-subject-wise-split/` — extending that
experiment across model families rather than replacing or redesigning it.

    python -m leakaudit.experiment.run_multi_model_comparison \\
        --config configs/experiment/004-multi-model-comparison.yaml

Every module this script calls is reused exactly as M0-M6 built it:
`oasis_l3_data` (M6), `cell_runner`/`arm_scoring` (M6), `construct_arms` (M3),
`StandardScaler` (M5), `tables.render_markdown_table` (M6), and
`audits.validate_detector.run_detector_validation` (M2) for the detection
comparison. The only new code is the three `models.classifier` model
classes (an additive use of that module's existing `model_factory`
extension point) and this orchestration script itself.

**Detection results are computed once, not once per model.**
`audit_structural_split` (M2) verdicts a split from `group_id` alone; it
never fits a model. Running it separately per model family would just
repeat an identical result three times and imply a dependency that does not
exist — the multi-model analysis in RESULTS.md explains why this is itself
a finding, not an oversight.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

from leakaudit.audits.validate_detector import run_detector_validation
from dataclasses import replace as _dc_replace

from leakaudit.evaluation.group_bootstrap import group_bootstrap_deltas
from leakaudit.experiment.cell_runner import run_quantification_cell
from leakaudit.experiment.run_experiment import _add_group_bootstrap_columns


def _with_group_bootstrap(result, cfg):
    """Subject-level intervals computed after timing, so runtime reflects
    model fitting only."""
    if result.predictions is None or result.n_seeds_succeeded < 2:
        return result
    try:
        gb = group_bootstrap_deltas(result.predictions, seed=cfg["bootstrap_seed"],
                                    n_resamples=cfg.get("group_bootstrap_resamples", 2000))
        return _dc_replace(result, group_bootstrap=gb)
    except ValueError as exc:
        return _dc_replace(result, group_bootstrap_error=str(exc))
from leakaudit.experiment.multi_model_figures import (
    plot_delta_comparison_bars,
    plot_delta_inf_by_model,
    plot_runtime_comparison,
)
from leakaudit.experiment.oasis_l3_data import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    POSITIVE_LABEL,
    build_labeled_registry_and_features,
    restrict_reference_set,
)
from leakaudit.experiment.tables import render_markdown_table
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LinearSVMModel, LogisticRegressionModel, RandomForestModel
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_MODEL_FACTORIES = {
    "logistic_regression": LogisticRegressionModel,
    "linear_svm": LinearSVMModel,
    "random_forest": RandomForestModel,
}

_SUPPORTED = {"dataset_name": "oasis1", "leakage_type": "L3"}


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_oasis_inputs(root: Path):
    dataset_cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(dataset_cfg["processed_dir"], root)
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    clinical = pd.read_csv(processed_dir / "clinical_metadata.csv")
    d_ref_path = resolve("data/processed/splits/oasis1/d_ref_partition.csv", root)
    if not d_ref_path.is_file():
        raise FileNotFoundError(f"{d_ref_path} not found -- run M4a first")
    d_ref_partition = pd.read_csv(d_ref_path)
    return registry, clinical, d_ref_partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M6's quantification pipeline across model families.")
    parser.add_argument("--config", required=True, help="Path to a configs/experiment/*.yaml file")
    args = parser.parse_args()

    root = find_repo_root()
    config_path = Path(args.config)
    config_path = config_path if config_path.is_absolute() else resolve(args.config, root)
    cfg = load_yaml(config_path)

    if cfg["dataset_name"] != _SUPPORTED["dataset_name"] or cfg["leakage_type"] != _SUPPORTED["leakage_type"]:
        raise ValueError(
            f"currently supports only dataset_name={_SUPPORTED['dataset_name']!r}, "
            f"leakage_type={_SUPPORTED['leakage_type']!r} (got {cfg['dataset_name']!r}, {cfg['leakage_type']!r})"
        )
    unknown_models = set(cfg["models"]) - set(_MODEL_FACTORIES)
    if unknown_models:
        raise ValueError(f"unknown model(s) in config: {unknown_models} (known: {sorted(_MODEL_FACTORIES)})")

    registry, clinical, d_ref_partition = _load_oasis_inputs(root)
    registry_labeled, feature_table = build_labeled_registry_and_features(registry, clinical)
    d_ref_fold = restrict_reference_set(d_ref_partition, registry_labeled)

    working_set_ids = set(d_ref_fold.index[d_ref_fold == "working_set"])
    registry_working_set = registry_labeled.loc[registry_labeled["image_uid"].isin(working_set_ids)]
    d_ref_ids = set(d_ref_fold.index[d_ref_fold == "d_ref"])
    d_ref_feature_table = feature_table.loc[feature_table["image_uid"].isin(d_ref_ids)]

    print(
        f"working set: {registry_working_set['image_uid'].nunique()} records / "
        f"{registry_working_set['group_id'].nunique()} subjects | "
        f"D_ref: {len(d_ref_feature_table)} records / {d_ref_feature_table['subject_id'].nunique()} subjects"
    )

    git_commit = _git_commit(root)
    out_dir = resolve(f"outputs/{cfg['experiment_id']}", root)

    # -- Detection results: computed once, shared across all models (see module docstring) --
    detector_report = run_detector_validation(
        registry_working_set, cfg["dataset_name"], cfg["leakage_type"], cfg["seeds"], cfg["test_fraction"]
    )
    print(
        f"detector (model-independent): detection_rate={detector_report.detection_rate} "
        f"false_positive_rate={detector_report.false_positive_rate} n_undecidable={detector_report.n_undecidable}"
    )
    detector_df = pd.DataFrame(
        [
            {
                "dataset_name": cfg["dataset_name"],
                "leakage_type": cfg["leakage_type"],
                "n_seeds": detector_report.n_seeds,
                "detection_rate": detector_report.detection_rate,
                "false_positive_rate": detector_report.false_positive_rate,
                "n_undecidable": detector_report.n_undecidable,
            }
        ]
    )
    _write_csv(detector_df, out_dir / "metrics" / "detector_outputs.csv")

    # -- Quantification: one severity sweep per model family --
    results_by_model: dict = {}
    runtime_rows: list = []
    all_metrics_rows = []

    for model_name in cfg["models"]:
        model_cls = _MODEL_FACTORIES[model_name]
        print(f"\n=== model: {model_name} ===")
        model_results = []

        for severity in cfg["severities"]:
            start = time.perf_counter()
            result = run_quantification_cell(
                dataset_name=cfg["dataset_name"],
                leakage_type=cfg["leakage_type"],
                registry_working_set=registry_working_set,
                feature_table=feature_table,
                d_ref_feature_table=d_ref_feature_table,
                transform_factory=lambda: StandardScaler(feature_cols=FEATURE_COLUMNS),
                model_factory_by_seed=lambda seed, mc=model_cls: mc(seed=seed),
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
                group_bootstrap_resamples=0,  # bootstrapped below, outside the timed region
            )
            elapsed = time.perf_counter() - start
            result = _with_group_bootstrap(result, cfg)
            model_results.append(result)

            n_ok = max(result.n_seeds_succeeded, 1)
            runtime_rows.append(
                {
                    "model": model_name,
                    "severity": severity,
                    "total_seconds": elapsed,
                    "seconds_per_seed_pair": elapsed / n_ok,
                }
            )

            status = f"Δ_inf={result.report.delta_inf.point_estimate:.4f}" if result.report else "undecided"
            print(
                f"[severity={severity}] seeds {result.n_seeds_succeeded}/{result.n_seeds_requested} ok | "
                f"{status} | {elapsed:.2f}s ({elapsed / n_ok:.3f}s/seed)"
            )

            if result.report is not None:
                row = result.report.to_frame()
                row["model"] = model_name
                row["n_seeds_succeeded"] = result.n_seeds_succeeded
                row["n_seeds_requested"] = result.n_seeds_requested
                row["runtime_total_seconds"] = elapsed
                row["runtime_seconds_per_seed_pair"] = elapsed / n_ok
            else:
                row = pd.DataFrame(
                    [
                        {
                            "dataset_name": result.dataset_name,
                            "leakage_type": result.leakage_type,
                            "severity": result.severity,
                            "model": model_name,
                            "n_seeds_succeeded": result.n_seeds_succeeded,
                            "n_seeds_requested": result.n_seeds_requested,
                            "runtime_total_seconds": elapsed,
                            "runtime_seconds_per_seed_pair": elapsed / n_ok,
                        }
                    ]
                )
            row = _add_group_bootstrap_columns(row, result)
            all_metrics_rows.append(row)

        results_by_model[model_name] = model_results
        (out_dir / "tables").mkdir(parents=True, exist_ok=True)
        (out_dir / "tables" / f"quantification_{model_name}.md").write_text(render_markdown_table(model_results))

    _write_csv(pd.concat(all_metrics_rows, ignore_index=True), out_dir / "metrics" / "quantification_by_model.csv")
    _write_csv(pd.DataFrame(runtime_rows), out_dir / "metrics" / "runtime.csv")

    # -- Combined comparison table --
    comparison_lines = [
        "| Model | Severity | Δ_inf (95% CI) | Δ_deg (95% CI) | Δ_tot (95% CI) | s/seed |",
        "|---|---|---|---|---|---|",
    ]
    for model_name, model_results in results_by_model.items():
        for r in model_results:
            rt = next(
                row["seconds_per_seed_pair"]
                for row in runtime_rows
                if row["model"] == model_name and row["severity"] == r.severity
            )
            if r.report is None:
                comparison_lines.append(f"| {model_name} | {r.severity} | undecided | — | — | {rt:.3f} |")
                continue
            rep = r.report

            def _fmt(ci):
                return f"{ci.point_estimate:.4f} [{ci.lower:.4f}, {ci.upper:.4f}]"

            comparison_lines.append(
                f"| {model_name} | {r.severity} | {_fmt(rep.delta_inf)} | {_fmt(rep.delta_deg)} | "
                f"{_fmt(rep.delta_tot)} | {rt:.3f} |"
            )
    (out_dir / "tables" / "model_comparison.md").write_text("\n".join(comparison_lines) + "\n")

    detector_table = (
        "| Dataset | Leakage type | Detection rate | False positive rate | n undecidable | Applies to |\n"
        "|---|---|---|---|---|---|\n"
        f"| {cfg['dataset_name']} | {cfg['leakage_type']} | {detector_report.detection_rate} | "
        f"{detector_report.false_positive_rate} | {detector_report.n_undecidable} | "
        f"all models (model-independent) |\n"
    )
    (out_dir / "tables" / "detector_outputs.md").write_text(detector_table)

    # -- Figures --
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_delta_inf_by_model(results_by_model, figures_dir / "delta_inf_by_model.png")
    plot_delta_comparison_bars(results_by_model, severity=1.0, out_path=figures_dir / "delta_comparison_severity1.png")
    plot_runtime_comparison(runtime_rows, figures_dir / "runtime_by_model.png")

    # -- Provenance --
    resolved = dict(cfg)
    resolved["git_commit"] = git_commit
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))

    print(f"\nwrote results to {out_dir}")


if __name__ == "__main__":
    main()
