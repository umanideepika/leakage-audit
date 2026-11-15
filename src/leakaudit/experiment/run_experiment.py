"""CLI entry point for M6: runs the full quantification pipeline for one
experiment config, reusing M0-M5 throughout, writing publication-ready
results to `outputs/<experiment-id>/` per that directory's established
convention (`outputs/README.md`).

    python -m leakaudit.experiment.run_experiment --config configs/experiment/002-subject-wise-split.yaml

Currently supports only `dataset_name: oasis1`, `leakage_type: L3` — the one
leakage type with a dataset able to host a reference set (methodology
§6.1, §6.5); see `cell_runner.py`'s module docstring for why L2 is refused
rather than silently attempted.

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from leakaudit.experiment.cell_runner import run_quantification_cell
from leakaudit.experiment.oasis_l3_data import (
    FEATURE_COLUMNS,
    LABEL_COLUMN,
    POSITIVE_LABEL,
    build_labeled_registry_and_features,
    restrict_reference_set,
)
from leakaudit.experiment.tables import render_markdown_table
from leakaudit.features.transforms import StandardScaler
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SUPPORTED = {"dataset_name": "oasis1", "leakage_type": "L3"}


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _add_group_bootstrap_columns(row: pd.DataFrame, result) -> pd.DataFrame:
    """Subject-level (group) BCa intervals next to the seed-level ones:
    `group_<delta>_{lower,upper}`, plus the number of subjects resampled and
    the replicates actually used. Empty when not computed; the reason is in
    `group_bootstrap_error`."""
    row = row.copy()
    gb = result.group_bootstrap
    row["group_bootstrap_error"] = result.group_bootstrap_error
    if gb is None:
        return row
    for name, ci in gb.intervals.items():
        row[f"group_delta_{name}_lower"] = ci.lower
        row[f"group_delta_{name}_upper"] = ci.upper
    row["group_n_subjects"] = gb.n_groups
    row["group_n_resamples_used"] = gb.n_resamples_used
    return row


def _load_oasis_inputs(root: Path):
    dataset_cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    processed_dir = resolve(dataset_cfg["processed_dir"], root)
    registry = pd.read_csv(processed_dir / "identity_registry.csv")
    clinical = pd.read_csv(processed_dir / "clinical_metadata.csv")
    d_ref_path = resolve("data/processed/splits/oasis1/d_ref_partition.csv", root)
    if not d_ref_path.is_file():
        raise FileNotFoundError(
            f"{d_ref_path} not found — run M4a first: "
            f"python -m leakaudit.reference_set.build_reference_set --dataset oasis1"
        )
    d_ref_partition = pd.read_csv(d_ref_path)
    return registry, clinical, d_ref_partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an M6 quantification experiment.")
    parser.add_argument("--config", required=True, help="Path to a configs/experiment/*.yaml file")
    args = parser.parse_args()

    root = find_repo_root()
    config_path = Path(args.config)
    config_path = config_path if config_path.is_absolute() else resolve(args.config, root)
    cfg = load_yaml(config_path)

    if cfg["dataset_name"] != _SUPPORTED["dataset_name"] or cfg["leakage_type"] != _SUPPORTED["leakage_type"]:
        raise ValueError(
            f"M6 currently supports only dataset_name={_SUPPORTED['dataset_name']!r}, "
            f"leakage_type={_SUPPORTED['leakage_type']!r} (got {cfg['dataset_name']!r}, {cfg['leakage_type']!r})"
        )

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
    results = []
    for severity in cfg["severities"]:
        result = run_quantification_cell(
            dataset_name=cfg["dataset_name"],
            leakage_type=cfg["leakage_type"],
            registry_working_set=registry_working_set,
            feature_table=feature_table,
            d_ref_feature_table=d_ref_feature_table,
            transform_factory=lambda: StandardScaler(feature_cols=FEATURE_COLUMNS),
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
            group_col="subject_id" if cfg.get("group_bootstrap", True) else None,
            group_bootstrap_resamples=cfg.get("group_bootstrap_resamples", 2000),
        )
        results.append(result)

        status = f"Δ_inf={result.report.delta_inf.point_estimate:.4f}" if result.report else "undecided"
        print(f"[severity={severity}] seeds {result.n_seeds_succeeded}/{result.n_seeds_requested} ok | {status}")
        for seed, reason in result.failed_seeds:
            print(f"    seed {seed} failed: {reason}")

    out_dir = resolve(f"outputs/{cfg['experiment_id']}", root)

    metrics_rows = []
    for r in results:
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
    predictions = [r.predictions.assign(severity=r.severity) for r in results if r.predictions is not None]
    if predictions:
        _write_csv(pd.concat(predictions, ignore_index=True), out_dir / "predictions" / "predictions.csv")

    table_path = out_dir / "tables" / "quantification.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(render_markdown_table(results))

    resolved = dict(cfg)
    resolved["git_commit"] = git_commit
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))

    print(f"wrote results to {out_dir}")


if __name__ == "__main__":
    main()
