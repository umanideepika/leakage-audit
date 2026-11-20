"""Experiment 003, slice-selection sensitivity: is the Yagis-style accuracy
inflation an artifact of the (documented but arbitrary) slice count and
range used by `slice_extraction.py`?

Re-builds the slice dataset under several (range, count) settings, each in
its own interim folder, and repeats 003's accuracy comparison (subject-level
vs slice-level random split, same seeds, same model, same working set /
D_ref restriction). The baseline setting must reproduce 003's numbers.

Writes outputs/003-yagis2021-reproduction/metrics/slice_sensitivity.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from leakaudit.experiment.oasis_l3_data import LABEL_COLUMN
from leakaudit.models.classifier import LogisticRegressionModel
from leakaudit.reproductions.yagis2021.accuracy_scoring import compare_accuracy_under_split_regimes
from leakaudit.reproductions.yagis2021.run_reproduction import _transform_factory
from leakaudit.reproductions.yagis2021.slice_dataset import build_slice_dataset, restrict_reference_set_by_subject
from leakaudit.reproductions.yagis2021.slice_extraction import N_SLICES, SLICE_RANGE
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

# (name, slice_range, n_slices); "baseline" is 003's own setting.
SETTINGS = (
    ("baseline", SLICE_RANGE, N_SLICES),
    ("fewer_slices", SLICE_RANGE, 4),
    ("more_slices", SLICE_RANGE, 16),
    ("narrow_central", (48, 80), N_SLICES),
    ("wide", (16, 112), N_SLICES),
)


def run(root: Path, config_path: Path, settings=SETTINGS) -> pd.DataFrame:
    cfg = load_yaml(resolve(str(config_path), root))
    dataset_cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    clinical = pd.read_csv(resolve(dataset_cfg["processed_dir"], root) / "clinical_metadata.csv")
    d_ref_partition = pd.read_csv(resolve("data/processed/splits/oasis1/d_ref_partition.csv", root))
    raw_dir = resolve(dataset_cfg["raw_dir"], root)
    base_interim = resolve(cfg["slice_interim_dir"], root)

    rows = []
    for name, slice_range, n_slices in settings:
        interim = base_interim if name == "baseline" else base_interim.parent / f"{base_interim.name}_sens_{name}"
        registry, feature_table, _ = build_slice_dataset(clinical, raw_dir, interim, slice_range, n_slices)
        fold = restrict_reference_set_by_subject(d_ref_partition, registry)
        registry_ws = registry.loc[registry["image_uid"].isin(set(fold.index[fold == "working_set"]))]
        clean, leaky = compare_accuracy_under_split_regimes(
            registry_ws, feature_table, _transform_factory, lambda seed: LogisticRegressionModel(seed=seed),
            cfg["seeds"], cfg["test_fraction"], "image_uid", LABEL_COLUMN,
        )
        c, lk = float(np.mean(clean)), float(np.mean(leaky))
        rows.append({
            "setting": name, "slice_lo": slice_range[0], "slice_hi": slice_range[1], "n_slices_requested": n_slices,
            "n_slices_per_subject": int(registry_ws.groupby("group_id").size().median()),
            "n_working_subjects": int(registry_ws["group_id"].nunique()), "n_seeds": len(cfg["seeds"]),
            "accuracy_clean_mean": c, "accuracy_leaky_mean": lk,
            "accuracy_clean_sd": float(np.std(clean)), "accuracy_leaky_sd": float(np.std(leaky)),
            "inflation_abs": lk - c, "inflation_rel_pct": 100.0 * (lk - c) / c,
            "leaky_gt_clean_seeds": int(np.sum(np.array(leaky) > np.array(clean))),
        })
        print(f"{name:15s} range={slice_range} n={n_slices}: clean={c:.4f} leaky={lk:.4f} ({100 * (lk - c) / c:+.1f}%)",
              flush=True)
    out = pd.DataFrame(rows)
    path = resolve(f"outputs/{cfg['experiment_id']}/metrics/slice_sensitivity.csv", root)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 003: slice-selection sensitivity of the accuracy inflation.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment/003-yagis2021-reproduction.yaml"))
    args = p.parse_args(argv)
    run(find_repo_root(), args.config)


if __name__ == "__main__":
    main()
