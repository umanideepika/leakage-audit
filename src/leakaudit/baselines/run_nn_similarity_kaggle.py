"""Experiment 008: can patient leakage on the Kaggle originals be detected
WITHOUT patient ids?

Compares, on identical splits:
  structural    audits.l3_group on the recovered-subject registry (needs ids)
  nn_similarity baselines.nn_similarity (needs no ids), threshold calibrated
                on clean splits of seeds disjoint from evaluation

Splits evaluated (subject registry of the 6,400 originals, 200 subjects):
  injected  injection.arms.construct_arms(L3, severity) for each severity:
            leaky arm (detection rate) and clean arm (false-positive rate)
  random    record-level random 80/20 split (what papers use)

Outputs: outputs/008-nn-similarity-detector/metrics/{trials.csv,summary.csv,calibration.json}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.audits.l3_group import audit_l3
from leakaudit.baselines.nn_similarity import calibrate_threshold, fold_array, nn_similarity_verdict, split_statistic
from leakaudit.identity.augmented_matching import canonicalize, embed
from leakaudit.identity.registry import build_kaggle_subject_identity
from leakaudit.injection.arms import construct_arms
from leakaudit.splits.strategies import random_split
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve


def evaluate(registry: pd.DataFrame, emb: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, dict]:
    uids = registry["image_uid"].tolist()
    tf = cfg["test_fraction"]

    calib = []
    for seed in cfg["calibration_seeds"]:
        clean = construct_arms(registry, "L3", 0.0, seed, tf).clean_arm.fold
        calib.append(split_statistic(emb, fold_array(clean, uids)))
    threshold = calibrate_threshold(calib, cfg["calibration_quantile"])

    rows = []

    def record(kind, severity, seed, fold_series, arm):
        fold = fold_array(fold_series, uids)
        stat = split_statistic(emb, fold)
        rows.append({
            "split_kind": kind, "severity": severity, "seed": seed, "arm": arm,
            "nn_statistic": stat, "nn_verdict": nn_similarity_verdict(stat, threshold),
            "structural_verdict": audit_l3(registry, fold_series).verdict,
        })

    for severity in cfg["severities"]:
        for seed in cfg["evaluation_seeds"]:
            arms = construct_arms(registry, "L3", severity, seed, tf)
            record("injected", severity, seed, arms.leaky_arm.fold, "leaky")
            record("injected", severity, seed, arms.clean_arm.fold, "clean")
    for seed in cfg["evaluation_seeds"]:
        record("random", None, seed, random_split(uids, seed, tf), "random")

    calibration = {"threshold": threshold, "quantile": cfg["calibration_quantile"],
                   "calibration_statistics": calib, "n_calibration_splits": len(calib)}
    return pd.DataFrame(rows), calibration


def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    t = trials.copy()
    t["severity"] = t["severity"].fillna(-1)
    out = (
        t.groupby(["split_kind", "severity", "arm"])
        .agg(n=("seed", "size"),
             nn_flag_rate=("nn_verdict", lambda v: float((v == "leaky").mean())),
             structural_flag_rate=("structural_verdict", lambda v: float((v == "leaky").mean())),
             nn_statistic_mean=("nn_statistic", "mean"))
        .reset_index()
    )
    out["severity"] = out["severity"].replace(-1, np.nan)
    return out


def run(root: Path, config_path: Path) -> pd.DataFrame:
    cfg = load_yaml(resolve(str(config_path), root))
    kcfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    raw, processed = resolve(kcfg["raw_dir"], root), resolve(kcfg["processed_dir"], root)
    inv = pd.read_csv(processed / "inventory.csv")
    assignments = pd.read_csv(processed / "subject_assignments.csv")
    orig_inv = inv[inv["filename_kind"].isin(cfg["original_filename_kinds"])].sort_values("image_uid")
    registry = build_kaggle_subject_identity(assignments, orig_inv, kcfg["dataset_name"])
    if (registry["group_id"] == registry["image_uid"]).any():
        raise ValueError("some originals lack a recovered subject; run the identity pipeline first")
    registry = registry.set_index("image_uid").loc[orig_inv["image_uid"]].reset_index()

    canon = np.stack([canonicalize(Image.open(raw / r)) for r in orig_inv["relative_path"]])
    emb = embed(canon, device=cfg.get("device", "cpu"))

    trials, calibration = evaluate(registry, emb, cfg)
    summary = summarize(trials)
    out = resolve(f"outputs/{cfg['experiment_id']}", root) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trials.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "calibration.json").write_text(json.dumps(calibration, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 008: identity-free NN-similarity leakage detector.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment/008-nn-similarity-detector.yaml"))
    args = p.parse_args(argv)
    print(run(find_repo_root(), args.config).to_string(index=False))


if __name__ == "__main__":
    main()
