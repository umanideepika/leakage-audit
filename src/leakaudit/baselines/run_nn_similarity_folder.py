"""Identity-free leakage check of a folder-structured benchmark's *shipped*
split (experiment 009, step 2): is the shipped test set closer to the
training set than a split that keeps near-duplicate groups apart?

Needs `folder_duplicate_audit` output (`images.csv` with `split` and
`near_group`). Without patient ids, near-duplicate groups stand in for
groups when calibrating:

  calibration  S re-splits that keep every near_group whole, with the
               shipped test fraction -> distribution of the
               nearest-train-similarity statistic
  shipped      the statistic of the split the dataset ships with
  random       S record-level random re-splits (naive practice)

The shipped split's percentile within the calibration distribution is the
evidence: far above it means the shipped test set holds near-copies of
training images beyond what a group-respecting split would contain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.baselines.nn_similarity import calibrate_threshold, fold_array, nn_similarity_verdict, split_statistic
from leakaudit.identity.augmented_matching import canonicalize, embed
from leakaudit.splits.strategies import grouped_split, random_split


def evaluate(meta: pd.DataFrame, emb: np.ndarray, seeds: list[int], quantile: float = 0.95) -> dict:
    uids = meta["image_uid"].tolist()
    shipped = pd.Series(meta["split"].to_numpy(), index=uids)
    if set(shipped.unique()) - {"train", "test"}:
        raise ValueError(f"shipped split must be train/test only, got {sorted(shipped.unique())}")
    test_fraction = float((shipped == "test").mean())
    registry = pd.DataFrame({"image_uid": uids, "group_id": meta["near_group"].to_numpy()})

    calib = [split_statistic(emb, fold_array(grouped_split(registry, s, test_fraction), uids)) for s in seeds]
    rand = [split_statistic(emb, fold_array(random_split(uids, s, test_fraction), uids)) for s in seeds]
    threshold = calibrate_threshold(calib, quantile)
    shipped_stat = split_statistic(emb, fold_array(shipped, uids))
    return {
        "test_fraction": round(test_fraction, 4),
        "threshold": threshold,
        "calibration_statistics": calib,
        "shipped_statistic": shipped_stat,
        "shipped_verdict": nn_similarity_verdict(shipped_stat, threshold),
        "shipped_percentile_vs_calibration": float((np.array(calib) < shipped_stat).mean()),
        "random_statistics": rand,
        "random_flag_rate": float(np.mean([s > threshold for s in rand])),
    }


def run(images_dir: Path, duplicates_dir: Path, out_dir: Path, seeds: list[int], device: str = "cpu") -> dict:
    meta = pd.read_csv(duplicates_dir / "images.csv")
    canon = np.stack([canonicalize(Image.open(images_dir / u)) for u in meta["image_uid"]])
    result = evaluate(meta, embed(canon, device=device), seeds)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / "nn_similarity_shipped_split.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Identity-free NN-similarity check of a shipped split.")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--duplicates-dir", type=Path, required=True, help="folder_duplicate_audit output dir")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-seeds", type=int, default=20)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    r = run(args.images_dir, args.duplicates_dir, args.out_dir, list(range(args.n_seeds)), args.device)
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("statistics")}, indent=2))


if __name__ == "__main__":
    main()
