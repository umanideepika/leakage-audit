"""Experiment 012: how much of the full-corpus inflation is due to copies of
the same slice, and how much to other slices of the same patient?

Three arms on the same working images, seeds and held-out subjects T:
  leak   image-level split                  (experiment 011)
  slice  slice-grouped split: every copy of a slice on one side,
         other slices of a patient may still cross   (experiment 012)
  clean  subject-grouped split              (experiment 011)

Because Δ_inf = (R_a − T_a) − (R_b − T_b) is linear,
  Δ_inf(leak, clean) = Δ_inf(leak, slice) + Δ_inf(slice, clean)
                       copy part           + patient part,
each with a subject-level BCa interval (`evaluation.group_bootstrap`;
subjects resampled jointly across seeds and arms).

Writes outputs/012-cnn-slice-grouped-arm/metrics/decomposition.csv and
tables/table17-leak-decomposition.tex.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from leakaudit.evaluation.group_bootstrap import group_bootstrap_deltas
from leakaudit.utils.paths import find_repo_root, resolve

_AS_STR = {"label_mode": str, "y_true": str, "subject_id": str, "arm": str, "target": str}


def load_arm_predictions(out_dir: Path, arm: str, label_mode: str = "true") -> pd.DataFrame:
    files = sorted((out_dir / "predictions").glob(f"{label_mode}_seed*_{arm}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no {arm} predictions under {out_dir / 'predictions'}")
    preds = pd.concat((pd.read_csv(f, dtype=_AS_STR) for f in files), ignore_index=True)
    prob_cols = [c for c in preds.columns if c.startswith("p_")]
    classes = np.array([c[2:] for c in prob_cols])
    preds["correct"] = classes[preds[prob_cols].to_numpy().argmax(axis=1)] == preds["y_true"].to_numpy()
    return preds.rename(columns={"subject_id": "group_id"})[["seed", "arm", "target", "group_id", "correct"]]


def pairwise(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0, n_resamples: int = 2000) -> dict:
    """Δ between arm frames a (treated as 'leak') and b (treated as 'clean'), on
    the seeds both have."""
    seeds = sorted(set(a["seed"]) & set(b["seed"]))
    frame = pd.concat([a[a["seed"].isin(seeds)].assign(arm="leak"), b[b["seed"].isin(seeds)].assign(arm="clean")],
                      ignore_index=True)
    res = group_bootstrap_deltas(frame, seed=seed, n_resamples=n_resamples, metric="accuracy")
    ci = res.intervals["inf"]
    return {"n_seeds": len(seeds), "n_subjects": res.n_groups, "delta_inf": ci.point_estimate,
            "delta_inf_lo": ci.lower, "delta_inf_hi": ci.upper}


def decompose(leak: pd.DataFrame, slice_: pd.DataFrame, clean: pd.DataFrame, seed: int = 0,
              n_resamples: int = 2000) -> pd.DataFrame:
    rows = []
    for name, a, b in (("total (leak vs clean)", leak, clean), ("copies (leak vs slice)", leak, slice_),
                       ("patient (slice vs clean)", slice_, clean)):
        rows.append({"component": name, **pairwise(a, b, seed, n_resamples)})
    return pd.DataFrame(rows)


def write_table(dec: pd.DataFrame, accs: pd.DataFrame, path: Path) -> Path:
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Decomposition of accuracy inflation on the full Kaggle corpus (ResNet-18). Arms: image-level split (leak), "
        r"slice-grouped split that keeps every copy of a slice on one side (slice), subject-grouped split (clean). "
        r"R: own test fold; T: held-out subjects. $\Delta_\mathrm{inf}$ with subject-level 95\% BCa intervals; "
        r"the two components sum to the total.}",
        r"\label{tab:leak-decomposition}",
        r"\begin{tabular}{lrr}", r"\toprule", r"Arm & Acc.\ R & Acc.\ T \\", r"\midrule",
    ]
    for r in accs.itertuples():
        lines.append(f"{r.arm} & {r.R_acc:.3f} & {r.T_acc:.3f} \\\\")
    lines += [r"\midrule", r"Component & \multicolumn{2}{r}{$\Delta_\mathrm{inf}$ (acc.)} \\", r"\midrule"]
    for r in dec.itertuples():
        lines.append(f"{r.component} & \\multicolumn{{2}}{{r}}{{{r.delta_inf:.3f} [{r.delta_inf_lo:.3f}, {r.delta_inf_hi:.3f}]}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def run(root: Path, full_exp: str = "011-cnn-kaggle-full-corpus", slice_exp: str = "012-cnn-slice-grouped-arm") -> pd.DataFrame:
    full, sl = resolve(f"outputs/{full_exp}", root), resolve(f"outputs/{slice_exp}", root)
    leak, clean = load_arm_predictions(full, "leak"), load_arm_predictions(full, "clean")
    slice_ = load_arm_predictions(sl, "slice")
    dec = decompose(leak, slice_, clean)
    (sl / "metrics").mkdir(parents=True, exist_ok=True)
    dec.to_csv(sl / "metrics" / "decomposition.csv", index=False)
    t_full = pd.read_csv(full / "metrics" / "trials.csv", dtype={"label_mode": str})
    t_sl = pd.read_csv(sl / "metrics" / "trials.csv", dtype={"label_mode": str})
    t = pd.concat([t_full, t_sl], ignore_index=True)
    t = t[t["label_mode"] == "true"]
    seeds = sorted(set(t_sl["seed"]))
    accs = (t[t["seed"].isin(seeds)].groupby("arm")[["R_acc", "T_acc"]].mean()
            .reindex(["leak", "slice", "clean"]).reset_index())
    accs.to_csv(sl / "metrics" / "arm_accuracy.csv", index=False)
    write_table(dec, accs, sl / "tables" / "table17-leak-decomposition.tex")
    return dec


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Experiment 012: copy vs patient decomposition of leakage inflation.").parse_args(argv)
    print(run(find_repo_root()).to_string(index=False))


if __name__ == "__main__":
    main()
