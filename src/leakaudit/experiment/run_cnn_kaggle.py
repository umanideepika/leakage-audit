"""Experiment 007: does patient leakage inflate CNN accuracy on the Kaggle
Alzheimer's benchmark, in the setting of the papers that report 95-99%?

Data: the 6,400 176x208 originals, each with its recovered OASIS-1 subject
(decision 0003). 200 subjects x 32 slices.

Design:
  held-out  20% of subjects (stratified by class, seed fixed), never trained
            on by any model: the common test set T, playing D_ref's role
  per seed, on the remaining subjects:
    leak    naive record-level random 80/20 split (what papers do)
    clean   subject-grouped 80/20 split
  each arm: ResNet-18 (identical recipe), scored on its own test fold (R)
            and on the held-out subjects (T)
  label control (optional): every subject gets one random class shared by
            all its slices. A naive split can still score far above chance
            by recognising patients; a grouped split cannot.

Reported per seed and arm: accuracy, macro-F1, macro one-vs-rest AUROC on R
and T; per seed: Delta_inf / Delta_deg / Delta_tot on accuracy (the existing
estimator) and an exact McNemar test of leak vs clean on the shared T.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from leakaudit.evaluation.bootstrap import bca_confidence_interval
from leakaudit.evaluation.estimator import compute_deltas
from leakaudit.models.cnn import CNNClassifier
from leakaudit.splits.strategies import random_split, stratified_grouped_split
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve


def stratified_subject_holdout(subject_class: pd.Series, fraction: float, seed: int) -> set:
    """Pick `fraction` of subjects per class (at least 1 where a class has
    >= 2 subjects, so every class is represented on both sides)."""
    rng = np.random.default_rng(seed)
    held = set()
    for cls in sorted(subject_class.unique()):
        subjects = np.array(sorted(subject_class.index[subject_class == cls]))
        k = int(round(len(subjects) * fraction))
        if len(subjects) >= 2:
            k = min(max(k, 1), len(subjects) - 1)
        held.update(rng.permutation(subjects)[:k].tolist())
    return held


def subject_random_labels(subject_class: pd.Series, seed: int) -> pd.Series:
    """One random class per subject, preserving the class frequencies of
    subjects (a permutation of the subject labels)."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.permutation(subject_class.to_numpy()), index=subject_class.index)


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired correctness vectors."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"mcnemar_a_only": b, "mcnemar_b_only": c, "mcnemar_p": p}


def scores(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> dict:
    # A class in y_true that the model never trained on gets probability 0.
    unseen = [c for c in np.unique(y_true) if c not in set(classes)]
    if unseen:
        classes = np.array(list(classes) + unseen, dtype=object)
        proba = np.hstack([proba, np.zeros((len(proba), len(unseen)))])
    pred = classes[proba.argmax(axis=1)]
    out = {"acc": accuracy_score(y_true, pred), "macro_f1": f1_score(y_true, pred, average="macro")}
    present = np.unique(y_true)
    cols = [list(classes).index(c) for c in present]
    if len(present) > 2:
        p = proba[:, cols] / proba[:, cols].sum(axis=1, keepdims=True)
        out["macro_auroc"] = roc_auc_score(y_true, p, multi_class="ovr", average="macro", labels=present)
    elif len(present) == 2:
        # sklearn's multi-class path rejects a 2-column matrix; use binary AUROC
        p_pos = proba[:, cols[1]] / proba[:, cols].sum(axis=1)
        out["macro_auroc"] = roc_auc_score(y_true == present[1], p_pos)
    else:
        out["macro_auroc"] = float("nan")
    return out


def load_originals(root: Path, filename_kinds: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    kcfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    raw = resolve(kcfg["raw_dir"], root)
    processed = resolve(kcfg["processed_dir"], root)
    inv = pd.read_csv(processed / "inventory.csv")
    subj = pd.read_csv(processed / "subject_assignments.csv")
    meta = inv[inv["filename_kind"].isin(filename_kinds)][["image_uid", "relative_path", "class_label"]]
    meta = meta.merge(subj[["image_uid", "subject_id"]], on="image_uid", how="left")
    if meta["subject_id"].isna().any():
        raise ValueError(f"{int(meta['subject_id'].isna().sum())} originals have no recovered subject")
    meta = meta.sort_values("image_uid").reset_index(drop=True)
    images = np.stack([np.asarray(Image.open(raw / rel).convert("L"), dtype=np.uint8) for rel in meta["relative_path"]])
    return meta, images


def run(root: Path, config_path: Path, max_seeds: int | None = None) -> pd.DataFrame:
    cfg = load_yaml(resolve(str(config_path), root))
    meta, images = load_originals(root, cfg["original_filename_kinds"])
    subject_class = meta.drop_duplicates("subject_id").set_index("subject_id")["class_label"]
    if (meta.groupby("subject_id")["class_label"].nunique() > 1).any():
        raise ValueError("a subject has slices with different class labels")

    held = stratified_subject_holdout(subject_class, cfg["holdout_fraction"], cfg["holdout_seed"])
    is_held = meta["subject_id"].isin(held).to_numpy()
    work = meta[~is_held].reset_index(drop=True)
    work_idx = np.flatnonzero(~is_held)
    held_idx = np.flatnonzero(is_held)
    registry = pd.DataFrame({"image_uid": work["image_uid"], "group_id": work["subject_id"]})
    # Clean arm is stratified by class: with 1-2 subjects in the rarest class,
    # an unstratified grouped split can leave a class absent from training.
    work_strata = subject_class.loc[registry["group_id"].unique()]

    seeds = cfg["seeds"][: max_seeds] if max_seeds else cfg["seeds"]
    label_modes = ["true"] + (["subject_random"] if cfg.get("random_label_control", True) else [])
    out = resolve(f"outputs/{cfg['experiment_id']}", root)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)

    rows, mcnemar_rows = [], []
    for label_mode in label_modes:
        for seed in seeds:
            if label_mode == "true":
                labels = meta["class_label"].to_numpy()
            else:
                labels = meta["subject_id"].map(subject_random_labels(subject_class, seed)).to_numpy()
            held_correct = {}
            for arm, split in (
                ("leak", random_split(work["image_uid"].tolist(), seed, cfg["test_fraction"])),
                ("clean", stratified_grouped_split(registry, work_strata, seed, cfg["test_fraction"])),
            ):
                fold = split.reindex(work["image_uid"]).to_numpy()
                tr, te = work_idx[fold == "train"], work_idx[fold == "test"]
                t0 = time.time()
                model = CNNClassifier(seed=seed, **cfg["cnn"]).fit(images[tr], labels[tr])
                fit_s = time.time() - t0
                p_r, p_t = model.predict_proba(images[te]), model.predict_proba(images[held_idx])
                r, t = scores(labels[te], p_r, model.classes_), scores(labels[held_idx], p_t, model.classes_)
                held_correct[arm] = model.classes_[p_t.argmax(axis=1)] == labels[held_idx]
                rows.append({"label_mode": label_mode, "seed": seed, "arm": arm, "n_train": len(tr), "n_test": len(te),
                             "n_heldout": len(held_idx), "fit_seconds": round(fit_s, 1),
                             "final_train_loss": model.train_losses_[-1],
                             **{f"R_{k}": v for k, v in r.items()}, **{f"T_{k}": v for k, v in t.items()}})
                for target, idx, p in (("R", te, p_r), ("T", held_idx, p_t)):
                    pd.DataFrame(p, columns=[f"p_{c}" for c in model.classes_]).assign(
                        image_uid=meta["image_uid"].to_numpy()[idx], subject_id=meta["subject_id"].to_numpy()[idx],
                        y_true=labels[idx], target=target, arm=arm, seed=seed, label_mode=label_mode,
                    ).to_csv(out / "predictions" / f"{label_mode}_seed{seed}_{arm}_{target}.csv", index=False)
                print(f"[{label_mode} seed={seed} {arm}] R_acc={r['acc']:.3f} T_acc={t['acc']:.3f} ({fit_s:.0f}s)", flush=True)
            mcnemar_rows.append({"label_mode": label_mode, "seed": seed, **mcnemar_exact(held_correct["leak"], held_correct["clean"])})

    trials = pd.DataFrame(rows)
    trials.to_csv(out / "metrics" / "trials.csv", index=False)
    pd.DataFrame(mcnemar_rows).to_csv(out / "metrics" / "mcnemar_heldout.csv", index=False)
    summary = _summarize(trials, cfg.get("bootstrap_seed", 0))
    summary.to_csv(out / "metrics" / "summary.csv", index=False)
    resolved = dict(cfg, n_heldout_subjects=len(held), n_working_subjects=int(registry["group_id"].nunique()))
    (out / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (out / "metrics" / "heldout_subjects.json").write_text(json.dumps(sorted(held), indent=1))
    return summary


def _summarize(trials: pd.DataFrame, bootstrap_seed: int) -> pd.DataFrame:
    rows = []
    for label_mode, part in trials.groupby("label_mode"):
        leak = part[part["arm"] == "leak"].sort_values("seed")
        clean = part[part["arm"] == "clean"].sort_values("seed")
        row = {"label_mode": label_mode, "n_seeds": len(leak)}
        for arm, d in (("leak", leak), ("clean", clean)):
            for col in ("R_acc", "T_acc", "R_macro_auroc", "T_macro_auroc"):
                row[f"{arm}_{col}_mean"] = d[col].mean()
        deltas = compute_deltas(leak["R_acc"], clean["R_acc"], leak["T_acc"], clean["T_acc"])
        for name in ("inf", "deg", "tot"):
            vals = getattr(deltas, name)
            if len(vals) >= 2:
                ci = bca_confidence_interval(vals, 0.95, seed=bootstrap_seed, n_resamples=9999)
                row.update({f"delta_{name}_acc": ci.point_estimate, f"delta_{name}_acc_lo": ci.lower, f"delta_{name}_acc_hi": ci.upper})
            else:
                row[f"delta_{name}_acc"] = float(np.mean(vals))
        rows.append(row)
    return pd.DataFrame(rows)


def subject_level_summary(out_dir: Path, bootstrap_seed: int = 0, n_resamples: int = 2000) -> pd.DataFrame:
    """Subject-level (group) BCa intervals for the accuracy deltas, from the
    saved per-image prediction files: subjects are resampled (shared across
    seeds and arms), not only seeds."""
    from leakaudit.evaluation.group_bootstrap import group_bootstrap_deltas

    files = sorted((out_dir / "predictions").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no prediction files under {out_dir / 'predictions'}")
    # Explicit str dtypes: otherwise pandas parses label_mode "true" as bool True.
    as_str = {"label_mode": str, "y_true": str, "subject_id": str, "arm": str, "target": str}
    preds = pd.concat((pd.read_csv(f, dtype=as_str) for f in files), ignore_index=True)
    prob_cols = [c for c in preds.columns if c.startswith("p_")]
    classes = np.array([c[2:] for c in prob_cols])
    preds["correct"] = classes[preds[prob_cols].to_numpy().argmax(axis=1)] == preds["y_true"].to_numpy()
    preds = preds.rename(columns={"subject_id": "group_id"})

    rows = []
    for label_mode, part in preds.groupby("label_mode"):
        res = group_bootstrap_deltas(part, seed=bootstrap_seed, n_resamples=n_resamples, metric="accuracy")
        row = {"label_mode": label_mode, "n_subjects": res.n_groups, "n_seeds": res.n_seeds,
               "n_resamples_used": res.n_resamples_used}
        for name, ci in res.intervals.items():
            row.update({f"delta_{name}_acc": ci.point_estimate, f"group_delta_{name}_lo": ci.lower,
                        f"group_delta_{name}_hi": ci.upper})
        rows.append(row)
    out = pd.DataFrame(rows)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "metrics" / "summary_subject_level.csv", index=False)
    return out


def write_table(out_dir: Path) -> Path:
    """LaTeX table for the paper from metrics/trials.csv and
    metrics/summary_subject_level.csv (no hand-typed numbers)."""
    m = out_dir / "metrics"
    t = pd.read_csv(m / "trials.csv", dtype={"label_mode": str})
    s = pd.read_csv(m / "summary_subject_level.csv", dtype={"label_mode": str}).set_index("label_mode")
    held = pd.read_csv(next((out_dir / "predictions").glob("true_seed*_leak_T.csv")), dtype={"y_true": str})["y_true"]
    majority = held.value_counts(normalize=True).max()
    n_held = len(json.loads((m / "heldout_subjects.json").read_text()))
    names = {"true": "True labels", "subject_random": "Subject-level random labels"}
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{ResNet-18 on the 6{,}400 Kaggle Alzheimer's originals: naive slice-level split (leak) vs.\ "
        r"class-stratified subject-level split (clean). R: own held-out fold; "
        rf"T: {n_held} subjects never trained on by any model. "
        rf"Means over {t['seed'].nunique()} seeds; $\Delta_\mathrm{{inf}}$ with subject-level 95\% BCa interval. "
        rf"Majority-class accuracy on T: {majority:.3f}.}}",
        r"\label{tab:cnn-kaggle-leakage}",
        r"\begin{tabular}{llrrrrr}", r"\toprule",
        r"Labels & Arm & Acc.\ R & Acc.\ T & AUROC R & AUROC T & $\Delta_\mathrm{inf}$ (acc.) \\", r"\midrule",
    ]
    for mode in ("true", "subject_random"):
        if mode not in s.index:
            continue
        d = s.loc[mode]
        for arm in ("leak", "clean"):
            a = t[(t["label_mode"] == mode) & (t["arm"] == arm)]
            delta = (f"{d['delta_inf_acc']:.3f} [{d['group_delta_inf_lo']:.3f}, {d['group_delta_inf_hi']:.3f}]"
                     if arm == "leak" else "")
            label = names[mode] if arm == "leak" else ""
            lines.append(f"{label} & {arm} & {a['R_acc'].mean():.3f} & {a['T_acc'].mean():.3f} & "
                         f"{a['R_macro_auroc'].mean():.3f} & {a['T_macro_auroc'].mean():.3f} & {delta} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = out_dir / "tables" / "table9-cnn-kaggle-leakage.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 007: CNN on Kaggle originals, naive vs subject-grouped split.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment/007-cnn-kaggle-leakage.yaml"))
    p.add_argument("--max-seeds", type=int, default=None, help="Run only the first N seeds (smoke runs).")
    p.add_argument("--summarize-only", action="store_true",
                   help="Skip training; recompute subject-level intervals from saved predictions.")
    args = p.parse_args(argv)
    root = find_repo_root()
    cfg = load_yaml(resolve(str(args.config), root))
    out_dir = resolve(f"outputs/{cfg['experiment_id']}", root)
    if not args.summarize_only:
        print(run(root, args.config, args.max_seeds).T.to_string())
    print(subject_level_summary(out_dir, cfg.get("bootstrap_seed", 0)).T.to_string())
    print(f"table: {write_table(out_dir)}")


if __name__ == "__main__":
    main()
