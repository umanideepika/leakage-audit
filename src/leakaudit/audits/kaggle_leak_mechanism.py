"""Experiment 006, part 2: on the full 44k corpus, separate the two ways a
test image can leak under a naive random split.

  same_slice        a training image shows the *same* OASIS-1 slice
                    (the original, another copy of it, or an augmented copy):
                    near-duplicate / augmentation leakage (L2-like)
  other_slice_only  the patient is in training, but only through *other*
                    slices: patient leakage proper (L3)
  not_in_train      the patient has no training image
  slice_unknown     the patient is in training but the image's slice could
                    not be determined (propagated copy with neighbours on
                    several slices), so it cannot be assigned to either

The slice of an image is (subject, z): z comes from the OASIS cross-link for
directly linked images, from the matched original for augmented copies, and
from the confirmed one-hop neighbours for propagated copies (only when they
agree on one z). Only images with a recovered subject are classified;
unresolved images are reported as a count.

Reads processed identity outputs only; writes
outputs/006-kaggle-subject-leakage/metrics/mechanism_{trials,summary}.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from leakaudit.splits.strategies import random_split
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

CATEGORIES = ("same_slice", "other_slice_only", "not_in_train", "slice_unknown")


def slice_keys(assignments: pd.DataFrame, crosslink: pd.DataFrame, augmented: pd.DataFrame,
               pairs: pd.DataFrame) -> pd.Series:
    """Slice key "<subject>@<z>" per resolved image (NaN when unknown)."""
    sub = assignments.set_index("image_uid")["subject_id"]
    src = assignments.set_index("image_uid")["subject_source"]
    direct = crosslink[crosslink["linked"].astype(bool)].set_index("image_uid")
    z = pd.Series(np.nan, index=assignments["image_uid"], dtype=object)

    d = src.index[src == "direct"]
    z.loc[d] = direct["matched_slice_z"].reindex(d).to_numpy()

    aug = augmented[augmented["linked"].astype(bool)].set_index("image_uid")["matched_original_uid"]
    a = src.index[src == "augmented_match"]
    z.loc[a] = aug.reindex(a).map(direct["matched_slice_z"]).to_numpy()

    confirmed = pairs[pairs["passes_confirmation"].astype(bool)]
    edges = pd.concat([
        pd.DataFrame({"u": confirmed["image_uid_a"].values, "v": confirmed["image_uid_b"].values}),
        pd.DataFrame({"u": confirmed["image_uid_b"].values, "v": confirmed["image_uid_a"].values}),
    ], ignore_index=True)
    p = set(src.index[src == "propagated"])
    edges = edges[edges["u"].isin(p) & edges["v"].isin(direct.index)]
    edges = edges[edges["u"].map(sub) == edges["v"].map(sub)]  # neighbours of the inherited subject only
    nz = edges.assign(z=edges["v"].map(direct["matched_slice_z"])).groupby("u")["z"].agg(["nunique", "first"])
    single = nz.index[nz["nunique"] == 1]
    z.loc[single] = nz.loc[single, "first"].to_numpy()

    key = sub.reindex(z.index).astype(object) + "@" + pd.to_numeric(z, errors="coerce").astype("Int64").astype(str)
    key[z.isna() | sub.reindex(z.index).isna()] = np.nan
    return key


def classify_test_images(subject: pd.Series, key: pd.Series, split: pd.Series) -> pd.Series:
    """Category per resolved test image. All three Series are indexed by image_uid."""
    fold = split.reindex(subject.index)
    train = fold == "train"
    train_subjects = set(subject[train])
    train_keys = set(key[train].dropna())
    test = subject.index[fold == "test"]
    out = pd.Series("not_in_train", index=test, dtype=object)
    in_train = subject[test].isin(train_subjects)
    k = key.reindex(test)
    out[in_train & k.isin(train_keys)] = "same_slice"
    out[in_train & k.notna() & ~k.isin(train_keys)] = "other_slice_only"
    out[in_train & k.isna()] = "slice_unknown"
    return out


def run(root: Path, config_path: Path) -> pd.DataFrame:
    cfg = load_yaml(resolve(str(config_path), root))
    kcfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed = resolve(kcfg["processed_dir"], root)
    assignments = pd.read_csv(processed / "subject_assignments.csv")
    key = slice_keys(
        assignments,
        pd.read_csv(processed / "oasis_crosslink.csv"),
        pd.read_csv(processed / "augmented_links.csv"),
        pd.read_csv(processed / "fuzzy_candidate_pairs.csv",
                    usecols=["image_uid_a", "image_uid_b", "passes_confirmation"]),
    )
    subject = assignments.set_index("image_uid")["subject_id"]
    uids = assignments["image_uid"].tolist()  # the split covers all 44k images, as published pipelines do
    resolved = subject.dropna()

    rows = []
    for seed in cfg["seeds"]:
        split = random_split(uids, seed, cfg["test_fraction"])
        cats = classify_test_images(resolved, key.reindex(resolved.index), split)
        counts = cats.value_counts()
        n_test_all = int((split == "test").sum())
        rows.append({"seed": seed, "n_test_all": n_test_all, "n_test_resolved": int(len(cats)),
                     **{c: int(counts.get(c, 0)) for c in CATEGORIES}})
    trials = pd.DataFrame(rows)
    for c in CATEGORIES:
        trials[f"{c}_frac_resolved"] = trials[c] / trials["n_test_resolved"]
    summary = pd.DataFrame([{
        "n_seeds": len(trials),
        "n_images": len(uids),
        "n_resolved": int(len(resolved)),
        "n_resolved_with_slice": int(key.notna().sum()),
        **{f"{c}_frac_resolved_mean": trials[f"{c}_frac_resolved"].mean() for c in CATEGORIES},
        **{f"{c}_frac_resolved_min": trials[f"{c}_frac_resolved"].min() for c in CATEGORIES},
        **{f"{c}_frac_resolved_max": trials[f"{c}_frac_resolved"].max() for c in CATEGORIES},
    }])
    out = resolve(f"outputs/{cfg['experiment_id']}/metrics", root)
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "mechanism_trials.csv", index=False)
    summary.to_csv(out / "mechanism_summary.csv", index=False)
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 006 part 2: same-slice vs other-slice leakage on the 44k corpus.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment/006-kaggle-subject-leakage.yaml"))
    args = p.parse_args(argv)
    print(run(find_repo_root(), args.config).T.to_string())


if __name__ == "__main__":
    main()
