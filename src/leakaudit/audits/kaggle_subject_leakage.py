"""Experiment 006: how much patient (L3) leakage do the splits actually used
on the Kaggle Alzheimer's benchmark contain, now that subject ids can be
recovered (decisions 0003, 0004)?

Two scopes:
  all        the 44,000-image corpus (originals + augmented copies)
  originals  the 6,400 176x208 originals, the setting of most papers that
             use the base "Alzheimer's Dataset (4 class of Images)"

Two split families per scope, S seeds each:
  random     record-level 80/20 split: the naive split published pipelines use
  grouped    whole subjects assigned to one side: the clean control, which
             must come out with zero violations by construction

Metrics per trial, besides the structural verdict:
  test_leak_fraction           fraction of ALL test images whose group also
                               has a train image. Unresolved images are
                               singletons, so this is a lower bound.
  resolved_test_leak_fraction  the same among test images with a recovered
                               subject
  subjects_in_both / n_subjects

Pure functions plus one `run()` that reads processed inputs and writes
outputs/006-kaggle-subject-leakage/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from leakaudit.audits.l3_group import audit_l3
from leakaudit.identity.registry import build_kaggle_subject_identity
from leakaudit.splits.strategies import grouped_split, random_split
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve


def leakage_severity(registry: pd.DataFrame, split: pd.Series, resolved: pd.Series) -> dict:
    """`resolved`: bool Series indexed by image_uid, True where the group is
    a recovered subject (not an unresolved singleton)."""
    df = registry[["image_uid", "group_id"]].assign(
        fold=lambda d: d["image_uid"].map(split), resolved=lambda d: d["image_uid"].map(resolved)
    )
    if df["fold"].isna().any():
        raise ValueError("split does not cover every registry record")
    train_groups = set(df.loc[df["fold"] == "train", "group_id"])
    test = df[df["fold"] == "test"]
    leaked = test["group_id"].isin(train_groups)
    resolved_test = test[test["resolved"]]
    subj = df[df["resolved"]]
    folds_per_subject = subj.groupby("group_id")["fold"].nunique()
    return {
        "n_test": int(len(test)),
        "test_leak_fraction": float(leaked.mean()) if len(test) else 0.0,
        "n_resolved_test": int(len(resolved_test)),
        "resolved_test_leak_fraction": (
            float(resolved_test["group_id"].isin(train_groups).mean()) if len(resolved_test) else float("nan")
        ),
        "n_subjects": int(len(folds_per_subject)),
        "subjects_in_both": int((folds_per_subject > 1).sum()),
    }


def run_trials(registry: pd.DataFrame, resolved: pd.Series, seeds: list[int], test_fraction: float, scope: str) -> pd.DataFrame:
    rows = []
    uids = registry["image_uid"].tolist()
    for seed in seeds:
        for family, split in (
            ("random", random_split(uids, seed, test_fraction)),
            ("grouped", grouped_split(registry, seed, test_fraction)),
        ):
            audit = audit_l3(registry, split)
            rows.append(
                {
                    "scope": scope,
                    "split_family": family,
                    "seed": seed,
                    "verdict": audit.verdict,
                    "n_violating_groups": audit.n_violating_groups,
                    **leakage_severity(registry, split, resolved),
                }
            )
    return pd.DataFrame(rows)


def summarize(trials: pd.DataFrame) -> pd.DataFrame:
    return (
        trials.groupby(["scope", "split_family"])
        .agg(
            n_trials=("seed", "size"),
            n_leaky=("verdict", lambda v: int((v == "leaky").sum())),
            subjects_in_both_mean=("subjects_in_both", "mean"),
            n_subjects=("n_subjects", "first"),
            test_leak_fraction_mean=("test_leak_fraction", "mean"),
            test_leak_fraction_min=("test_leak_fraction", "min"),
            resolved_test_leak_fraction_mean=("resolved_test_leak_fraction", "mean"),
            resolved_test_leak_fraction_min=("resolved_test_leak_fraction", "min"),
        )
        .reset_index()
    )


def run(root: Path, config_path: Path) -> pd.DataFrame:
    cfg = load_yaml(resolve(str(config_path), root))
    kcfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed = resolve(kcfg["processed_dir"], root)
    inventory = pd.read_csv(processed / "inventory.csv")
    assignments = pd.read_csv(processed / "subject_assignments.csv")

    registry_all = build_kaggle_subject_identity(assignments, inventory, kcfg["dataset_name"])
    # Unresolved images are singletons whose group_id is their own image_uid.
    resolved = pd.Series(
        (registry_all["group_id"] != registry_all["image_uid"]).to_numpy(), index=registry_all["image_uid"].to_numpy()
    )

    originals = set(inventory.loc[inventory["filename_kind"].isin(cfg["original_filename_kinds"]), "image_uid"])
    registry_orig = registry_all[registry_all["image_uid"].isin(originals)].copy()
    # recompute group sizes within scope
    registry_orig["group_size"] = registry_orig.groupby("group_id")["image_uid"].transform("size")
    registry_orig["is_singleton"] = registry_orig["group_size"] == 1

    trials = pd.concat(
        [
            run_trials(registry_all, resolved, cfg["seeds"], cfg["test_fraction"], "all"),
            run_trials(registry_orig, resolved, cfg["seeds"], cfg["test_fraction"], "originals"),
        ],
        ignore_index=True,
    )
    summary = summarize(trials)

    out = resolve(f"outputs/{cfg['experiment_id']}", root)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    registry_all.to_csv(processed / "identity_registry_subject.csv", index=False)
    trials.to_csv(out / "metrics" / "trials.csv", index=False)
    summary.to_csv(out / "metrics" / "summary.csv", index=False)
    (out / "metrics" / "coverage.json").write_text(
        json.dumps(
            {
                "n_images_all": int(len(registry_all)),
                "n_resolved_all": int(resolved.sum()),
                "n_images_originals": int(len(registry_orig)),
                "n_resolved_originals": int(resolved[registry_orig["image_uid"]].sum()),
            },
            indent=2,
        )
    )
    _write_table(summary, out / "tables" / "table8-kaggle-subject-leakage.tex")
    return summary


def _write_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Patient (L3) leakage in Kaggle Alzheimer's splits, with subjects recovered by cross-linking to OASIS-1. "
        r"Fractions are means over seeds; ``all test'' counts unresolved images as non-leaking (lower bound).}",
        r"\label{tab:kaggle-subject-leakage}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Scope & Split & Leaky trials & Subjects in both & Leak frac.\ (all test) & Leak frac.\ (resolved test) \\",
        r"\midrule",
    ]
    for r in summary.itertuples():
        lines.append(
            f"{r.scope} & {r.split_family} & {r.n_leaky}/{r.n_trials} & "
            f"{r.subjects_in_both_mean:.1f}/{r.n_subjects} & {r.test_leak_fraction_mean:.3f} & "
            f"{r.resolved_test_leak_fraction_mean:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Experiment 006: Kaggle subject (L3) leakage audit.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment/006-kaggle-subject-leakage.yaml"))
    args = p.parse_args(argv)
    print(run(find_repo_root(), args.config).to_string(index=False))


if __name__ == "__main__":
    main()
