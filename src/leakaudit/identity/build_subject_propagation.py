"""CLI: assign OASIS subject ids to Kaggle images (direct cross-links plus
propagation through fuzzy clusters; see `subject_propagation.py`).

    python -m leakaudit.identity.build_subject_propagation [--mode one_hop|cluster] [--max-cluster-size 20]

Needs, in the Kaggle processed_dir: inventory.csv, fuzzy_clusters.csv,
fuzzy_candidate_pairs.csv (from build_fuzzy_clusters) and oasis_crosslink.csv
(from build_oasis_crosslink). Writes:

  subject_assignments.csv          one row per image: subject_id, subject_source
                                   (direct | propagated | augmented_match | conflict | unresolved);
                                   augmented_match comes from augmented_links.csv when present
  subject_propagation_summary.json counts, cluster purity, label agreement by source

No side effects on import: everything runs only from `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from leakaudit.identity.oasis_crosslink import CDR_TO_KAGGLE_CLASS
from leakaudit.identity.subject_propagation import class_consistency, propagate_subjects
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve


def apply_augmented_links(assignments: pd.DataFrame, links: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Give a subject to images that hashing left unresolved (or in
    conflict) but `augmented_matching` linked. Never overrides a direct or
    hash-propagated subject. Returns (assignments, n_applied)."""
    out = assignments.copy()
    accepted = links[links["linked"].astype(bool)].set_index("image_uid")["matched_subject_id"]
    target = out["subject_source"].isin(["unresolved", "conflict"]) & out["image_uid"].isin(accepted.index)
    out.loc[target, "subject_id"] = out.loc[target, "image_uid"].map(accepted)
    out.loc[target, "subject_source"] = "augmented_match"
    return out, int(target.sum())


def run(root: Path, mode: str = "one_hop", max_cluster_size: int = 20, include_augmented_links: bool = True) -> dict:
    cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    processed = resolve(cfg["processed_dir"], root)
    needed = ["inventory.csv", "fuzzy_clusters.csv", "fuzzy_candidate_pairs.csv", "oasis_crosslink.csv"]
    missing = [n for n in needed if not (processed / n).is_file()]
    if missing:
        raise FileNotFoundError(f"missing inputs in {processed}: {missing}")

    inventory = pd.read_csv(processed / "inventory.csv")
    crosslink = pd.read_csv(processed / "oasis_crosslink.csv")
    result = propagate_subjects(
        pd.read_csv(processed / "fuzzy_clusters.csv"),
        crosslink,
        pd.read_csv(processed / "fuzzy_candidate_pairs.csv"),
        mode=mode,
        max_cluster_size=max_cluster_size,
    )

    assignments = result.assignments.copy()
    n_augmented = 0
    aug_path = processed / "augmented_links.csv"
    if include_augmented_links and aug_path.is_file():
        assignments, n_augmented = apply_augmented_links(assignments, pd.read_csv(aug_path))

    subject_class = (
        crosslink.dropna(subset=["linked_subject_id"])
        .drop_duplicates("linked_subject_id")
        .set_index("linked_subject_id")["cdr"]
        .map(CDR_TO_KAGGLE_CLASS)
    )
    agreement = class_consistency(assignments, inventory.set_index("image_uid")["class_label"], subject_class)

    assignments.to_csv(processed / "subject_assignments.csv", index=False)
    summary = {
        **result.summary,
        "n_augmented_match": n_augmented,
        "n_with_subject_total": int(assignments["subject_id"].notna().sum()),
        "label_agreement_by_source": agreement.to_dict("records"),
    }
    (processed / "subject_propagation_summary.json").write_text(json.dumps(summary, indent=2, default=int))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Assign OASIS subject ids to Kaggle images.")
    p.add_argument("--mode", choices=["one_hop", "cluster"], default="one_hop")
    p.add_argument("--max-cluster-size", type=int, default=20)
    p.add_argument("--no-augmented-links", action="store_true",
                   help="Ignore augmented_links.csv (from build_augmented_matching) even if present.")
    args = p.parse_args(argv)
    summary = run(find_repo_root(), args.mode, args.max_cluster_size, not args.no_augmented_links)
    for k, v in summary.items():
        print(f"{k:34} {v}")


if __name__ == "__main__":
    main()
