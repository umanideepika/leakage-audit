"""CLI: link unresolved augmented Kaggle copies to originals (and so to
OASIS-1 subjects) by embedding retrieval plus NCC verification. See
`augmented_matching.py`.

    python -m leakaudit.identity.build_augmented_matching [--device cpu|mps] [--limit N]

Inputs (Kaggle processed_dir): inventory.csv, subject_assignments.csv (from
build_subject_propagation), oasis_crosslink.csv. Writes:

  augmented_links.csv          one row per queried image
  augmented_links_summary.json counts, coverage by class, label agreement
                               (overall and excluding the tuning sample)

Re-run `build_subject_propagation` afterwards to fold the accepted links
into subject_assignments.csv.

No side effects on import: everything runs only from `main()`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.identity.augmented_matching import (
    AugmentedMatchConfig,
    canonicalize,
    embed,
    match_augmented,
    tuning_sample,
)
from leakaudit.identity.oasis_crosslink import CDR_TO_KAGGLE_CLASS
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

AUGMENTED_KINDS = ("uuid", "augmented_unresolvable", "augmented_resolvable")
ORIGINAL_KINDS = ("named", "indexed_export")


def run(root: Path, config: AugmentedMatchConfig, device: str = "cpu", limit: int | None = None) -> dict:
    kcfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    raw = resolve(kcfg["raw_dir"], root)
    processed = resolve(kcfg["processed_dir"], root)
    inv = pd.read_csv(processed / "inventory.csv")
    assignments = pd.read_csv(processed / "subject_assignments.csv")
    crosslink = pd.read_csv(processed / "oasis_crosslink.csv")
    kind = inv.set_index("image_uid")["filename_kind"]
    rel = inv.set_index("image_uid")["relative_path"]
    assignments["kind"] = assignments["image_uid"].map(kind)

    originals = assignments[assignments["kind"].isin(ORIGINAL_KINDS) & (assignments["subject_source"] == "direct")]
    # Query base = augmented copies that hashing did not resolve. Defined by
    # subject_source (not by subject_id being null) so that a re-run after
    # folding results in ("augmented_match") re-queries the same images and
    # reproduces the same tuning sample: the tool is idempotent.
    queries_all = assignments[
        assignments["kind"].isin(AUGMENTED_KINDS)
        & assignments["subject_source"].isin(["unresolved", "conflict", "augmented_match"])
    ]
    tuning = tuning_sample(queries_all["image_uid"])
    queries = queries_all.head(limit) if limit else queries_all

    def load(uids):
        return np.stack([canonicalize(Image.open(raw / rel[u]), config.foreground_threshold) for u in uids])

    t0 = time.time()
    orig_canon, query_canon = load(originals["image_uid"]), load(queries["image_uid"])
    orig_emb, query_emb = embed(orig_canon, device=device), embed(query_canon, device=device)
    t_embed = time.time() - t0
    links = match_augmented(
        query_canon, queries["image_uid"].tolist(), query_emb,
        orig_canon, originals["image_uid"].tolist(), originals["subject_id"].tolist(), orig_emb, config,
    )
    t_total = time.time() - t0

    subject_class = (
        crosslink.dropna(subset=["linked_subject_id"]).drop_duplicates("linked_subject_id")
        .set_index("linked_subject_id")["cdr"].map(CDR_TO_KAGGLE_CLASS)
    )
    links["kaggle_class"] = links["image_uid"].map(inv.set_index("image_uid")["class_label"])
    links["label_agrees"] = links["kaggle_class"] == links["matched_subject_id"].map(subject_class)
    links["in_tuning_sample"] = links["image_uid"].isin(tuning)
    links.to_csv(processed / "augmented_links.csv", index=False)

    acc = links[links["linked"]]
    held = acc[~acc["in_tuning_sample"]]
    summary = {
        "n_queried": int(len(links)),
        "n_linked": int(len(acc)),
        "link_rate": round(len(acc) / len(links), 4) if len(links) else 0.0,
        "n_distinct_subjects": int(acc["matched_subject_id"].nunique()),
        "label_agreement_all_linked": round(float(acc["label_agrees"].mean()), 5) if len(acc) else None,
        "n_linked_excluding_tuning": int(len(held)),
        "label_agreement_excluding_tuning": round(float(held["label_agrees"].mean()), 5) if len(held) else None,
        "label_agreement_unlinked_best_guess": (
            round(float(links.loc[~links["linked"], "label_agrees"].mean()), 4) if (~links["linked"]).any() else None
        ),
        "linked_by_class": acc["kaggle_class"].value_counts().to_dict(),
        "queried_by_class": links["kaggle_class"].value_counts().to_dict(),
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in config.__dict__.items()},
        "device": device,
        "limit": limit,
        "seconds_embedding": round(t_embed, 1),
        "seconds_total": round(t_total, 1),
    }
    (processed / "augmented_links_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main(argv: list[str] | None = None) -> None:
    d = AugmentedMatchConfig()
    p = argparse.ArgumentParser(description="Link augmented Kaggle copies to originals (embedding + NCC).")
    p.add_argument("--top-k", type=int, default=d.top_k)
    p.add_argument("--min-ncc", type=float, default=d.min_ncc)
    p.add_argument("--min-margin", type=float, default=d.min_margin)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None, help="Only the first N queries (smoke runs).")
    args = p.parse_args(argv)
    cfg = AugmentedMatchConfig(top_k=args.top_k, min_ncc=args.min_ncc, min_margin=args.min_margin)
    for k, v in run(find_repo_root(), cfg, args.device, args.limit).items():
        print(f"{k:36} {v}")


if __name__ == "__main__":
    main()
