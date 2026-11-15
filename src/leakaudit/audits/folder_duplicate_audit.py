"""Duplicate-contamination (L2) audit of any image benchmark shipped as
folders: `<root>/<split>/<class>/<file>`, e.g. the Kaggle Brain Tumor MRI
dataset (`Training/`, `Testing/`).

No ids and no external data are needed. Per image: sha256 (exact copies)
plus the fuzzy perceptual-hash clusters of `identity.fuzzy_clusters`
(near-copies: re-encodes, resizes, small edits). Reported:

  * test images with an exact / near duplicate in train  (L2 leakage)
  * duplicate groups whose members carry different class labels
    (label noise: the same picture filed under two diagnoses)
  * within-split duplicate groups (redundancy inflating the effective n)

Near-duplicate figures inherit the fuzzy clustering's thresholds, which
were calibrated on brain MRI (decision 0003 lineage). On a new dataset they
are a measurement under those thresholds, not ground truth. Spot-check the
listed pairs.

    python -m leakaudit.audits.folder_duplicate_audit --images-dir data/raw/kaggle_brain_tumor --out-dir outputs/009-brain-tumor-duplicates
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from leakaudit.identity.fuzzy_clusters import FuzzyHashConfig, build_fuzzy_clusters

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test",
               "val": "val", "valid": "val", "validation": "val"}


def scan_folder(root: Path) -> pd.DataFrame:
    """One row per image: image_uid (relative path), split, class_label, sha256.
    The split is the first path component that names a split; the class is
    the image's parent folder."""
    rows = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = p.relative_to(root)
        split = next((SPLIT_NAMES[x.lower()] for x in rel.parts[:-1] if x.lower() in SPLIT_NAMES), None)
        rows.append({"image_uid": rel.as_posix(), "split": split, "class_label": rel.parts[-2] if len(rel.parts) > 1 else None,
                     "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    if not rows:
        raise FileNotFoundError(f"no images under {root}")
    return pd.DataFrame(rows)


def group_report(meta: pd.DataFrame, group_col: str) -> dict:
    """Leakage / label-conflict / redundancy figures for one grouping."""
    g = meta.groupby(group_col)
    sizes = g["image_uid"].transform("size")
    in_group = meta[sizes > 1]
    groups = in_group.groupby(group_col)
    n_splits = groups["split"].nunique()
    n_labels = groups["class_label"].nunique()
    train_keys = set(meta.loc[meta["split"] == "train", group_col])
    test = meta[meta["split"] == "test"]
    leaked_test = test[test[group_col].isin(train_keys)]
    return {
        "n_duplicate_groups": int(len(n_splits)),
        "n_images_in_duplicate_groups": int(len(in_group)),
        "n_groups_crossing_split": int((n_splits > 1).sum()),
        "n_test_images": int(len(test)),
        "n_test_images_with_duplicate_in_train": int(len(leaked_test)),
        "test_leak_fraction": round(len(leaked_test) / len(test), 4) if len(test) else None,
        "test_leak_by_class": leaked_test["class_label"].value_counts().to_dict(),
        "n_groups_with_conflicting_labels": int((n_labels > 1).sum()),
        "n_images_in_label_conflicting_groups": int(in_group[in_group[group_col].isin(n_labels.index[n_labels > 1])].shape[0]),
    }


def run(images_dir: Path, out_dir: Path, config: FuzzyHashConfig | None = None) -> dict:
    meta = scan_folder(images_dir)
    fuzzy = build_fuzzy_clusters({u: str(images_dir / u) for u in meta["image_uid"]}, config or FuzzyHashConfig())
    meta = meta.merge(fuzzy.clusters[["image_uid", "fuzzy_cluster_id", "cluster_size", "cluster_edge_density"]],
                      on="image_uid", how="left")
    # Exact copies are always near copies: close the fuzzy relation over sha256.
    meta["near_group"] = meta.groupby("sha256")["fuzzy_cluster_id"].transform("first").fillna(meta["image_uid"])

    summary = {
        "images_dir": str(images_dir),
        "n_images": int(len(meta)),
        "split_counts": meta["split"].value_counts(dropna=False).to_dict(),
        "exact": group_report(meta, "sha256"),
        "near": group_report(meta, "near_group"),
        "fuzzy_summary": {k: v for k, v in fuzzy.summary.items() if k != "config"},
        "fuzzy_warnings": fuzzy.warnings,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(exist_ok=True)
    meta.to_csv(out_dir / "images.csv", index=False)  # per-image, large: not tracked
    crossing = meta[meta.groupby("near_group")["split"].transform("nunique") > 1].sort_values(["near_group", "split"])
    crossing.to_csv(out_dir / "metrics" / "cross_split_duplicate_groups.csv", index=False)
    conflicts = meta[meta.groupby("near_group")["class_label"].transform("nunique") > 1].sort_values("near_group")
    conflicts.to_csv(out_dir / "metrics" / "label_conflict_groups.csv", index=False)
    (out_dir / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="L2 duplicate audit of a folder-structured image benchmark.")
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    s = run(args.images_dir, args.out_dir, FuzzyHashConfig(n_workers=args.workers))
    print(json.dumps({k: s[k] for k in ("n_images", "split_counts", "exact", "near")}, indent=2, default=str))


if __name__ == "__main__":
    main()
