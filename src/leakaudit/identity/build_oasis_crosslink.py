"""CLI: link Kaggle images to OASIS-1 subjects (see `oasis_crosslink.py`).

    python -m leakaudit.identity.build_oasis_crosslink

Reads the Kaggle M0 inventory, every OASIS-1 T88 masked volume under the
OASIS raw_dir (all sessions present on disk), and the OASIS clinical xlsx.
Writes to the Kaggle processed_dir:

  oasis_crosslink.csv          one row per queried Kaggle image: nearest
                               slice, distances, margin, linked decision,
                               pixel correlation, label check
  oasis_crosslink_summary.json counts, link rate, label agreement, settings

Queries only the 176x208 Kaggle images by default (the size of the T88
volumes); other sizes are augmented/resampled copies and are linked later
through their content clusters, not by direct slice matching.

No side effects on import: everything runs only from `main()`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.identity.oasis_crosslink import (
    build_slice_index,
    decide_links,
    label_agreement,
    match_images,
    pixel_correlation,
)
from leakaudit.reproductions.yagis2021.analyze_format import load_analyze_volume
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SESSION_RE = re.compile(r"(OAS1_\d{4})_(MR\d+)")


def find_t88_volumes(oasis_raw_dir: Path) -> dict[str, Path]:
    """{session key 'OAS1_0001_MR1': path}. Sessions are discovered from
    disk, so newly downloaded discs are picked up without code changes."""
    found = {}
    for path in sorted(oasis_raw_dir.rglob("*_t88_masked_gfc.img")):
        m = _SESSION_RE.search(path.as_posix())
        if m and "T88_111" in path.parts:
            found[f"{m.group(1)}_{m.group(2)}"] = path
    return found


def cdr_by_subject(clinical: pd.DataFrame) -> pd.Series:
    """CDR per subject id, from the first-session row (CDR is a per-subject
    clinical rating in OASIS-1 cross-sectional; MR2 reliability rows repeat it)."""
    df = clinical.copy()
    df["subject_id"] = df["ID"].str.extract(r"(OAS1_\d{4})", expand=False)
    df = df.sort_values("ID").drop_duplicates("subject_id")
    return df.set_index("subject_id")["CDR"]


def _link_and_check(
    root: Path, images: dict, kaggle_class: pd.Series, max_phash_distance: int, min_margin: int
) -> tuple[pd.DataFrame, dict]:
    """Shared core of both CLI modes: index OASIS, link `images`, then add
    the two independent checks (pixel correlation, label vs CDR)."""
    oasis_cfg = load_yaml(resolve("configs/data/oasis1.yaml", root))
    oasis_raw = resolve(oasis_cfg["raw_dir"], root)
    volume_paths = find_t88_volumes(oasis_raw)
    if not volume_paths:
        raise FileNotFoundError(f"no T88 masked volumes found under {oasis_raw}")

    def volumes():
        for key, path in volume_paths.items():
            yield key[:9], key, load_analyze_volume(path).data

    index = build_slice_index(volumes())
    links = decide_links(match_images(images, index), max_phash_distance, min_margin)

    # Independent check 1: pixel correlation at the chosen slice.
    links["pixel_correlation"] = np.nan
    for key, part in links[links["linked"]].groupby("matched_volume_key"):
        vol = load_analyze_volume(volume_paths[key]).data
        for i, row in part.iterrows():
            links.at[i, "pixel_correlation"] = pixel_correlation(images[row.image_uid], vol[:, :, row.matched_slice_z])

    # Independent check 2: Kaggle class vs the linked subject's CDR.
    clinical = pd.read_excel(oasis_raw / oasis_cfg["clinical_xlsx_name"])
    cdr = cdr_by_subject(clinical)
    agreement = label_agreement(links, kaggle_class, cdr)
    links = links.merge(agreement[["image_uid", "cdr", "cdr_class", "label_agrees"]], on="image_uid", how="left")
    links["kaggle_class"] = links["image_uid"].map(kaggle_class)

    linked = links[links["linked"]]
    checkable = linked[linked["label_agrees"].notna()]
    indexed_subjects = sorted({k[:9] for k in volume_paths})
    summary = {
        "n_oasis_sessions_indexed": len(volume_paths),
        "n_oasis_subjects_indexed": len(indexed_subjects),
        "n_slices_indexed": len(index),
        "n_kaggle_images_queried": len(links),
        "n_linked": int(len(linked)),
        "link_rate": round(len(linked) / len(links), 4) if len(links) else 0.0,
        "n_distinct_linked_subjects": int(linked["linked_subject_id"].nunique()),
        "n_label_checkable": int(len(checkable)),
        "n_label_agree": int(checkable["label_agrees"].astype(bool).sum()),
        "min_pixel_correlation_linked": float(linked["pixel_correlation"].min()) if len(linked) else None,
        "median_pixel_correlation_linked": float(linked["pixel_correlation"].median()) if len(linked) else None,
        "phash_distance_histogram_unlinked": links.loc[~links["linked"], "phash_distance"].describe().round(2).to_dict(),
        "max_phash_distance": max_phash_distance,
        "min_margin": min_margin,
    }
    return links, summary


def run(root: Path, max_phash_distance: int, min_margin: int, all_sizes: bool = False) -> dict:
    """Inventory mode: link the M0 Kaggle inventory's images."""
    kaggle_cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    kaggle_raw = resolve(kaggle_cfg["raw_dir"], root)
    kaggle_processed = resolve(kaggle_cfg["processed_dir"], root)

    inventory = pd.read_csv(kaggle_processed / "inventory.csv")
    query = inventory[inventory["decodable"].astype(bool)]
    if not all_sizes:
        query = query[(query["width"] == 176) & (query["height"] == 208)]

    images = {}
    for uid, rel in zip(query["image_uid"], query["relative_path"]):
        with Image.open(kaggle_raw / rel) as img:
            images[uid] = img.convert("L")
    kaggle_class = inventory.set_index("image_uid")["class_label"]

    links, summary = _link_and_check(root, images, kaggle_class, max_phash_distance, min_margin)
    summary["all_sizes"] = all_sizes
    links.to_csv(kaggle_processed / "oasis_crosslink.csv", index=False)
    (kaggle_processed / "oasis_crosslink_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
_SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test", "val": "val", "valid": "val"}


def _split_and_class(rel: Path, class_labels: set[str]) -> tuple[str | None, str | None]:
    """Shipped split and class from the folder names on the path (any depth)."""
    split = cls = None
    for part in rel.parts[:-1]:
        split = _SPLIT_NAMES.get(part.lower(), split)
        cls = part if part in class_labels else cls
    return split, cls


def shipped_split_audit(links: pd.DataFrame, sha256: pd.Series) -> dict:
    """Patient overlap and exact-duplicate overlap between shipped splits.
    `links` needs image_uid, split, linked_subject_id; `sha256` is indexed by
    image_uid."""
    out: dict = {}
    if not {"train", "test"} <= set(links["split"].dropna()):
        return {"shipped_split_present": False}
    tr = links[links["split"] == "train"]
    te = links[links["split"] == "test"]
    tr_subj = set(tr["linked_subject_id"].dropna())
    te_linked = te[te["linked_subject_id"].notna()]
    tr_sha = set(tr["image_uid"].map(sha256))
    out.update(
        shipped_split_present=True,
        n_train_images=int(len(tr)),
        n_test_images=int(len(te)),
        n_train_subjects=len(tr_subj),
        n_test_subjects=int(te_linked["linked_subject_id"].nunique()),
        n_subjects_in_both=len(tr_subj & set(te_linked["linked_subject_id"])),
        n_test_images_with_subject_in_train=int(te_linked["linked_subject_id"].isin(tr_subj).sum()),
        n_test_images_linked=int(len(te_linked)),
        n_test_images_byte_identical_to_a_train_image=int(te["image_uid"].map(sha256).isin(tr_sha).sum()),
    )
    return out


def run_folder(
    root: Path, images_dir: Path, out_dir: Path, max_phash_distance: int, min_margin: int
) -> dict:
    """Folder mode: link every image under `images_dir` (any size; e.g. a
    different Kaggle mirror). Class and shipped split come from folder names.
    Also audits the shipped split for patient overlap and exact duplicates."""
    import hashlib

    kaggle_cfg = load_yaml(resolve("configs/data/kaggle_alzheimer_4class.yaml", root))
    class_labels = set(kaggle_cfg.get("class_labels", []))
    paths = sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"no images under {images_dir}")

    images, rows = {}, []
    for p in paths:
        uid = p.relative_to(images_dir).as_posix()
        split, cls = _split_and_class(p.relative_to(images_dir), class_labels)
        with Image.open(p) as img:
            images[uid] = img.convert("L")
            size = img.size
        rows.append((uid, split, cls, hashlib.sha256(p.read_bytes()).hexdigest(), size[0], size[1]))
    meta = pd.DataFrame(rows, columns=["image_uid", "split", "kaggle_class", "sha256", "width", "height"]).set_index("image_uid")

    links, summary = _link_and_check(root, images, meta["kaggle_class"], max_phash_distance, min_margin)
    links["split"] = links["image_uid"].map(meta["split"])
    links["sha256"] = links["image_uid"].map(meta["sha256"])
    summary.update(
        images_dir=str(images_dir),
        image_sizes={f"{w}x{h}": int(n) for (w, h), n in meta.groupby(["width", "height"]).size().items()},
        **shipped_split_audit(links, meta["sha256"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    links.to_csv(out_dir / "oasis_crosslink.csv", index=False)
    (out_dir / "oasis_crosslink_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Link Kaggle images to OASIS-1 subjects by slice matching.")
    p.add_argument("--max-phash-distance", type=int, default=12)
    p.add_argument("--min-margin", type=int, default=10)
    p.add_argument("--all-sizes", action="store_true", help="Query every decodable image, not only 176x208.")
    p.add_argument("--images-dir", type=Path, help="Folder mode: link every image under this folder instead of the inventory.")
    p.add_argument("--out-dir", type=Path, help="Folder mode: where to write outputs (required with --images-dir).")
    args = p.parse_args(argv)
    root = find_repo_root()
    if args.images_dir:
        if not args.out_dir:
            p.error("--out-dir is required with --images-dir")
        summary = run_folder(root, args.images_dir, args.out_dir, args.max_phash_distance, args.min_margin)
    else:
        summary = run(root, args.max_phash_distance, args.min_margin, args.all_sizes)
    for k, v in summary.items():
        if not isinstance(v, dict):
            print(f"{k:34} {v}")


if __name__ == "__main__":
    main()
