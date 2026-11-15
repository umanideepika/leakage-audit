"""CLI: fuzzy perceptual-hash clustering over an M0 Kaggle inventory.

    python -m leakaudit.identity.build_fuzzy_clusters --dataset kaggle_alzheimer_4class --workers 4

Writes to the dataset's processed_dir:
  fuzzy_hashes.csv            per image: 4 hashes as hex
  fuzzy_candidate_pairs.csv   LSH candidates with >= --keep-min-signals agreeing
                              signals (all candidates at 44k images are ~1e7
                              rows; the default 2 keeps every confirmed pair
                              plus near-misses for threshold tuning)
  fuzzy_clusters.csv          per image: cluster id, size, edges, edge density
  fuzzy_summary.json          config, counts, warnings

Does not modify `identity_registry.csv`: fusing fuzzy clusters into the
registry is a separate, validated step.

No side effects on import: everything runs only from `main()`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from leakaudit.identity.fuzzy_clusters import FuzzyHashConfig, build_fuzzy_clusters
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_DATASET_CONFIGS = {"kaggle_alzheimer_4class": "configs/data/kaggle_alzheimer_4class.yaml"}


def image_paths_from_inventory(inventory: pd.DataFrame, raw_dir: Path) -> dict[str, str]:
    """Map image_uid -> absolute path for every decodable inventory row."""
    decodable = inventory[inventory["decodable"].astype(bool)]
    return {uid: str(raw_dir / rel) for uid, rel in zip(decodable["image_uid"], decodable["relative_path"])}


def run(root: Path, dataset: str, config: FuzzyHashConfig, keep_min_signals: int = 2) -> dict:
    cfg = load_yaml(resolve(_DATASET_CONFIGS[dataset], root))
    processed_dir = resolve(cfg["processed_dir"], root)
    raw_dir = resolve(cfg["raw_dir"], root)
    inventory_path = processed_dir / "inventory.csv"
    if not inventory_path.is_file():
        raise FileNotFoundError(
            f"{inventory_path} not found; run M0 first: python -m leakaudit.data.build_inventory --dataset {dataset}"
        )
    inventory = pd.read_csv(inventory_path)
    paths = image_paths_from_inventory(inventory, raw_dir)

    result = build_fuzzy_clusters(paths, config)

    processed_dir.mkdir(parents=True, exist_ok=True)
    result.hashes.to_csv(processed_dir / "fuzzy_hashes.csv", index=False)
    kept = result.candidate_pairs[result.candidate_pairs["n_signals_agreeing"] >= keep_min_signals]
    kept.to_csv(processed_dir / "fuzzy_candidate_pairs.csv", index=False)
    result.clusters.to_csv(processed_dir / "fuzzy_clusters.csv", index=False)

    summary = {
        "dataset_name": cfg["dataset_name"],
        **result.summary,
        "keep_min_signals": keep_min_signals,
        "n_candidate_pairs_written": len(kept),
        "warnings": result.warnings,
    }
    (processed_dir / "fuzzy_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    defaults = FuzzyHashConfig()
    p = argparse.ArgumentParser(description="Fuzzy perceptual-hash near-duplicate clustering.")
    p.add_argument("--dataset", required=True, choices=sorted(_DATASET_CONFIGS))
    p.add_argument("--n-bands", type=int, default=defaults.n_bands)
    p.add_argument("--max-bucket-size", type=int, default=defaults.max_bucket_size)
    p.add_argument("--max-dhash-coarse-distance", type=int, default=defaults.max_dhash_coarse_distance)
    p.add_argument("--max-phash-coarse-distance", type=int, default=defaults.max_phash_coarse_distance)
    p.add_argument("--max-dhash-fine-distance", type=int, default=defaults.max_dhash_fine_distance)
    p.add_argument("--max-phash-fine-distance", type=int, default=defaults.max_phash_fine_distance)
    p.add_argument("--min-agreeing-signals", type=int, default=defaults.min_agreeing_signals)
    p.add_argument(
        "--max-expected-cluster-size", type=int, default=defaults.max_expected_cluster_size,
        help="Refinement trigger and warning threshold; -1 disables both.",
    )
    p.add_argument("--no-refine", action="store_true", help="Disable Louvain refinement of oversized components.")
    p.add_argument("--louvain-resolution", type=float, default=defaults.louvain_resolution)
    p.add_argument("--louvain-seed", type=int, default=defaults.louvain_seed)
    p.add_argument("--keep-min-signals", type=int, default=2)
    p.add_argument("--workers", type=int, default=1)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = FuzzyHashConfig(
        n_bands=args.n_bands,
        max_bucket_size=args.max_bucket_size,
        max_dhash_coarse_distance=args.max_dhash_coarse_distance,
        max_phash_coarse_distance=args.max_phash_coarse_distance,
        max_dhash_fine_distance=args.max_dhash_fine_distance,
        max_phash_fine_distance=args.max_phash_fine_distance,
        min_agreeing_signals=args.min_agreeing_signals,
        max_expected_cluster_size=None if args.max_expected_cluster_size == -1 else args.max_expected_cluster_size,
        refine_large_components=not args.no_refine,
        louvain_resolution=args.louvain_resolution,
        louvain_seed=args.louvain_seed,
        n_workers=args.workers,
    )
    summary = run(find_repo_root(), args.dataset, config, keep_min_signals=args.keep_min_signals)
    for key in ("n_images_hashed", "n_candidate_pairs", "n_confirmed_edges", "n_clusters",
                "n_images_in_nonsingleton_clusters", "largest_cluster_size", "n_skipped_lsh_buckets"):
        print(f"{key:36} {summary[key]}")
    for w in summary["warnings"]:
        print(f"[WARN] {w}")


if __name__ == "__main__":
    main()
