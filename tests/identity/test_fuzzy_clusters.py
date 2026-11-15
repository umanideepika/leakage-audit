"""Tests for fuzzy perceptual-hash clustering (ported from the prototype repo).

Synthetic, procedurally generated images stand in for real MRI:
  - a seed-dependent radial blob  -> a base slice
  - small-noise perturbations     -> adjacent slices / re-encodes (should cluster)
  - independent random noise      -> unrelated scans (should not)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from leakaudit.identity.build_fuzzy_clusters import image_paths_from_inventory, run
from leakaudit.identity.fuzzy_clusters import (
    FuzzyHashConfig,
    build_fuzzy_clusters,
    cluster_near_duplicates,
    compute_hashes,
    find_candidate_pairs,
)
from leakaudit.identity.lsh import generate_candidate_pairs
from leakaudit.identity.perceptual_hash import (
    COARSE_HASH_SIZE,
    FINE_HASH_SIZE,
    compute_dhash,
    compute_phash,
    hamming_distance,
)

COARSE_BITS = COARSE_HASH_SIZE**2
FINE_BITS = FINE_HASH_SIZE**2


def make_base_slice(seed: int = 0, size: int = 64) -> Image.Image:
    """Blob centre and radius depend on the seed, so different seeds are
    structurally different images, not just different noise."""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(0.25, 0.75, size=2) * size
    radius_scale = rng.uniform(2.5, 6.0)
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    arr = np.clip(180 - r * radius_scale + rng.normal(0, 3, size=(size, size)), 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def make_near_duplicate(base: Image.Image, seed: int, noise_std: float = 4.0, shift: float = 2.0) -> Image.Image:
    arr = np.asarray(base.convert("L"), dtype=np.float64)
    rng = np.random.default_rng(seed)
    arr2 = np.clip(arr + rng.normal(0, noise_std, arr.shape) + shift, 0, 255).astype(np.uint8)
    return Image.fromarray(arr2).convert("RGB")


def make_unrelated(seed: int, size: int = 64) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, size=(size, size)).astype(np.uint8)).convert("RGB")


def _write_images(directory: Path, images: dict[str, Image.Image]) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for uid, img in images.items():
        p = directory / f"{uid}.png"
        img.save(p)
        paths[uid] = str(p)
    return paths


# Verified (base_seed, near-duplicate seeds) combinations: under the default
# strict thresholds each forms one fully connected, mutually separated clique.
# An arbitrary noise draw is NOT guaranteed to clear all four thresholds.
VERIFIED_GROUPS = [(0, [1, 2, 3]), (1, [1, 2, 3]), (2, [1, 5, 11])]


def _verified_group_images() -> dict[str, Image.Image]:
    images = {}
    for g, (base_seed, near_seeds) in enumerate(VERIFIED_GROUPS):
        base = make_base_slice(seed=base_seed)
        variants = [base] + [make_near_duplicate(base, seed=s, noise_std=1.5, shift=0.5) for s in near_seeds]
        for i, img in enumerate(variants):
            images[f"g{g}_s{i}"] = img
    for i in range(4):
        images[f"single{i}"] = make_unrelated(seed=5000 + i)
    return images


# --------------------------------------------------------------------------
# Hash primitives
# --------------------------------------------------------------------------


def test_identical_images_have_zero_distance():
    img = make_base_slice(seed=1)
    assert hamming_distance(compute_dhash(img, 8), compute_dhash(img, 8)) == 0
    assert hamming_distance(compute_phash(img, 16), compute_phash(img, 16)) == 0


def test_near_duplicate_is_much_closer_than_unrelated():
    base = make_base_slice(seed=1)
    near_dist = hamming_distance(compute_dhash(make_near_duplicate(base, seed=2), 16), compute_dhash(base, 16))
    far_dist = hamming_distance(compute_dhash(make_unrelated(seed=99), 16), compute_dhash(base, 16))
    assert near_dist < FINE_BITS * 0.15 < FINE_BITS * 0.35 < far_dist


def test_hash_bit_length_matches_hash_size():
    img = make_base_slice(seed=1)
    assert compute_dhash(img, 8).bit_length() <= COARSE_BITS
    assert compute_phash(img, 16).bit_length() <= FINE_BITS


# --------------------------------------------------------------------------
# LSH
# --------------------------------------------------------------------------


def test_lsh_finds_pairs_sharing_an_exact_band():
    hashes = {"a": 0b1111_0000_1010_0011, "b": 0b1111_0000_0101_1100, "c": 0b0000_1111_1111_1111}
    candidates, skipped = generate_candidate_pairs(hashes, total_bits=16, n_bands=4)
    assert ("a", "b") in candidates
    assert ("a", "c") not in candidates and ("b", "c") not in candidates
    assert skipped == 0


def test_lsh_skips_and_counts_oversized_buckets():
    hashes = {f"img{i}": 0xFFFF for i in range(50)}
    with pytest.warns(UserWarning, match="exceeded max_bucket_size"):
        candidates, skipped = generate_candidate_pairs(hashes, total_bits=16, n_bands=4, max_bucket_size=10)
    assert candidates == set()
    assert skipped == 4  # one oversized bucket per band


def test_lsh_rejects_non_divisible_bands():
    with pytest.raises(ValueError, match="divisible"):
        generate_candidate_pairs({"a": 1, "b": 2}, total_bits=17, n_bands=4)


# --------------------------------------------------------------------------
# Confirmation and clustering
# --------------------------------------------------------------------------


def test_config_rejects_invalid_signal_count():
    with pytest.raises(ValueError, match="min_agreeing_signals"):
        FuzzyHashConfig(min_agreeing_signals=5)


def test_find_candidate_pairs_confirms_near_duplicate_only(tmp_path):
    base = make_base_slice(seed=0)
    paths = _write_images(
        tmp_path,
        {"base": base, "near": make_near_duplicate(base, seed=1, noise_std=1.5, shift=0.5), "far": make_unrelated(99)},
    )
    pairs = find_candidate_pairs(compute_hashes(paths), FuzzyHashConfig())
    confirmed = {frozenset((r.image_uid_a, r.image_uid_b)) for r in pairs.itertuples() if r.passes_confirmation}
    assert frozenset({"base", "near"}) in confirmed
    assert frozenset({"base", "far"}) not in confirmed
    assert frozenset({"near", "far"}) not in confirmed


def test_compute_hashes_records_unreadable_files(tmp_path):
    paths = _write_images(tmp_path, {"ok": make_base_slice(seed=0)})
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    paths["bad"] = str(bad)
    df = compute_hashes(paths)
    assert df["image_uid"].tolist() == ["ok"]
    assert df.attrs["unreadable_image_uids"] == ["bad"]
    assert len(df.loc[0, "phash_fine"]) == FINE_BITS // 4


def test_clustering_groups_confirmed_edges_and_keeps_singletons():
    pairs = pd.DataFrame(
        {
            "image_uid_a": ["a", "b", "d"],
            "image_uid_b": ["b", "c", "e"],
            "passes_confirmation": [True, True, False],
        }
    )
    by_id = cluster_near_duplicates(pairs, ["a", "b", "c", "d", "e", "f"]).set_index("image_uid")
    assert by_id.loc["a", "fuzzy_cluster_id"] == by_id.loc["b", "fuzzy_cluster_id"] == by_id.loc["c", "fuzzy_cluster_id"]
    assert by_id.loc["a", "cluster_size"] == 3
    assert by_id.loc["a", "cluster_edge_density"] == pytest.approx(2 / 3, abs=1e-4)
    assert by_id.loc["d", "fuzzy_cluster_id"] != by_id.loc["e", "fuzzy_cluster_id"]
    assert by_id.loc["f", "cluster_size"] == 1


def test_cluster_ids_are_deterministic_largest_first():
    pairs = pd.DataFrame({"image_uid_a": ["x", "p"], "image_uid_b": ["y", "q"], "passes_confirmation": [True, True]})
    pairs = pd.concat([pairs, pd.DataFrame({"image_uid_a": ["q"], "image_uid_b": ["r"], "passes_confirmation": [True]})])
    first = cluster_near_duplicates(pairs, ["x", "y", "p", "q", "r", "z"])
    second = cluster_near_duplicates(pairs.iloc[::-1], ["z", "r", "q", "p", "y", "x"])
    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))
    assert first.set_index("image_uid").loc["p", "fuzzy_cluster_id"] == "fuzzy-000000"  # size-3 cluster first


def test_louvain_splits_two_cliques_joined_by_one_bridge():
    cliques = [[f"a{i}" for i in range(6)], [f"b{i}" for i in range(6)]]
    edges = [(u, v) for clique in cliques for i, u in enumerate(clique) for v in clique[i + 1 :]]
    edges.append(("a0", "b0"))  # the single bridge that chains them
    pairs = pd.DataFrame(edges, columns=["image_uid_a", "image_uid_b"]).assign(passes_confirmation=True)
    uids = cliques[0] + cliques[1]

    unrefined = cluster_near_duplicates(pairs, uids, FuzzyHashConfig(refine_large_components=False))
    assert unrefined["cluster_size"].max() == 12

    refined = cluster_near_duplicates(pairs, uids, FuzzyHashConfig(max_expected_cluster_size=8))
    assert refined.attrs["n_components_refined"] == 1
    assert refined["cluster_size"].max() == 6
    by_id = refined.set_index("image_uid")
    assert by_id.loc[cliques[0], "fuzzy_cluster_id"].nunique() == 1
    assert by_id.loc["a1", "fuzzy_cluster_id"] != by_id.loc["b1", "fuzzy_cluster_id"]


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


def test_build_fuzzy_clusters_recovers_verified_groups(tmp_path):
    result = build_fuzzy_clusters(_write_images(tmp_path, _verified_group_images()))
    by_id = result.clusters.set_index("image_uid")
    group_ids = set()
    for g in range(len(VERIFIED_GROUPS)):
        ids = by_id.loc[[f"g{g}_s{i}" for i in range(4)]]
        assert ids["fuzzy_cluster_id"].nunique() == 1
        assert (ids["cluster_edge_density"] == 1.0).all()
        group_ids.add(ids["fuzzy_cluster_id"].iloc[0])
    assert len(group_ids) == 3
    assert result.summary["n_images_hashed"] == 16
    assert result.summary["n_images_in_nonsingleton_clusters"] == 12
    assert result.warnings == []


def test_build_fuzzy_clusters_rejects_empty_input():
    with pytest.raises(ValueError, match="No images"):
        build_fuzzy_clusters({})


def test_default_thresholds_resist_chaining_at_moderate_scale(tmp_path):
    """Regression test: a looser rule merged a 300-group synthetic set into one
    component. Treat a failure here as a correctness regression, not a
    threshold to loosen."""
    images = {}
    for g in range(80):
        base = make_base_slice(seed=g)
        for s in range(5):
            images[f"p{g}_s{s}"] = base if s == 0 else make_near_duplicate(base, seed=g * 100 + s, noise_std=2.0, shift=1.0)
    result = build_fuzzy_clusters(_write_images(tmp_path, images))
    assert result.summary["largest_cluster_size"] <= 15
    assert not any("exceed max_expected_cluster_size" in w for w in result.warnings)


def test_cli_run_writes_outputs_from_m0_inventory(tmp_path):
    root = tmp_path / "repo"
    (root / "configs" / "data").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'fake'\n")
    (root / "configs" / "data" / "kaggle_alzheimer_4class.yaml").write_text(
        "dataset_name: kaggle_alzheimer_4class\n"
        "raw_dir: data/raw/kaggle_alzheimer_4class\n"
        "processed_dir: data/processed/kaggle_alzheimer_4class\n"
    )
    raw = root / "data" / "raw" / "kaggle_alzheimer_4class" / "NonDemented"
    paths = _write_images(raw, _verified_group_images())
    inventory = pd.DataFrame(
        {
            "image_uid": list(paths) + ["broken"],
            "relative_path": [f"NonDemented/{Path(p).name}" for p in paths.values()] + ["NonDemented/broken.png"],
            "decodable": [True] * len(paths) + [False],
        }
    )
    processed = root / "data" / "processed" / "kaggle_alzheimer_4class"
    processed.mkdir(parents=True)
    inventory.to_csv(processed / "inventory.csv", index=False)

    assert "broken" not in image_paths_from_inventory(inventory, raw.parent)

    summary = run(root, "kaggle_alzheimer_4class", FuzzyHashConfig())
    for name in ("fuzzy_hashes.csv", "fuzzy_candidate_pairs.csv", "fuzzy_clusters.csv", "fuzzy_summary.json"):
        assert (processed / name).is_file()
    clusters = pd.read_csv(processed / "fuzzy_clusters.csv")
    assert len(clusters) == 16
    written = json.loads((processed / "fuzzy_summary.json").read_text())
    assert written["n_clusters"] == summary["n_clusters"] == 7  # 3 groups + 4 singletons
    pairs = pd.read_csv(processed / "fuzzy_candidate_pairs.csv")
    assert (pairs["n_signals_agreeing"] >= 2).all()
