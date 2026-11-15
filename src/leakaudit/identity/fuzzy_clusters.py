"""Fuzzy (threshold-based) near-duplicate clustering from perceptual hashes.

This is the identity signal the existing Kaggle registry does not have.
`leakaudit.data.duplicates` clusters on *exact* equality of a 256-bit dHash,
which only catches pixel-identical re-encodes (8.1% of the Kaggle corpus).
This module instead groups images whose hashes are *close*, which also
catches adjacent slices and augmented copies of the same source image:

    image_uid -> path
      -> compute_hashes()         dHash + pHash at coarse (64-bit) and fine (256-bit) scale
      -> find_candidate_pairs()   LSH banding on the coarse hashes (recall),
                                  Hamming distance on all four hashes (precision)
      -> cluster_near_duplicates() connected components, Louvain refinement of
                                  oversized components, per-cluster edge density

Pure computation, no file I/O: `build_fuzzy_clusters.py` is the CLI that
reads an M0 inventory and writes outputs.

Why all four signals must agree by default (`min_agreeing_signals=4`): with
an OR rule, coincidental coarse-hash matches between different images that
share the same overall brain geometry are rare per pair but common across
tens of thousands of images. Connected components then chains them
transitively into one giant cluster. On a 300-group synthetic benchmark, the
OR rule merged everything into a single component; the strict AND rule with
the default thresholds below kept the largest cluster at the true maximum
group size (5), with ~62% of groups recovering at least one pair and ~2% of
non-singleton clusters impure. Those thresholds were calibrated on smooth
synthetic images and MUST be re-validated against ground truth on real data
(see `validate_identity.py`) before any result built on them is reported.

A fuzzy cluster is a *content* identity (same source image or adjacent
slice), not a patient identity. It must not be labelled `subject` in the
registry.

Ported from the sister prototype repo (alzheimers-leakage-audit, M1 step 1).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import networkx as nx
import pandas as pd
from PIL import Image, UnidentifiedImageError

from leakaudit.identity.lsh import generate_candidate_pairs
from leakaudit.identity.perceptual_hash import (
    COARSE_HASH_SIZE,
    FINE_HASH_SIZE,
    compute_multiscale_hash,
    hamming_distance,
)

logger = logging.getLogger("leakaudit.identity.fuzzy_clusters")

COARSE_BITS = COARSE_HASH_SIZE * COARSE_HASH_SIZE  # 64
FINE_BITS = FINE_HASH_SIZE * FINE_HASH_SIZE  # 256

HASH_COLUMNS = ("dhash_coarse", "dhash_fine", "phash_coarse", "phash_fine")
PAIR_COLUMNS = (
    "image_uid_a",
    "image_uid_b",
    "dhash_coarse_distance",
    "phash_coarse_distance",
    "dhash_fine_distance",
    "phash_fine_distance",
    "n_signals_agreeing",
    "passes_confirmation",
)
CLUSTER_COLUMNS = (
    "image_uid",
    "fuzzy_cluster_id",
    "cluster_size",
    "cluster_n_confirmed_edges",
    "cluster_edge_density",
)


@dataclass
class FuzzyHashConfig:
    """Tunable knobs. Defaults are the strict, chaining-resistant setting
    described in the module docstring."""

    # LSH candidate generation on the 64-bit coarse hashes (recall-oriented).
    n_bands: int = 4  # 64 / 4 = 16-bit bands
    max_bucket_size: int = 500

    # Confirmation thresholds (Hamming distance, inclusive).
    max_dhash_coarse_distance: int = 2  # of 64 bits
    max_phash_coarse_distance: int = 10  # of 64 bits
    max_dhash_fine_distance: int = 14  # of 256 bits
    max_phash_fine_distance: int = 55  # of 256 bits
    min_agreeing_signals: int = 4  # 4 = strict AND

    # Components larger than this are implausible as one source image /
    # scan session: they trigger Louvain refinement and, if still too large
    # afterwards, a warning. None disables both.
    max_expected_cluster_size: int | None = 20
    refine_large_components: bool = True
    louvain_resolution: float = 1.0  # higher -> more, smaller communities
    louvain_seed: int = 42  # Louvain is stochastic; fixed for reproducibility

    n_workers: int = 1

    def __post_init__(self) -> None:
        if not 1 <= self.min_agreeing_signals <= 4:
            raise ValueError(f"min_agreeing_signals must be in 1..4, got {self.min_agreeing_signals}")


@dataclass
class FuzzyClusterResult:
    hashes: pd.DataFrame
    candidate_pairs: pd.DataFrame
    clusters: pd.DataFrame
    summary: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------


def _hash_one_image(item: tuple[str, str]) -> dict | None:
    """None (not an exception) for an unreadable file, so one corrupt image
    cannot abort a run over tens of thousands of files."""
    image_uid, path = item
    try:
        with Image.open(path) as img:
            mh = compute_multiscale_hash(img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Could not hash %s (%s): %s", image_uid, path, exc)
        return None
    return {
        "image_uid": image_uid,
        "dhash_coarse": mh.dhash_coarse,
        "dhash_fine": mh.dhash_fine,
        "phash_coarse": mh.phash_coarse,
        "phash_fine": mh.phash_fine,
    }


def compute_hashes(image_paths: dict[str, str], n_workers: int = 1) -> pd.DataFrame:
    """All four hashes per image, stored as zero-padded hex strings (a 256-bit
    int has no native columnar dtype). Unreadable uids are listed in
    ``df.attrs["unreadable_image_uids"]``."""
    items = list(image_paths.items())
    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            rows = list(executor.map(_hash_one_image, items, chunksize=256))
    else:
        rows = [_hash_one_image(item) for item in items]

    unreadable = [items[i][0] for i, r in enumerate(rows) if r is None]
    df = pd.DataFrame([r for r in rows if r is not None], columns=["image_uid", *HASH_COLUMNS])
    for col in HASH_COLUMNS:
        bits = COARSE_BITS if col.endswith("coarse") else FINE_BITS
        df[col] = df[col].map(lambda v, w=bits // 4: format(int(v), f"0{w}x"))
    df.attrs["unreadable_image_uids"] = unreadable
    return df


# --------------------------------------------------------------------------
# Candidate generation + confirmation
# --------------------------------------------------------------------------


def find_candidate_pairs(hash_df: pd.DataFrame, config: FuzzyHashConfig) -> pd.DataFrame:
    """LSH candidates from both coarse hashes, then Hamming distance on all
    four. Returns every LSH candidate (not only confirmed ones) so thresholds
    can be re-tuned later without re-hashing. ``attrs["n_skipped_buckets"]``
    records oversized LSH buckets that were skipped."""
    if hash_df.empty:
        out = pd.DataFrame(columns=list(PAIR_COLUMNS))
        out.attrs["n_skipped_buckets"] = 0
        return out

    ints = {col: dict(zip(hash_df["image_uid"], (int(h, 16) for h in hash_df[col]))) for col in HASH_COLUMNS}

    cand_d, skipped_d = generate_candidate_pairs(
        ints["dhash_coarse"], COARSE_BITS, n_bands=config.n_bands, max_bucket_size=config.max_bucket_size
    )
    cand_p, skipped_p = generate_candidate_pairs(
        ints["phash_coarse"], COARSE_BITS, n_bands=config.n_bands, max_bucket_size=config.max_bucket_size
    )
    candidates = sorted(cand_d | cand_p)

    # Column-wise accumulation: at ~10^7 candidates, one dict per row costs
    # several GB; parallel lists do not.
    cols: dict[str, list] = {c: [] for c in PAIR_COLUMNS}
    thresholds = (
        config.max_dhash_coarse_distance,
        config.max_phash_coarse_distance,
        config.max_dhash_fine_distance,
        config.max_phash_fine_distance,
    )
    dc_map, pc_map = ints["dhash_coarse"], ints["phash_coarse"]
    df_map, pf_map = ints["dhash_fine"], ints["phash_fine"]
    for a, b in candidates:
        distances = (
            hamming_distance(dc_map[a], dc_map[b]),
            hamming_distance(pc_map[a], pc_map[b]),
            hamming_distance(df_map[a], df_map[b]),
            hamming_distance(pf_map[a], pf_map[b]),
        )
        n_agree = sum(d <= t for d, t in zip(distances, thresholds))
        cols["image_uid_a"].append(a)
        cols["image_uid_b"].append(b)
        cols["dhash_coarse_distance"].append(distances[0])
        cols["phash_coarse_distance"].append(distances[1])
        cols["dhash_fine_distance"].append(distances[2])
        cols["phash_fine_distance"].append(distances[3])
        cols["n_signals_agreeing"].append(n_agree)
        cols["passes_confirmation"].append(n_agree >= config.min_agreeing_signals)

    out = pd.DataFrame(cols, columns=list(PAIR_COLUMNS))
    out.attrs["n_skipped_buckets"] = skipped_d + skipped_p
    return out


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------


def _refine_component(subgraph: nx.Graph, resolution: float, seed: int) -> list[set]:
    """Louvain on one oversized component; splits components held together by
    a few bridge edges. Returns the component whole if Louvain finds no split."""
    if subgraph.number_of_edges() == 0:
        return [set(subgraph.nodes())]
    return [set(c) for c in nx.community.louvain_communities(subgraph, resolution=resolution, seed=seed)]


def cluster_near_duplicates(
    pairs_df: pd.DataFrame, all_image_uids: list[str], config: FuzzyHashConfig | None = None
) -> pd.DataFrame:
    """Connected components over confirmed edges, Louvain-refining any
    component above `max_expected_cluster_size`. Every uid gets a cluster
    (singletons included). `cluster_edge_density` = confirmed edges / C(n, 2):
    a large, sparse cluster is much weaker evidence than a small, dense one.
    ``attrs["n_components_refined"]`` counts components Louvain split.

    Cluster ids are assigned in a deterministic order (largest first, ties by
    smallest member uid) so reruns produce identical ids.
    """
    config = config or FuzzyHashConfig()
    graph = nx.Graph()
    graph.add_nodes_from(all_image_uids)
    if len(pairs_df):
        confirmed = pairs_df[pairs_df["passes_confirmation"].astype(bool)]
        graph.add_edges_from(zip(confirmed["image_uid_a"], confirmed["image_uid_b"]))

    components: list[set] = []
    n_refined = 0
    for component in nx.connected_components(graph):
        oversized = (
            config.refine_large_components
            and config.max_expected_cluster_size is not None
            and len(component) > config.max_expected_cluster_size
        )
        if oversized:
            refined = _refine_component(graph.subgraph(component), config.louvain_resolution, config.louvain_seed)
            if len(refined) > 1:
                n_refined += 1
                components.extend(refined)
                continue
        components.append(set(component))

    components.sort(key=lambda c: (-len(c), min(c)))

    rows: dict[str, list] = {c: [] for c in CLUSTER_COLUMNS}
    for cluster_id, component in enumerate(components):
        size = len(component)
        n_edges = graph.subgraph(component).number_of_edges()
        n_possible = size * (size - 1) // 2
        density = round(n_edges / n_possible, 4) if n_possible else 1.0
        for uid in sorted(component):
            rows["image_uid"].append(uid)
            rows["fuzzy_cluster_id"].append(f"fuzzy-{cluster_id:06d}")
            rows["cluster_size"].append(size)
            rows["cluster_n_confirmed_edges"].append(n_edges)
            rows["cluster_edge_density"].append(density)

    result = pd.DataFrame(rows, columns=list(CLUSTER_COLUMNS))
    result.attrs["n_components_refined"] = n_refined
    return result


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


def build_fuzzy_clusters(image_paths: dict[str, str], config: FuzzyHashConfig | None = None) -> FuzzyClusterResult:
    """Hash -> candidate pairs -> clusters, plus a summary dict suitable for
    writing next to the outputs (config, counts, skipped buckets, warnings)."""
    config = config or FuzzyHashConfig()
    if not image_paths:
        raise ValueError("No images supplied to build_fuzzy_clusters.")
    warn_log: list[str] = []

    hash_df = compute_hashes(image_paths, n_workers=config.n_workers)
    unreadable = hash_df.attrs.get("unreadable_image_uids", [])
    if unreadable:
        warn_log.append(f"{len(unreadable)} image(s) could not be opened and were excluded.")

    pairs_df = find_candidate_pairs(hash_df, config)
    n_skipped = pairs_df.attrs.get("n_skipped_buckets", 0)
    if n_skipped:
        warn_log.append(
            f"{n_skipped} LSH bucket(s) exceeded max_bucket_size={config.max_bucket_size} and were skipped; "
            "pairs inside them were never compared (recall loss on degenerate, near-uniform images)."
        )

    clusters_df = cluster_near_duplicates(pairs_df, hash_df["image_uid"].tolist(), config)
    per_cluster = clusters_df.drop_duplicates("fuzzy_cluster_id")
    sizes = per_cluster["cluster_size"]
    largest = int(sizes.max()) if len(sizes) else 0

    if config.max_expected_cluster_size is not None and largest > config.max_expected_cluster_size:
        n_over = int((sizes > config.max_expected_cluster_size).sum())
        warn_log.append(
            f"{n_over} cluster(s) exceed max_expected_cluster_size={config.max_expected_cluster_size} "
            f"(largest {largest}) after Louvain refinement. Inspect their class mix and edge density "
            "before treating them as single source images (they may be augmentation families)."
        )
    for message in warn_log:
        logger.warning(message)

    n_confirmed = int(pairs_df["passes_confirmation"].sum()) if len(pairs_df) else 0
    summary = {
        "config": asdict(config),
        "n_images_input": len(image_paths),
        "n_images_hashed": len(hash_df),
        "n_images_unreadable": len(unreadable),
        "n_candidate_pairs": len(pairs_df),
        "n_confirmed_edges": n_confirmed,
        "n_skipped_lsh_buckets": int(n_skipped),
        "n_components_refined": int(clusters_df.attrs.get("n_components_refined", 0)),
        "n_clusters": int(len(per_cluster)),
        "n_singleton_clusters": int((sizes == 1).sum()),
        "n_images_in_nonsingleton_clusters": int(sizes[sizes > 1].sum()),
        "largest_cluster_size": largest,
        "top_10_cluster_sizes": [int(s) for s in sizes.sort_values(ascending=False).head(10)],
    }
    return FuzzyClusterResult(hash_df, pairs_df, clusters_df, summary, warn_log)
