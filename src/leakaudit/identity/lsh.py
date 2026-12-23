"""Locality-sensitive hashing (banding) for near-duplicate candidate pairs.

All-pairs comparison of 44,000+ images is about 2 billion pairs. Instead,
each hash is split into `n_bands` chunks and images that share an exact chunk
in the same position become candidates. By the pigeonhole principle,
near-duplicates (small Hamming distance) almost always share at least one
band. This step favors recall; candidates are confirmed afterwards with the
exact Hamming distance on the fine-scale hash.
"""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict
from itertools import combinations

logger = logging.getLogger("leakaudit.identity.lsh")


def _band_value(hash_int: int, band_index: int, band_width: int, total_bits: int) -> int:
    shift = total_bits - (band_index + 1) * band_width
    mask = (1 << band_width) - 1
    return (hash_int >> shift) & mask


def generate_candidate_pairs(
    hashes: dict[str, int],
    total_bits: int,
    n_bands: int = 4,
    max_bucket_size: int = 500,
) -> tuple[set[tuple[str, str]], int]:
    """Return ``(candidates, n_skipped_buckets)``.

    `candidates` holds (id_a, id_b) pairs, a < b, that share at least one
    exact band. `n_skipped_buckets` is returned so callers can record it.

    Parameters
    ----------
    hashes: image_id -> hash; all hashes must have the same `total_bits` width.
    n_bands: chunks per hash. More bands give higher recall and more
        candidates. `total_bits` must be divisible by `n_bands`.
    max_bucket_size: larger buckets are skipped with a warning instead of
        emitting O(bucket^2) pairs. This guards against many near-blank
        images (such as empty MRI slices) hashing to the same bucket.
    """
    if total_bits % n_bands != 0:
        raise ValueError(f"total_bits ({total_bits}) must be divisible by n_bands ({n_bands}).")
    band_width = total_bits // n_bands

    candidates: set[tuple[str, str]] = set()
    skipped_buckets = 0

    for band_index in range(n_bands):
        buckets: dict[int, list[str]] = defaultdict(list)
        for image_id, h in hashes.items():
            buckets[_band_value(h, band_index, band_width, total_bits)].append(image_id)

        for members in buckets.values():
            if len(members) < 2:
                continue
            if len(members) > max_bucket_size:
                skipped_buckets += 1
                continue
            for a, b in combinations(sorted(members), 2):
                candidates.add((a, b))

    if skipped_buckets:
        warnings.warn(
            f"{skipped_buckets} LSH bucket(s) exceeded max_bucket_size={max_bucket_size} and "
            "were skipped entirely (not sampled). These are likely near-blank or otherwise "
            "degenerate images with too little content to hash distinctively. Inspect the "
            "inventory for images with unusually uniform pixel content if this count is large.",
            stacklevel=2,
        )

    return candidates, skipped_buckets
