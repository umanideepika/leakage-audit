"""Locality-sensitive hashing (banding) for candidate generation.

Comparing every pair of images directly is O(n^2) — at 44,000+ images that's
~2 billion pairs, which is not viable. Banding makes candidate generation
roughly linear: split each fixed-width hash into `n_bands` equal chunks;
any two images sharing an *exact* chunk value in the same band position are
emitted as a candidate pair. Near-duplicates (small total Hamming distance)
are very likely to share at least one exact band by the pigeonhole
principle, so this has high recall for near-duplicates while only ever
comparing images within the same bucket, not the whole dataset.

This intentionally only proposes *candidates* — it is a recall-oriented
filter. Precision is enforced afterwards in `phash_matcher.py` by computing
exact Hamming distance (on the fine-scale hash) only within this much
smaller candidate set.

Ported from the sister prototype repo (alzheimers-leakage-audit, M1 step 1);
the only behavioural change is that the skipped-bucket count is returned.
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
    """Return ``(candidates, n_skipped_buckets)``: candidate (id_a, id_b)
    pairs, a < b lexically, whose hashes share at least one exact band, plus
    how many oversized buckets were skipped (so callers can record it in a
    run summary rather than relying on a transient warning alone).

    Parameters
    ----------
    hashes: mapping of image_id -> hash (as produced by `hashes.py`), all of
        the SAME `total_bits` width (e.g. all coarse 64-bit hashes, or all
        fine 256-bit hashes — never mix widths in one call).
    n_bands: number of equal-width chunks each hash is split into. More bands
        -> smaller chunks -> larger buckets -> higher recall but more
        candidate pairs to confirm later. `total_bits` must be divisible by
        `n_bands`.
    max_bucket_size: buckets larger than this are skipped (logged, not
        silently ignored) rather than emitting O(bucket^2) pairs — this
        guards against degenerate inputs (e.g. many near-blank images that
        are genuinely all near-identical, such as all-black MRI corner
        slices) blowing up runtime.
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
            "were skipped entirely (not sampled) — these are likely near-blank or otherwise "
            "degenerate images with too little content to hash distinctively. Inspect the "
            "inventory for images with unusually uniform pixel content if this count is large.",
            stacklevel=2,
        )

    return candidates, skipped_buckets
