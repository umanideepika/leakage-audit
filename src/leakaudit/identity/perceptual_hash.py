"""Perceptual hash primitives: dHash (gradient-based) and pHash (DCT-based),
each computable at an arbitrary hash size ("scale").

Both hashes are returned as a single Python int with the bits packed MSB
first — this makes Hamming distance a single `bin(a ^ b).count("1")` call
and makes hashes trivially hashable/groupable (needed by the LSH banding in
`lsh.py`), rather than carrying numpy bool arrays around everywhere.

Why both dHash and pHash, and why more than one scale of each:

- dHash (gradient sign between adjacent pixels) is fast and robust to
  brightness/contrast shifts, but can be fooled by images that are
  genuinely different but share the same coarse gradient structure.
- pHash (low-frequency DCT coefficients) is robust to smooth intensity
  transforms and mild noise, and tends to fail differently than dHash, so
  agreement between the two is a stronger signal than either alone.
- A coarse scale (hash_size=8, 64 bits) is cheap and used for candidate
  *generation* (high recall, tolerant threshold) via LSH banding; a finer
  scale (hash_size=16, 256 bits) is used to *confirm* candidates (tighter
  threshold, more bits to disagree on, so false positives from the coarse
  pass get filtered out here).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.fftpack import dct


def _bits_to_int(bits: np.ndarray) -> int:
    """Pack a boolean array (any shape) into a single Python int, MSB first."""
    flat = bits.flatten().astype(np.uint8)
    out = 0
    for bit in flat:
        out = (out << 1) | int(bit)
    return out


def hamming_distance(a: int, b: int) -> int:
    """Number of differing bits between two hashes of the same bit-length."""
    return bin(a ^ b).count("1")


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Difference hash: sign of the horizontal gradient between adjacent pixels.

    Produces exactly `hash_size * hash_size` bits.
    """
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return _bits_to_int(diff)


def compute_phash(image: Image.Image, hash_size: int = 8, high_freq_factor: int = 4) -> int:
    """Perceptual hash: threshold the low-frequency 2D-DCT coefficients against
    their median, excluding the DC term (which just encodes average
    brightness and would otherwise dominate/bias the median).

    Produces exactly `hash_size * hash_size` bits.
    """
    working_size = hash_size * high_freq_factor
    gray = image.convert("L").resize((working_size, working_size), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)

    dct_rows = dct(pixels, axis=0)
    dct_full = dct(dct_rows, axis=1)
    low_freq = dct_full[:hash_size, :hash_size]

    flat = low_freq.flatten()
    median = np.median(flat[1:])  # exclude the DC term at index 0
    bits = low_freq > median
    return _bits_to_int(bits)


@dataclass(frozen=True)
class MultiScaleHash:
    """All hashes computed for one image — the unit both `lsh.py` and
    `phash_matcher.py` operate on."""

    dhash_coarse: int  # hash_size=8  -> 64 bits
    dhash_fine: int  # hash_size=16 -> 256 bits
    phash_coarse: int  # hash_size=8  -> 64 bits
    phash_fine: int  # hash_size=16 -> 256 bits


COARSE_HASH_SIZE = 8  # 64 bits — used for cheap candidate generation (LSH banding)
FINE_HASH_SIZE = 16  # 256 bits — used to confirm/reject coarse candidates


def compute_multiscale_hash(image: Image.Image) -> MultiScaleHash:
    """Compute all four hashes (2 algorithms x 2 scales) for one image."""
    return MultiScaleHash(
        dhash_coarse=compute_dhash(image, COARSE_HASH_SIZE),
        dhash_fine=compute_dhash(image, FINE_HASH_SIZE),
        phash_coarse=compute_phash(image, COARSE_HASH_SIZE),
        phash_fine=compute_phash(image, FINE_HASH_SIZE),
    )
