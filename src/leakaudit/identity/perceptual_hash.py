"""Perceptual hashes: dHash (gradient-based) and pHash (DCT-based).

Hashes are packed MSB-first into a Python int, so Hamming distance is one XOR
and popcount, and hashes can be used as dict keys for LSH banding.

dHash tolerates brightness and contrast shifts; pHash tolerates smooth
intensity changes and mild noise. They fail in different ways, so agreement
between them is stronger evidence than either alone. The coarse scale
(8x8, 64 bits) feeds LSH candidate generation and the fine scale (16x16,
256 bits) confirms candidates with a tighter threshold.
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
    """Perceptual hash: low-frequency 2D-DCT coefficients thresholded at
    their median. The DC term (mean brightness) is left out of the median.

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
    """dHash and pHash at both scales for one image."""

    dhash_coarse: int  # hash_size=8  -> 64 bits
    dhash_fine: int  # hash_size=16 -> 256 bits
    phash_coarse: int  # hash_size=8  -> 64 bits
    phash_fine: int  # hash_size=16 -> 256 bits


COARSE_HASH_SIZE = 8  # 64 bits, for LSH candidate generation
FINE_HASH_SIZE = 16  # 256 bits, to confirm candidates


def compute_multiscale_hash(image: Image.Image) -> MultiScaleHash:
    """Compute all four hashes (2 algorithms x 2 scales) for one image."""
    return MultiScaleHash(
        dhash_coarse=compute_dhash(image, COARSE_HASH_SIZE),
        dhash_fine=compute_dhash(image, FINE_HASH_SIZE),
        phash_coarse=compute_phash(image, COARSE_HASH_SIZE),
        phash_fine=compute_phash(image, FINE_HASH_SIZE),
    )
