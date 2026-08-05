"""Pure, dataset-agnostic file and content hashing. No knowledge of any
particular dataset's directory layout lives here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import imagehash
from PIL import Image

_CHUNK_SIZE = 1024 * 1024
DHASH_SIZE = 16  # hash_size=16 -> a 256-bit dhash (16x16 gradient comparisons)


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes, streamed to bound memory use."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_image(image: Image.Image, hash_size: int = DHASH_SIZE) -> str:
    """Perceptual difference-hash of an already-opened image, as a hex string.

    Uses the `imagehash` library rather than a hand-rolled implementation:
    dhash is a well-studied algorithm with known edge cases (resize filter,
    grayscale conversion order), and a mature, widely used implementation is
    more trustworthy here than a bespoke one write-once for this project.
    """
    return str(imagehash.dhash(image, hash_size=hash_size))


def dataset_digest(file_hashes: list[tuple[str, str]]) -> str:
    """A single content digest for a dataset: SHA-256 over the sorted list of
    "relative_path:sha256" lines for every file contributing to it. Changes if
    any file's content, name, or presence changes anywhere in the dataset —
    this is the `dataset_digest` stamped onto every inventory table, and it
    doubles as the `Checksum (sha256)` field for `data/MANIFEST.md`.
    """
    lines = sorted(f"{rel}:{h}" for rel, h in file_hashes)
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
