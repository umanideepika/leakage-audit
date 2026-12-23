"""Dataset-agnostic file and content hashing."""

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
    """Perceptual difference hash of an opened image, as a hex string.

    Uses `imagehash` rather than a custom implementation, since dhash has edge
    cases (resize filter, grayscale conversion order) it already handles.
    """
    return str(imagehash.dhash(image, hash_size=hash_size))


def dataset_digest(file_hashes: list[tuple[str, str]]) -> str:
    """SHA-256 over the sorted "relative_path:sha256" lines of all files.

    Changes if any file is added, removed, renamed, or modified. Stored as
    `dataset_digest` in every inventory table and used as the checksum in
    `data/MANIFEST.md`.
    """
    lines = sorted(f"{rel}:{h}" for rel, h in file_hashes)
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()
