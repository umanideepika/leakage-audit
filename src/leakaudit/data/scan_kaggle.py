"""Inventory scanner for the Kaggle Alzheimer's 4-class corpus.

Structural mismatches between `config` and what's actually on disk (a missing
class folder, a file that isn't a `.jpg`) raise immediately — those mean the
config or the dataset layout itself is wrong, not that one record is bad.
Per-file content problems (an undecodable image) are recorded on the row
instead, so one bad file doesn't abort a 44,000-file scan; `validate.py`
decides what to do about them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

from leakaudit.data.hashing import dataset_digest, dhash_image, sha256_file
from leakaudit.data.schema import KAGGLE_INVENTORY_COLUMNS, stable_uid

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_AUG_RE = re.compile(r"^aug_\d+_(.+)$")
_NAMED_RE = re.compile(r"^(nondem|verymilddem|milddem|moderatedem)\d+$")
# "26.jpg", "26 (2).jpg" .. "32 (100).jpg": a base numeric filename plus, where
# a same-named file already existed, a browser/export-style " (N)" collision
# suffix. Confirmed by inspection (not assumed) to be 1,279 files with distinct
# content and zero hash overlap against any other file in the corpus — a real
# third source batch, not noise and not duplicates of anything already present.
_INDEXED_EXPORT_RE = re.compile(r"^\d+(?: \(\d+\))?$")

_IGNORED_FILES = {".DS_Store"}


@dataclass(frozen=True)
class KaggleScanConfig:
    dataset_name: str
    raw_dir: Path
    class_labels: tuple[str, ...]


def _is_resolvable_source(source: str) -> bool:
    return bool(_NAMED_RE.match(source.lower()) or _INDEXED_EXPORT_RE.match(source))


def _classify_filename(stem: str) -> tuple[str, str | None]:
    """Return (filename_kind, source_token). `filename_kind` is one of
    "uuid", "named", "indexed_export", "augmented_resolvable",
    "augmented_unresolvable", or "unrecognized" — the last is a hard signal
    something in the corpus doesn't match any known naming convention and
    needs a human look.
    """
    aug_match = _AUG_RE.match(stem)
    if aug_match:
        source = aug_match.group(1)
        kind = "augmented_resolvable" if _is_resolvable_source(source) else "augmented_unresolvable"
        return kind, source
    if _UUID_RE.match(stem):
        return "uuid", None
    if _INDEXED_EXPORT_RE.match(stem):
        return "indexed_export", None
    if _NAMED_RE.match(stem.lower()):
        return "named", None
    return "unrecognized", None


def _read_image_metadata(path: Path) -> tuple[bool, int | None, int | None, str | None, str | None]:
    """Return (decodable, width, height, mode, dhash256). Never raises — a
    corrupt file is a data-quality finding, not a scan-time crash.
    """
    try:
        with Image.open(path) as im:
            im.load()
            width, height, mode = im.width, im.height, im.mode
            dhash256 = dhash_image(im)
        return True, width, height, mode, dhash256
    except Exception:
        return False, None, None, None, None


def scan_kaggle(config: KaggleScanConfig) -> pd.DataFrame:
    """Walk `config.raw_dir`, one row per image file, columns per
    `KAGGLE_INVENTORY_COLUMNS`.
    """
    records: list[dict] = []
    file_hashes: list[tuple[str, str]] = []

    for class_label in config.class_labels:
        class_dir = config.raw_dir / class_label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"expected class folder missing: {class_dir}")

        for path in sorted(class_dir.iterdir()):
            if not path.is_file() or path.name in _IGNORED_FILES:
                continue
            if path.suffix.lower() != ".jpg":
                raise ValueError(f"unexpected non-jpg file in {class_dir}: {path.name}")

            relative_path = str(path.relative_to(config.raw_dir))
            sha256 = sha256_file(path)
            file_hashes.append((relative_path, sha256))

            decodable, width, height, mode, dhash256 = _read_image_metadata(path)
            filename_kind, source_token = _classify_filename(path.stem)

            records.append(
                {
                    "image_uid": stable_uid(config.dataset_name, relative_path),
                    "relative_path": relative_path,
                    "class_label": class_label,
                    "filename_kind": filename_kind,
                    "aug_source_token": source_token,
                    "decodable": decodable,
                    "sha256": sha256,
                    "dhash256": dhash256,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "file_size_bytes": path.stat().st_size,
                }
            )

    digest = dataset_digest(file_hashes)
    if not records:
        return pd.DataFrame(columns=KAGGLE_INVENTORY_COLUMNS)

    df = pd.DataFrame.from_records(records)
    df["dataset_digest"] = digest
    return df[list(KAGGLE_INVENTORY_COLUMNS)]
