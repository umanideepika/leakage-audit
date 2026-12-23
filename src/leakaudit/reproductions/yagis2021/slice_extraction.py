"""Extract fixed 2D slices from each subject's 3D MRI volume as 8-bit PNGs.

Writing PNGs lets the slices go through
`features.image_features.extract_pixel_features`, which takes file paths.

Slicing axis: OASIS-1 raw acquisitions are (256, 256, 128) volumes with
voxel size (1, 1, 1.25) mm. Slicing along the 128-voxel axis gives sagittal
sections that are native planes of the acquisition (no interpolation). Yagis
et al. 2021 do not state which plane they used.

Slice range: `N_SLICES` evenly spaced positions within `SLICE_RANGE`, which
was chosen from the per-slice mean intensity profile to skip empty
background. Every subject gets the same number of slices, so group size does
not vary and cannot confound L3 injection severity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from leakaudit.reproductions.yagis2021.analyze_format import AnalyzeVolume

SLICE_RANGE = (32, 96)  # both ends contain brain tissue
N_SLICES = 8
_INTENSITY_CLIP_PERCENTILES = (1.0, 99.0)  # ignores a few extreme voxels


def slice_indices(depth: int = SLICE_RANGE[1], slice_range: tuple = SLICE_RANGE, n_slices: int = N_SLICES) -> list[int]:
    lo, hi = slice_range
    if hi > depth:
        raise ValueError(f"SLICE_RANGE upper bound {hi} exceeds volume depth {depth}")
    positions = np.linspace(lo, hi - 1, n_slices)
    return sorted({int(round(p)) for p in positions})


def _normalize_to_uint8(slice_2d: np.ndarray) -> np.ndarray:
    arr = slice_2d.astype(np.float64)
    lo, hi = np.percentile(arr, _INTENSITY_CLIP_PERCENTILES)
    span = max(hi - lo, 1e-6)
    scaled = np.clip((arr - lo) / span, 0.0, 1.0) * 255.0
    return scaled.astype(np.uint8)


def extract_and_write_slices(volume: AnalyzeVolume, out_dir: Path, stem: str,
                             slice_range: tuple = SLICE_RANGE, n_slices: int = N_SLICES) -> list[dict]:
    """Write one PNG per slice to `out_dir / f"{stem}_slice{idx:03d}.png"`.

    Returns `[{"slice_index": int, "path": Path}, ...]` in write order.
    Re-running overwrites the same files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    depth = volume.data.shape[2]
    rows = []
    for idx in slice_indices(depth, slice_range, n_slices):
        slice_2d = volume.data[:, :, idx]
        png = _normalize_to_uint8(slice_2d)
        path = out_dir / f"{stem}_slice{idx:03d}.png"
        Image.fromarray(png).save(path)
        rows.append({"slice_index": idx, "path": path})
    return rows
