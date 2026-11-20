"""Extracts a fixed number of 2D slices from each subject's 3D MRI volume
and writes them as 8-bit grayscale PNGs, so they can be fed to M5's own
`features.image_features.extract_pixel_features` (a Kaggle-built, file-path
based function) unmodified rather than duplicating its pixel-statistic logic
for an in-memory array.

**Slicing axis.** OASIS-1's raw acquisitions are (256, 256, 128) volumes with
voxel size (1, 1, 1.25) mm (`analyze_format.py`). Slicing along the
128-element axis (fixing that index, varying the other two) produces
sagittal cross-sections — confirmed visually during development (see the
reproduction's README) to show clear, non-degenerate brain anatomy, not
scrambled data. Nothing in Yagis et al. 2021 specifies which anatomical
plane they sliced along; sagittal was chosen because it is the axis this
volume's shorter, coarser dimension (1.25 mm spacing vs. 1 mm in-plane)
naturally indexes, keeping each extracted slice a native, non-interpolated
plane of the acquired volume.

**Slice range and count.** A fixed, evenly-spaced set of `N_SLICES`
positions within `SLICE_RANGE` (chosen by inspecting per-slice mean
intensity to exclude near-empty background at both extremes — see the
reproduction's README for the profile) is used for every subject, keeping
subject-to-subject slice *count* identical (methodology-relevant: an
unbalanced slice count per group would confound the severity of the L3
group-crossing injection with sheer group-size variation).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from leakaudit.reproductions.yagis2021.analyze_format import AnalyzeVolume

SLICE_RANGE = (32, 96)  # empirically confirmed to contain brain tissue, not background, at both ends
N_SLICES = 8
_INTENSITY_CLIP_PERCENTILES = (1.0, 99.0)  # robust to a handful of extreme voxels, unlike a bare min/max stretch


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
    """Writes one PNG per slice index to `out_dir / f"{stem}_slice{idx}.png"`.
    Returns a list of `{"slice_index": int, "path": Path}` in the order
    written. Idempotent: re-running overwrites the same filenames rather
    than accumulating duplicates.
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
