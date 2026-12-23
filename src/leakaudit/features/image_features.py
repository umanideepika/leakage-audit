"""Per-image pixel-intensity features (mean, std, quartiles) from Kaggle JPEGs.

Each image is processed independently, so extraction has no fit-scope
leakage risk; that risk only enters at a downstream fit step such as
`StandardScaler`. The features are crude and make no claim of diagnostic
validity. They exist to exercise the pipeline end to end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

PIXEL_FEATURE_COLUMNS = ("pixel_mean", "pixel_std", "pixel_p25", "pixel_p50", "pixel_p75")


def extract_pixel_features(path: Path) -> dict:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float64)
    p25, p50, p75 = np.percentile(arr, [25, 50, 75])
    return {
        "pixel_mean": float(arr.mean()),
        "pixel_std": float(arr.std()),
        "pixel_p25": float(p25),
        "pixel_p50": float(p50),
        "pixel_p75": float(p75),
    }
