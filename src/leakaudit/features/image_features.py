"""Raw, per-image, stateless feature extraction from Kaggle's JPEGs: basic
pixel-intensity statistics (mean, std, and three quartiles). These are
row-independent — computed from one image at a time, with no cross-row
statistics — so extraction itself carries no fit-scope leakage risk; that
risk enters only in a downstream fit step (e.g. `StandardScaler`) applied to
the extracted values.

These are honestly crude features. They are not claimed to have diagnostic
validity for Alzheimer's severity — the point of this module is to exercise
real feature construction end to end (decode image -> derive numeric
features -> feed a model), not to produce a clinically meaningful
classifier. See `models/` for the same caveat applied to what the resulting
model can and can't claim.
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
