"""Shared figure style and output helpers.

All figure modules use `apply_style()` and `savefig()` from here. Colors come
from the Okabe-Ito palette, which stays readable with colour-vision
deficiency.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from leakaudit.utils.paths import find_repo_root, resolve  # noqa: E402

# Okabe-Ito colorblind-safe palette.
COLORS = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
    "grey": "#8C8C8C",
}

# Fixed series colors so the same series looks the same in every figure.
MODEL_COLORS = {
    "logistic_regression": COLORS["blue"],
    "linear_svm": COLORS["orange"],
    "random_forest": COLORS["bluish_green"],
}
ARM_COLORS = {"leaky": COLORS["vermillion"], "clean": COLORS["blue"], "organic": COLORS["vermillion"]}
DETECTOR_COLORS = {
    "leakaudit_structural": COLORS["blue"],
    "structural (M2)": COLORS["blue"],
    "always_clean": COLORS["grey"],
    "always_leaky": COLORS["black"],
    "exact_duplicate_only": COLORS["orange"],
    "anomaly_threshold": COLORS["reddish_purple"],
    "anomaly-threshold (baseline)": COLORS["reddish_purple"],
}

_FIGURES_DIR = None


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "sans-serif",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "svg.fonttype": "none",
        }
    )


def figures_dir() -> Path:
    global _FIGURES_DIR
    if _FIGURES_DIR is None:
        _FIGURES_DIR = resolve("figures", find_repo_root())
        _FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return _FIGURES_DIR


def savefig(fig, number: int, slug: str) -> tuple[Path, Path]:
    """Write `figures/fig{NN}-{slug}.pdf` and `.png`; return both paths.

    Does not call `tight_layout()`, since figures with a `suptitle` need the
    caller's `tight_layout(rect=...)` to be preserved.
    """
    stem = f"fig{number:02d}-{slug}"
    pdf_path = figures_dir() / f"{stem}.pdf"
    png_path = figures_dir() / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return pdf_path, png_path
