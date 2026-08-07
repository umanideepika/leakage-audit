"""Shared figure style, per `figures/README.md` rule 5: "Consistent
typography and palette across all figures — set once in a shared style
module, not per-script." Every figure-generating module in this package
imports `apply_style()` and `savefig()` from here rather than setting its
own `rcParams` or writing its own file-output logic.

Colorblind-safe palette (Okabe-Ito), chosen because `figures/README.md`
rule 3 requires every figure to be "readable in greyscale and by readers
with colour-vision deficiency" — Okabe-Ito is the standard reference
palette for exactly that constraint.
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

# Stable role -> color assignments, reused across every figure so the same
# series always has the same color regardless of which script drew it.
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
    """Writes `fig{NN}-{slug}.pdf` (vector, for the manuscript) and
    `.png` (raster preview), per `figures/README.md`'s numbering and
    dual-format rules. Returns `(pdf_path, png_path)`.

    Does not call `fig.tight_layout()` itself: a figure with a `suptitle`
    needs `tight_layout(rect=...)` to leave room for it, and calling the
    plain, no-argument form here a second time after the caller already
    laid the figure out correctly would silently undo that. Callers lay
    out their own figure (`tight_layout()` or `tight_layout(rect=...)`)
    before calling this.
    """
    stem = f"fig{number:02d}-{slug}"
    pdf_path = figures_dir() / f"{stem}.pdf"
    png_path = figures_dir() / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return pdf_path, png_path
