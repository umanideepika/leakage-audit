"""Figures 13-14: organic leakage validation (experiment 005).

Reads the CSVs in `outputs/005-organic-leakage-validation/metrics/`; nothing
is re-run.

- Figure 13: detection and false positive rates of the structural detector
  and the anomaly-threshold baseline on the Yagis et al. 2021 case, with no
  synthetic injection.
- Figure 14: organic Δ estimates next to the injected estimate at severity
  1.0 on the same dataset, D_ref and seeds. The organic results are kept
  separate from the injected-leakage experiments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from leakaudit.reporting.style import COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_DELTA_NAMES = ["delta_inf", "delta_deg", "delta_tot"]
_DELTA_LABELS = ["Δ_inf", "Δ_deg", "Δ_tot"]


def generate_fig13(root) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    df = pd.read_csv(resolve("outputs/005-organic-leakage-validation/metrics/detector_outputs.csv", root))

    x = np.arange(len(df))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, df["detection_rate"], width, label="Detection rate", color=COLORS["blue"])
    ax.bar(x + width / 2, df["false_positive_rate"], width, label="False positive rate", color=COLORS["vermillion"])

    labels = [
        f"{row['detector'].replace(' (M2)', '')}\n({'held-out threshold' if row['sec73_compliant'] else 'threshold not held out'})" for _, row in df.iterrows()
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate (20 seeds, literal random/grouped split)")
    ax.set_title("005: detector outputs on the organic (Yagis et al. 2021) case")
    ax.legend()
    fig.tight_layout()
    savefig(fig, 13, "organic-detector-comparison")
    print(df.to_string(index=False))


def generate_fig14(root) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    organic = pd.read_csv(resolve("outputs/005-organic-leakage-validation/metrics/organic_quantification.csv", root)).iloc[0]
    injected = pd.read_csv(
        resolve("outputs/005-organic-leakage-validation/metrics/injected_reference_quantification.csv", root)
    ).iloc[0]

    x = np.arange(len(_DELTA_NAMES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for offset, row, label, color in [
        (-width / 2, organic, "organic (random/grouped split)", COLORS["vermillion"]),
        (width / 2, injected, "injected, severity=1.0 (reference only)", COLORS["grey"]),
    ]:
        points = [row[f"{d}_point"] for d in _DELTA_NAMES]
        errs = [max(row[f"{d}_point"] - row[f"{d}_ci_low"], row[f"{d}_ci_high"] - row[f"{d}_point"]) for d in _DELTA_NAMES]
        ax.bar(x + offset, points, width, yerr=errs, capsize=3, label=label, color=color)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(_DELTA_LABELS)
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title("005: organic vs. injected Δ estimates\n(only the organic bars measure organic leakage)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, 14, "organic-vs-injected-delta")
    print("organic:", {d: organic[f"{d}_point"] for d in _DELTA_NAMES})
    print("injected:", {d: injected[f"{d}_point"] for d in _DELTA_NAMES})


if __name__ == "__main__":
    _root = find_repo_root()
    generate_fig13(_root)
    generate_fig14(_root)
