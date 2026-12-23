"""Figures for the organic leakage validation. Rendered headless (Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_organic_vs_injected_delta(organic_report, injected_report, out_path: Path) -> None:
    """Bar chart of organic vs. injected (severity 1.0) estimates per Δ.

    Only the organic bars (plain random vs. grouped split) count as evidence
    for the organic case. The injected bars are a reference showing how well
    the two split mechanisms agree.
    """
    names = ["delta_inf", "delta_deg", "delta_tot"]
    labels = ["Δ_inf", "Δ_deg", "Δ_tot"]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    for offset, report, label, color in [
        (-width / 2, organic_report, "organic (random/grouped split)", "#C44E52"),
        (width / 2, injected_report, "injected, severity=1.0 (reference only)", "#8C8C8C"),
    ]:
        points, errs = [], []
        for name in names:
            if report is None:
                points.append(np.nan)
                errs.append(0.0)
                continue
            ci = getattr(report, name)
            points.append(ci.point_estimate)
            errs.append(max(ci.point_estimate - ci.lower, ci.upper - ci.point_estimate))
        ax.bar(x + offset, points, width, yerr=errs, capsize=3, label=label, color=color)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title(
        "Organic vs. injected Δ estimates, same dataset/D_ref/seeds\n"
        "(only the organic bars measure organic leakage)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_detector_comparison(detector_rows: list, out_path: Path) -> None:
    """`detector_rows`: [{"detector": str, "detection_rate": float,
    "false_positive_rate": float, "sec73_compliant": bool}, ...].
    """
    detectors = [row["detector"] for row in detector_rows]
    detection = [row["detection_rate"] for row in detector_rows]
    fpr = [row["false_positive_rate"] for row in detector_rows]
    x = np.arange(len(detectors))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width / 2, detection, width, label="Detection rate", color="#4C72B0")
    ax.bar(x + width / 2, fpr, width, label="False positive rate", color="#DD8452")

    labels = [
        f"{row['detector'].replace(' (M2)', '')}\n({'held-out threshold' if row['sec73_compliant'] else 'threshold not held out'})" for row in detector_rows
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Detector outputs on the organic (Yagis et al. 2021) leakage case")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
