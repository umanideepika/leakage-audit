"""Fig. 4 — detector comparison (LeakAudit structural vs. trivial/heuristic
baselines), both datasets. Fig. 5 — Kaggle L2 severity-sensitivity sweep,
LeakAudit structural vs. exact-duplicate-only.

Reads only `outputs/baseline-comparison/metrics/{baseline_comparison,
kaggle_l2_severity_sweep}.csv` — the baselines milestone's own committed,
already-verified real-data comparison. No detector is re-run here.

**Fig. 4 question answered:** is LeakAudit's structural detector better
than the floor a trivial or simple heuristic baseline sets, on both
datasets? Methodology §7.2: "a detection rate reported without a baseline
is not a result." **Where it belongs:** Results / Detection section,
directly presenting the baseline milestone's headline comparison.

**Fig. 5 question answered:** Fig. 4's two endpoint controls
(fully-random vs. fully-grouped split) show LeakAudit's structural
detector *tied* with the much simpler exact-duplicate-only heuristic on
Kaggle (both 1.00/0.00) — is that a real tie, or an artifact of how blunt
a fully-random split is on a 44,000-record corpus? Fig. 5 answers this
directly: swept to realistic, low severities, the heuristic misses 90% of
single-group violations the real detector always catches. **Where it
belongs:** Results / Detection section, immediately after Fig. 4 — the two
figures must appear together, since Fig. 5 is what prevents Fig. 4's
endpoint numbers from being read as showing no capability gap.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from leakaudit.reporting.style import COLORS, DETECTOR_COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_DATASET_LABELS = {"oasis1": "OASIS-1 (L3)", "kaggle_alzheimer_4class": "Kaggle (L2)"}
_DETECTOR_LABELS = {
    "leakaudit_structural": "LeakAudit structural",
    "always_clean": "Always-clean",
    "always_leaky": "Always-leaky",
    "exact_duplicate_only": "Exact-duplicate-only",
    "anomaly_threshold": "Anomaly-threshold",
}


def generate_fig04() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    root = find_repo_root()
    df = pd.read_csv(resolve("outputs/baseline-comparison/metrics/baseline_comparison.csv", root))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, dataset_name in zip(axes, ["oasis1", "kaggle_alzheimer_4class"]):
        sub = df.loc[df["dataset_name"] == dataset_name]
        labels = [_DETECTOR_LABELS[d] for d in sub["detector"]]
        x = np.arange(len(labels))
        width = 0.35
        colors = [DETECTOR_COLORS.get(d, "#8C8C8C") for d in sub["detector"]]
        bars_det = ax.bar(x - width / 2, sub["detection_rate"], width, color=colors)
        bars_fpr = ax.bar(x + width / 2, sub["false_positive_rate"], width, color=colors, alpha=0.5, hatch="//")
        for bars in (bars_det, bars_fpr):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(_DATASET_LABELS[dataset_name])
        ax.set_ylim(0, 1.2)
    axes[0].set_ylabel("Rate (20 seeds)")
    # Proxy, color-neutral legend handles: color already encodes "which
    # detector" (redundant with the x-tick labels), so the legend here
    # explains only what solid vs. hatched bars mean, not per-bar color.
    # Placed as a shared figure-level legend below the axes, not inside
    # either panel, so it never overlaps a bar reaching height 1.0.
    legend_handles = [
        mpatches.Patch(facecolor=COLORS["grey"], label="Detection rate"),
        mpatches.Patch(facecolor=COLORS["grey"], alpha=0.5, hatch="//", label="False positive rate"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=9)
    fig.suptitle("Detector vs. trivial/heuristic baselines")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    savefig(fig, 4, "baseline-comparison")
    print(df.to_string(index=False))


def generate_fig05() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    root = find_repo_root()
    df = pd.read_csv(resolve("outputs/baseline-comparison/metrics/kaggle_l2_severity_sweep.csv", root))

    fig, ax = plt.subplots(figsize=(7, 5))
    for detector, style in [
        ("leakaudit_structural", dict(marker="o", linestyle="-", color=DETECTOR_COLORS["leakaudit_structural"])),
        ("exact_duplicate_only", dict(marker="^", linestyle="--", color=DETECTOR_COLORS["exact_duplicate_only"])),
    ]:
        sub = df.loc[df["detector"] == detector].sort_values("severity")
        ax.plot(
            sub["severity"], sub["detection_rate"], label=_DETECTOR_LABELS[detector], linewidth=2, markersize=8,
            **style,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Injected severity ρ (fraction of eligible groups, log scale)")
    ax.set_ylabel("Detection rate (20 seeds)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("Kaggle L2: does the endpoint tie survive a severity sweep?")
    ax.legend(loc="lower right")
    ax.annotate(
        "at the single-group-violation limit,\nthe heuristic misses 90% of what\nthe real detector always catches",
        xy=(df["severity"].min(), 0.10), xytext=(0.002, 0.35),
        arrowprops=dict(arrowstyle="->", color="black"), fontsize=9,
    )
    fig.tight_layout()
    savefig(fig, 5, "kaggle-l2-severity-sweep")
    print(df.to_string(index=False))


if __name__ == "__main__":
    generate_fig04()
    generate_fig05()
