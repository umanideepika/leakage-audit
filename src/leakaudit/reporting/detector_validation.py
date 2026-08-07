"""Fig. 2 — Structural detector positive/negative-control validation on
real data (both datasets). Fig. 3 — dose-response (severity-sweep)
validation on real data (both datasets).

Reads only `data/processed/{kaggle_alzheimer_4class,oasis1}/structural_audit_l{2,3}_trials.csv`
and `injection_dose_response_l{2,3}_trials.csv` — M2's and M3's own
already-verified, committed real-data validation trial records (M2/M3
milestones). No detector is re-run and no new trial is generated here;
every number plotted already exists on disk.

**Fig. 2 question answered:** before any comparative or quantitative claim
is trusted, does the structural detector even work — does it fire on a
genuinely leaky split and stay silent on a genuinely clean one, on real
data, for both datasets and leakage types the benchmark covers?
**Where it belongs:** Methods / Detector section, immediately after the
detector is defined — this is the sanity-check figure a reader needs
before any downstream result (baseline comparison, organic validation) is
credible at all.

**Fig. 3 question answered:** how much injected severity does the
detector need before it fires? (Methodology §7.2's ρ*, "the number that
belongs in the abstract.") **Where it belongs:** Methods / Detector
section, directly after Fig. 2 — together they form the complete detector
self-validation evidence. The figure's own caption must note the
resolution limit honestly: only 5 severities {0, 0.25, 0.5, 0.75, 1.0}
were swept in this committed data, so ρ* is bounded to (0, 0.25], not
pinned to an exact value — a finer sweep was not run for this figure, and
none is invented here.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.reporting.style import COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_DATASETS = [
    ("kaggle_alzheimer_4class", "L2", "Kaggle (L2)"),
    ("oasis1", "L3", "OASIS-1 (L3)"),
]


def _control_rates(trials: pd.DataFrame) -> tuple[float, float]:
    leaky = trials.loc[trials["arm"] == "leaky_control", "verdict"]
    clean = trials.loc[trials["arm"] == "clean_control", "verdict"]
    return float((leaky == "leaky").mean()), float((clean == "leaky").mean())


def generate_fig02() -> None:
    apply_style()
    import matplotlib.pyplot as plt
    import numpy as np

    root = find_repo_root()
    rows = []
    for dataset_dir, leakage_type, label in _DATASETS:
        path = resolve(f"data/processed/{dataset_dir}/structural_audit_l{leakage_type[-1]}_trials.csv", root)
        trials = pd.read_csv(path)
        detection_rate, fpr = _control_rates(trials)
        rows.append((label, detection_rate, fpr))
        print(f"fig02: {label} detection_rate={detection_rate} false_positive_rate={fpr} (n={len(trials)//2} seeds)")

    labels = [r[0] for r in rows]
    detection = [r[1] for r in rows]
    fpr = [r[2] for r in rows]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars_detection = ax.bar(x - width / 2, detection, width, label="Detection rate (leaky control)", color=COLORS["blue"])
    bars_fpr = ax.bar(x + width / 2, fpr, width, label="False positive rate (clean control)", color=COLORS["vermillion"])
    for bars in (bars_detection, bars_fpr):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{bar.get_height():.2f}", ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate (20 seeds)")
    ax.set_title("Structural detector: real-data positive/negative control validation")
    ax.legend()
    fig.tight_layout()
    savefig(fig, 2, "detector-control-validation")


def generate_fig03() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    root = find_repo_root()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    # Both datasets' detection-rate curves turn out numerically identical
    # (see the printed dict below) -- distinct linestyles and marker sizes
    # keep both series visible even where they perfectly overlap, rather
    # than one silently hiding behind the other.
    styles = {"Kaggle (L2)": dict(marker="o", linestyle="-", markersize=11, linewidth=3),
              "OASIS-1 (L3)": dict(marker="s", linestyle="--", markersize=6, linewidth=1.5)}
    colors = {"Kaggle (L2)": COLORS["orange"], "OASIS-1 (L3)": COLORS["blue"]}

    for dataset_dir, leakage_type, label in _DATASETS:
        path = resolve(
            f"data/processed/{dataset_dir}/injection_dose_response_l{leakage_type[-1]}_trials.csv", root
        )
        trials = pd.read_csv(path)
        leaky_trials = trials.loc[trials["arm"] == "leaky"]
        rate_by_severity = leaky_trials.groupby("severity")["verdict"].apply(lambda s: (s == "leaky").mean())
        ax.plot(
            rate_by_severity.index, rate_by_severity.values, color=colors[label], label=label, **styles[label],
        )
        print(f"fig03: {label} detection rate by severity: {rate_by_severity.to_dict()}")

    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Detection rate (leaky arm, 20 seeds)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Dose-response validation: detection rate vs. injected severity")
    ax.legend(loc="lower right")
    ax.annotate(
        "ρ* bounded to (0, 0.25]\n(only 5 severities swept in\nthe committed validation data)",
        xy=(0.25, 1.0), xytext=(0.45, 0.55),
        arrowprops=dict(arrowstyle="->", color=COLORS["black"]), fontsize=9,
    )
    fig.tight_layout()
    savefig(fig, 3, "dose-response-validation")


if __name__ == "__main__":
    generate_fig02()
    generate_fig03()
