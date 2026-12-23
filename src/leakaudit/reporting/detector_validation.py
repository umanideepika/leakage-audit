"""Figures 2-3: structural detector validation on real data.

Reads the existing trial records
`data/processed/{kaggle_alzheimer_4class,oasis1}/structural_audit_l{2,3}_trials.csv`
and `injection_dose_response_l{2,3}_trials.csv`; nothing is re-run.

- Figure 2: detection rate on the leaky control and false positive rate on
  the clean control, for both datasets.
- Figure 3: detection rate against injected severity. Only five severities
  (0, 0.25, 0.5, 0.75, 1.0) were run, so the detection threshold ρ* is only
  bounded to (0, 0.25].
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
    # The two curves are identical, so different line styles and marker
    # sizes keep both visible.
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
