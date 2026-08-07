"""Publication-ready figures for the Yagis et al. 2021 reproduction. Agg
backend throughout: these are generated headless from a CLI, never shown
interactively.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

# Yagis et al. 2021, Scientific Reports 11:22624 -- accuracy inflation
# (slice-level vs. subject-level split), Results section, per
# literature/notes/yagis-2021-brain-mri-leakage.md.
YAGIS_REPORTED_INFLATION_PCT = {
    "OASIS": 30.0,
    "ADNI": 29.0,
    "PPMI": 48.0,
    "Versilia (local PD)": 55.0,
}


def plot_accuracy_comparison(clean_accs: list[float], leaky_accs: list[float], out_path: Path) -> None:
    clean_mean, clean_std = float(np.mean(clean_accs)), float(np.std(clean_accs))
    leaky_mean, leaky_std = float(np.mean(leaky_accs)), float(np.std(leaky_accs))
    our_inflation_pct = 100.0 * (leaky_mean - clean_mean) / clean_mean if clean_mean > 0 else float("nan")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    bars = ax.bar(
        ["Subject-level\n(clean)", "Slice-level\n(leaky)"],
        [clean_mean, leaky_mean],
        yerr=[clean_std, leaky_std],
        capsize=6,
        color=["#4C72B0", "#C44E52"],
    )
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("This reproduction: OASIS-1 slice-level task\n(logistic regression, 5 pixel-intensity features)")
    for bar, v in zip(bars, [clean_mean, leaky_mean]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center")

    ax = axes[1]
    labels = [f"{k}\n(Yagis et al. 2021)" for k in YAGIS_REPORTED_INFLATION_PCT] + ["OASIS-1\n(this reproduction)"]
    values = list(YAGIS_REPORTED_INFLATION_PCT.values()) + [our_inflation_pct]
    colors = ["#8C8C8C"] * len(YAGIS_REPORTED_INFLATION_PCT) + ["#C44E52"]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Accuracy inflation, leaky vs. clean split (%)")
    ax.set_title("Reported accuracy inflation:\nYagis et al. 2021's four cohorts vs. this reproduction")
    ax.axvline(0, color="black", linewidth=0.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_delta_severity_sweep(results: list, out_path: Path) -> None:
    severities, points, lowers, uppers = [], [], [], []
    for r in results:
        severities.append(r.severity)
        if r.report is None:
            points.append(np.nan)
            lowers.append(np.nan)
            uppers.append(np.nan)
        else:
            points.append(r.report.delta_inf.point_estimate)
            lowers.append(r.report.delta_inf.lower)
            uppers.append(r.report.delta_inf.upper)

    points_arr, lowers_arr, uppers_arr = np.array(points), np.array(lowers), np.array(uppers)
    yerr = np.vstack([points_arr - lowers_arr, uppers_arr - points_arr])

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.errorbar(severities, points_arr, yerr=yerr, fmt="o-", capsize=4, color="#C44E52")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Injected severity ρ (fraction of eligible subject groups split)")
    ax.set_ylabel("Δ_inf (AUROC), 95% BCa CI")
    ax.set_title(
        "LeakAudit's severity sweep on the slice-level task\n(beyond Yagis et al. 2021's single reported condition)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_example_slices(slice_paths_by_subject: dict, out_path: Path) -> None:
    subjects = list(slice_paths_by_subject.keys())
    n_cols = max(len(v) for v in slice_paths_by_subject.values())
    n_rows = len(subjects)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.8 * n_cols, 1.8 * n_rows + 0.5), squeeze=False)
    for row, subject_id in enumerate(subjects):
        paths = slice_paths_by_subject[subject_id]
        for col in range(n_cols):
            ax = axes[row][col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(paths):
                with Image.open(paths[col]) as im:
                    ax.imshow(np.asarray(im), cmap="gray")
            else:
                ax.axis("off")
            if col == 0:
                ax.set_ylabel(subject_id, fontsize=9)
            if row == 0:
                ax.set_title(f"slice {col}", fontsize=9)

    fig.suptitle("Example extracted sagittal slices, one row per subject")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
