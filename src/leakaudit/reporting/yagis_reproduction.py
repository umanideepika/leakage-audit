"""Figures 10-12: Yagis et al. 2021 reproduction (experiment 003).

Reads `outputs/003-yagis2021-reproduction/metrics/` and the cached slice PNGs
under `data/interim/oasis1/yagis2021_slices/`; nothing is re-run. The
inflation figures reported by Yagis et al. are hardcoded constants.

- Figure 10: measured accuracy inflation (slice-level vs. subject-level
  split) next to the four cohorts Yagis et al. report. The cohort here is
  smaller and the classifier simpler; see
  `experiments/003-yagis2021-reproduction/README.md`.
- Figure 11: Δ_inf against injected severity on the same slice-level task.
- Figure 12: example extracted slices, to check that extraction produced
  real brain anatomy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from leakaudit.reporting.style import ARM_COLORS, COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

# Yagis et al. 2021, Scientific Reports 11:22624, Results section.
YAGIS_REPORTED_INFLATION_PCT = {"OASIS": 30.0, "ADNI": 29.0, "PPMI": 48.0, "Versilia (local PD)": 55.0}


def generate_fig10(root) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    acc = pd.read_csv(resolve("outputs/003-yagis2021-reproduction/metrics/accuracy_comparison.csv", root))
    clean_mean = acc["accuracy_subject_level_clean"].mean()
    clean_std = acc["accuracy_subject_level_clean"].std()
    leaky_mean = acc["accuracy_slice_level_leaky"].mean()
    leaky_std = acc["accuracy_slice_level_leaky"].std()
    our_inflation_pct = 100.0 * (leaky_mean - clean_mean) / clean_mean

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))

    ax = axes[0]
    bars = ax.bar(
        ["Subject-level\n(clean)", "Slice-level\n(leaky)"], [clean_mean, leaky_mean],
        yerr=[clean_std, leaky_std], capsize=6, color=[ARM_COLORS["clean"], ARM_COLORS["leaky"]],
    )
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_title("This reproduction\n(logistic regression, 5 pixel-intensity features)")
    for bar, v in zip(bars, [clean_mean, leaky_mean]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center")

    ax = axes[1]
    labels = [f"{k}\n(Yagis et al. 2021)" for k in YAGIS_REPORTED_INFLATION_PCT] + ["OASIS-1\n(this reproduction)"]
    values = list(YAGIS_REPORTED_INFLATION_PCT.values()) + [our_inflation_pct]
    colors = [COLORS["grey"]] * len(YAGIS_REPORTED_INFLATION_PCT) + [ARM_COLORS["leaky"]]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Accuracy inflation, leaky vs. clean split (%)")
    ax.set_title("Reported inflation: literature vs. this reproduction")
    ax.axvline(0, color="black", linewidth=0.8)

    fig.suptitle("003: accuracy under Yagis et al.'s literal split mechanism")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    savefig(fig, 10, "yagis-accuracy-comparison")
    print(f"fig10: clean={clean_mean:.4f} leaky={leaky_mean:.4f} inflation={our_inflation_pct:+.1f}%")


def generate_fig11(root) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    df = pd.read_csv(resolve("outputs/003-yagis2021-reproduction/metrics/quantification.csv", root)).sort_values(
        "severity"
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    yerr = [df["delta_inf_point"] - df["delta_inf_ci_low"], df["delta_inf_ci_high"] - df["delta_inf_point"]]
    ax.errorbar(
        df["severity"], df["delta_inf_point"], yerr=yerr, fmt="o-", capsize=4, color=ARM_COLORS["leaky"], linewidth=2,
        markersize=7,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Δ_inf (AUROC), 95% BCa CI")
    ax.set_title("003: Δ_inf vs. severity, slice-level task (necessary deviation:\nconstruct_arms injection, not Yagis's literal split; see README)")
    fig.tight_layout()
    savefig(fig, 11, "yagis-delta-inf-severity-sweep")
    print(df[["severity", "delta_inf_point", "delta_inf_ci_low", "delta_inf_ci_high"]].to_string(index=False))


def generate_fig12(root) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    slices_dir = resolve("data/interim/oasis1/yagis2021_slices", root)
    subject_dirs = sorted(p for p in slices_dir.iterdir() if p.is_dir())[:3]
    if not subject_dirs:
        print("fig12: skipped -- no cached slices found (run 003's reproduction first)")
        return

    slice_paths_by_subject = {d.name: sorted(d.glob("*.png")) for d in subject_dirs}
    n_cols = max(len(v) for v in slice_paths_by_subject.values())
    n_rows = len(slice_paths_by_subject)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.8 * n_cols, 1.8 * n_rows + 0.5), squeeze=False)
    for row, (subject_id, paths) in enumerate(slice_paths_by_subject.items()):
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
    fig.suptitle("Example extracted sagittal slices, one row per subject (real OASIS-1 data)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    savefig(fig, 12, "yagis-example-slices")
    print(f"fig12: {n_rows} subjects x up to {n_cols} slices")


if __name__ == "__main__":
    _root = find_repo_root()
    generate_fig10(_root)
    generate_fig11(_root)
    generate_fig12(_root)
