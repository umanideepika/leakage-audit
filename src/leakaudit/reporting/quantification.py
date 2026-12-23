"""Figure 6: Δ_inf, Δ_deg and Δ_tot against injected severity.

Experiment `002-subject-wise-split` (OASIS-1, L3, logistic regression on
clinical features), with BCa intervals against `D_ref`. Reads
`outputs/002-subject-wise-split/metrics/quantification.csv`; nothing is
re-run.

Shows whether letting subjects cross the split inflates reported AUROC
(Δ_inf), changes the fitted model (Δ_deg), and whether either grows with
severity. The other quantification figures build on this baseline.
"""

from __future__ import annotations

import pandas as pd

from leakaudit.reporting.style import COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_DELTAS = [("delta_inf", "Δ_inf", COLORS["vermillion"]), ("delta_deg", "Δ_deg", COLORS["blue"]), ("delta_tot", "Δ_tot", COLORS["bluish_green"])]


def generate() -> None:
    apply_style()
    import matplotlib.pyplot as plt

    root = find_repo_root()
    df = pd.read_csv(resolve("outputs/002-subject-wise-split/metrics/quantification.csv", root)).sort_values(
        "severity"
    )

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for key, label, color in _DELTAS:
        point = df[f"{key}_point"]
        lower = df[f"{key}_ci_low"]
        upper = df[f"{key}_ci_high"]
        yerr = [point - lower, upper - point]
        ax.errorbar(
            df["severity"], point, yerr=yerr, fmt="o-", capsize=4, label=label, color=color, linewidth=2,
            markersize=7,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.axhline(0.01, color=COLORS["grey"], linewidth=0.8, linestyle=":")
    ax.axhline(-0.01, color=COLORS["grey"], linewidth=0.8, linestyle=":")
    ax.text(0.02, 0.012, "±SESOI = 0.01 AUROC", fontsize=8, color=COLORS["grey"])
    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title("002: OASIS-1 L3 quantification (logistic regression, clinical features)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    savefig(fig, 6, "002-quantification-severity-sweep")

    for _, row in df.iterrows():
        print(
            f"fig06: severity={row['severity']} delta_inf={row['delta_inf_point']:.4f} "
            f"[{row['delta_inf_ci_low']:.4f},{row['delta_inf_ci_high']:.4f}] "
            f"eq_outcome={row.get('equivalence_inf_outcome')}"
        )


if __name__ == "__main__":
    generate()
