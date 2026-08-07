"""Fig. 6 — Δ_inf / Δ_deg / Δ_tot vs. injected severity, `002-subject-wise-split`
(OASIS-1, L3, logistic regression, clinical features). LeakAudit's primary
quantification result, and the first result in the paper computed against
`D_ref` with the full DiD estimator and BCa bootstrap — no figure existed
for it before this milestone; only a Markdown table.

Reads only `outputs/002-subject-wise-split/metrics/quantification.csv` —
002's own already-verified, committed real-data run. No cell is re-run.

**Question answered:** does deliberately allowing OASIS-1 subjects'
records to cross the train/test boundary inflate reported AUROC relative
to what the same model achieves on `D_ref` (Δ_inf), does it change the
model actually fitted (Δ_deg), and does either effect grow with injected
severity as methodology §6.4's dose-response prediction requires?

**Where it belongs:** Results, opening figure of the main quantitative
section — every other quantification figure in the paper (Fig. 7-9's
multi-model sweep, Fig. 11's Yagis-reproduction sweep, Fig. 14's organic
comparison) is a variation on or comparison against this one baseline
model-family result, so it must appear first.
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
