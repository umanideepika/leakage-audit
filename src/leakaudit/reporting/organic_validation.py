"""Fig. 13-14 — `005-organic-leakage-validation` (methodology §7.4): detector
outputs on the organic (non-injected) Yagis et al. 2021 case; organic vs.
injected Δ estimates.

Reads only `outputs/005-organic-leakage-validation/metrics/{detector_outputs,
organic_quantification,injected_reference_quantification}.csv` — 005's own
committed real-data run. No detector or model is re-run.

**Fig. 13 question answered:** on a real, independently-documented leakage
mechanism (never synthetically injected), does LeakAudit's structural
detector actually fire, and how does it compare to a threshold-based
baseline that was never calibrated for this feature representation?
**Where it belongs:** Results / Organic validation section (methodology
§7.4), opening figure — this is the first real-data detection evidence in
the paper that isn't built on `construct_arms`.

**Fig. 14 question answered:** does LeakAudit's quantification estimator
recover a comparable Δ_inf under the organic (literal) split mechanism as
it does under synthetic injection at maximal severity, on the identical
dataset/D_ref/seeds? **Where it belongs:** same section, directly after
Fig. 13 — together the two figures carry this paper's entire §7.4 evidence
and must never be presented merged with any injected-control result
(§7.4's own binding separation rule).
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
        f"{row['detector']}\n(§7.3 {'met' if row['sec73_compliant'] else 'NOT met'})" for _, row in df.iterrows()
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
        (-width / 2, organic, "organic (random/grouped split) -- §7.4 evidence", COLORS["vermillion"]),
        (width / 2, injected, "injected, severity=1.0 (reference only)", COLORS["grey"]),
    ]:
        points = [row[f"{d}_point"] for d in _DELTA_NAMES]
        errs = [max(row[f"{d}_point"] - row[f"{d}_ci_low"], row[f"{d}_ci_high"] - row[f"{d}_point"]) for d in _DELTA_NAMES]
        ax.bar(x + offset, points, width, yerr=errs, capsize=3, label=label, color=color)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(_DELTA_LABELS)
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title("005: organic vs. injected Δ estimates\n(only the organic bars are §7.4 evidence)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, 14, "organic-vs-injected-delta")
    print("organic:", {d: organic[f"{d}_point"] for d in _DELTA_NAMES})
    print("injected:", {d: injected[f"{d}_point"] for d in _DELTA_NAMES})


if __name__ == "__main__":
    _root = find_repo_root()
    generate_fig13(_root)
    generate_fig14(_root)
