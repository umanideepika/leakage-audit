"""Figures 7-9: multi-model comparison (experiment 004).

Reads `outputs/004-multi-model-comparison/metrics/`; no model is re-fit.

- Figure 7: Δ_inf against severity for each model family. Random forest
  gives a `detectably_nonzero` Δ_inf where logistic regression does not.
- Figure 8: Δ_inf, Δ_deg and Δ_tot by model at severity 1.0.
- Figure 9: runtime by model. Random forest is the slowest and also the
  most decisive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from leakaudit.reporting.style import MODEL_COLORS, apply_style, savefig
from leakaudit.utils.paths import find_repo_root, resolve

_MODEL_LABELS = {"logistic_regression": "Logistic regression", "linear_svm": "Linear SVM", "random_forest": "Random forest"}


def _load(root):
    quant = pd.read_csv(resolve("outputs/004-multi-model-comparison/metrics/quantification_by_model.csv", root))
    runtime = pd.read_csv(resolve("outputs/004-multi-model-comparison/metrics/runtime.csv", root))
    return quant, runtime


def generate_fig07(quant: pd.DataFrame) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for model in quant["model"].unique():
        sub = quant.loc[quant["model"] == model].sort_values("severity")
        yerr = [sub["delta_inf_point"] - sub["delta_inf_ci_low"], sub["delta_inf_ci_high"] - sub["delta_inf_point"]]
        ax.errorbar(
            sub["severity"], sub["delta_inf_point"], yerr=yerr, fmt="o-", capsize=4,
            label=_MODEL_LABELS[model], color=MODEL_COLORS[model], linewidth=2, markersize=7,
        )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Δ_inf (AUROC), 95% BCa CI")
    ax.legend()
    fig.tight_layout()
    savefig(fig, 7, "multi-model-delta-inf-severity")


def generate_fig08(quant: pd.DataFrame) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    sub = quant.loc[quant["severity"] == 1.0]
    delta_names = ["delta_inf", "delta_deg", "delta_tot"]
    models = list(sub["model"])
    x = np.arange(len(delta_names))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, model in enumerate(models):
        row = sub.loc[sub["model"] == model].iloc[0]
        points = [row[f"{d}_point"] for d in delta_names]
        errs = [
            max(row[f"{d}_point"] - row[f"{d}_ci_low"], row[f"{d}_ci_high"] - row[f"{d}_point"]) for d in delta_names
        ]
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(x + offset, points, width, yerr=errs, capsize=3, label=_MODEL_LABELS[model], color=MODEL_COLORS[model])

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Δ_inf", "Δ_deg", "Δ_tot"])
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title("004: Δ_inf / Δ_deg / Δ_tot by model family, severity ρ = 1.0")
    ax.legend()
    fig.tight_layout()
    savefig(fig, 8, "multi-model-delta-comparison-severity1")


def generate_fig09(runtime: pd.DataFrame) -> None:
    apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for model in runtime["model"].unique():
        sub = runtime.loc[runtime["model"] == model].sort_values("severity")
        ax.plot(
            sub["severity"], sub["seconds_per_seed_pair"], "o-", label=_MODEL_LABELS[model],
            color=MODEL_COLORS[model], linewidth=2, markersize=7,
        )
    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Runtime per seed (fit + score, both arms), seconds")
    ax.set_title("004: runtime by model family")
    ax.legend()
    fig.tight_layout()
    savefig(fig, 9, "multi-model-runtime")


if __name__ == "__main__":
    root = find_repo_root()
    quant_df, runtime_df = _load(root)
    generate_fig07(quant_df)
    generate_fig08(quant_df)
    generate_fig09(runtime_df)
