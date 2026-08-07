"""Publication-ready figures comparing Δ_inf across model families for the
multi-model comparison (`run_multi_model_comparison.py`). Agg backend
throughout: generated headless from a CLI, never shown interactively.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_COLORS = {"logistic_regression": "#4C72B0", "linear_svm": "#DD8452", "random_forest": "#55A868"}


def plot_delta_inf_by_model(results_by_model: dict, out_path: Path) -> None:
    """`results_by_model`: {model_name: [CellRunResult, ...]} (one list per
    model, in severity order, as produced by `run_quantification_cell`).
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    for model_name, results in results_by_model.items():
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
        color = _COLORS.get(model_name, "#8C8C8C")
        ax.errorbar(
            severities, points_arr, yerr=yerr, fmt="o-", capsize=4, label=model_name, color=color, alpha=0.85
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Δ_inf (AUROC), 95% BCa CI")
    ax.set_title("Δ_inf vs. severity, by model family\n(OASIS-1, L3, same D_ref, same splits per seed)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_delta_comparison_bars(results_by_model: dict, severity: float, out_path: Path) -> None:
    """Grouped bar chart of Δ_inf / Δ_deg / Δ_tot at one fixed severity,
    one group of bars per model family.
    """
    delta_names = ["delta_inf", "delta_deg", "delta_tot"]
    model_names = list(results_by_model.keys())
    n_models = len(model_names)
    x = np.arange(len(delta_names))
    width = 0.8 / max(n_models, 1)

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, model_name in enumerate(model_names):
        results = results_by_model[model_name]
        match = next((r for r in results if r.severity == severity), None)
        points, errs = [], []
        for name in delta_names:
            if match is None or match.report is None:
                points.append(np.nan)
                errs.append(0.0)
                continue
            ci = getattr(match.report, name)
            points.append(ci.point_estimate)
            errs.append(max(ci.point_estimate - ci.lower, ci.upper - ci.point_estimate))
        offset = (i - (n_models - 1) / 2) * width
        ax.bar(x + offset, points, width, yerr=errs, capsize=3, label=model_name, color=_COLORS.get(model_name))

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Δ_inf", "Δ_deg", "Δ_tot"])
    ax.set_ylabel("AUROC, 95% BCa CI")
    ax.set_title(f"Δ_inf / Δ_deg / Δ_tot by model family, severity ρ = {severity}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_runtime_comparison(runtime_rows: list, out_path: Path) -> None:
    """`runtime_rows`: [{"model": str, "severity": float, "seconds_per_seed_pair": float}, ...]."""
    models = sorted({row["model"] for row in runtime_rows})
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name in models:
        rows = [r for r in runtime_rows if r["model"] == model_name]
        rows.sort(key=lambda r: r["severity"])
        severities = [r["severity"] for r in rows]
        seconds = [r["seconds_per_seed_pair"] for r in rows]
        ax.plot(severities, seconds, "o-", label=model_name, color=_COLORS.get(model_name))

    ax.set_xlabel("Injected severity ρ")
    ax.set_ylabel("Runtime per seed (fit + score both arms), seconds")
    ax.set_title("Runtime by model family")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
