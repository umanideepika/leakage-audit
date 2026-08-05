"""Renders a Markdown results table from a severity sweep of
`CellRunResult`s — the "publication-ready" table this experiment produces,
matching `outputs/README.md`'s convention that `tables/` holds "rendered ...
tables for the manuscript".
"""

from __future__ import annotations

from leakaudit.experiment.cell_runner import CellRunResult

_HEADER = (
    "| Severity | Seeds (ok/total) | Δ_inf (95% CI) | Δ_deg (95% CI) | Δ_tot (95% CI) |\n"
    "|---|---|---|---|---|\n"
)


def _format_ci(point: float, lower: float, upper: float) -> str:
    return f"{point:.4f} [{lower:.4f}, {upper:.4f}]"


def render_markdown_table(results: list) -> str:
    rows = []
    for r in results:
        seeds_col = f"{r.n_seeds_succeeded}/{r.n_seeds_requested}"
        if r.report is None:
            rows.append(f"| {r.severity} | {seeds_col} | undecided (too few seeds succeeded) | — | — |")
            continue
        rep = r.report
        rows.append(
            f"| {r.severity} | {seeds_col} "
            f"| {_format_ci(rep.delta_inf.point_estimate, rep.delta_inf.lower, rep.delta_inf.upper)} "
            f"| {_format_ci(rep.delta_deg.point_estimate, rep.delta_deg.lower, rep.delta_deg.upper)} "
            f"| {_format_ci(rep.delta_tot.point_estimate, rep.delta_tot.lower, rep.delta_tot.upper)} |"
        )
    return _HEADER + "\n".join(rows) + "\n"
