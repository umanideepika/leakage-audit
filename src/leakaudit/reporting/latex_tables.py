"""Shared booktabs LaTeX table writer.

All result tables under `outputs/*/tables/` go through
`write_booktabs_table()` so they share one style.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def escape_text(value) -> str:
    """Escape a raw-text cell (such as a dataset name containing `_`) for LaTeX.

    Do not call it on cells already formatted as LaTeX, such as
    `"$\\Delta_\\mathrm{inf}$"` or `"1.5\\%"`; it would break them.
    """
    text = str(value)
    return text.replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")


def write_booktabs_table(
    df: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    column_format: str | None = None,
    note: str | None = None,
) -> None:
    """Write a booktabs `table` environment to `path`.

    Cell contents are not escaped, because most cells are pre-formatted LaTeX.
    Callers must pass raw-text cells through `escape_text()` first.
    """
    n_cols = len(df.columns)
    col_format = column_format or ("l" + "r" * (n_cols - 1))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{col_format}}}",
        r"\toprule",
        " & ".join(str(c) for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(str(v) for v in row) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if note:
        lines.append(rf"\par\vspace{{2pt}}\footnotesize {note}")
    lines.append(r"\end{table}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
