"""Shared booktabs LaTeX table writer, per `paper/README.md` rule 2:
"Results enter the manuscript through generated tables in
`outputs/*/tables/`." Every table-generating function in this package
calls `write_booktabs_table()` rather than hand-formatting `\\begin{tabular}`
blocks itself, so every table in the paper shares one visual style
(booktabs rules, no vertical rules, consistent caption/label placement).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def escape_text(value) -> str:
    """Escapes a plain-text cell for LaTeX. Call this explicitly on any
    cell that is raw, unformatted text (e.g. a detector or dataset name
    lifted straight from a CSV column, which may contain `_`) -- never on
    a cell a table-generating function already hand-formatted as LaTeX
    (e.g. `"$\\Delta_\\mathrm{inf}$"` or `"1.5\\%"`), which
    `write_booktabs_table` does not touch and this function would corrupt
    (escaping the `_` inside `\\mathrm{...}` breaks the subscript; escaping
    an already-escaped `\\%` double-escapes it).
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
    """Writes a self-contained `table` environment (booktabs style: top
    rule, header rule, bottom rule, no vertical rules) to `path`.

    Does **not** escape cell contents: callers in this package deliberately
    hand-format most cells as LaTeX math (`$\\Delta_\\mathrm{inf}$`,
    pre-escaped percentages) before building `df`, and a blanket escape
    pass here would corrupt those. Any cell that is genuine raw text (not
    already valid LaTeX) must be passed through `escape_text()` by the
    caller before it reaches this function.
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
