"""Feature transforms with a strict fit/apply split (`src/README.md` rule 4:
"statistics never cross a fold boundary"). Every transform records which
record IDs its `.fit()` observed as `fit_scope_` — the mechanism a future L1
(fit-scope violation) detector would check against a split, the same way M1's
identity registry made M2's L2/L3 detector possible. No detector is built on
top of it in this milestone; this is the instrumentation only, present because
it costs nothing to record and everything to reconstruct later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


def _validate_record_ids(data: pd.DataFrame, record_id_col: str) -> None:
    ids = data[record_id_col]
    if ids.isna().any():
        raise ValueError(f"{record_id_col} contains null values; fit-scope tracing requires a complete key")
    if ids.duplicated().any():
        raise ValueError(f"{record_id_col} contains duplicate values; fit-scope tracing requires a unique key")


@dataclass
class StandardScaler:
    """Standardizes one or more numeric feature columns using the mean/std
    observed at fit time. Label-independent: fitting never reads a target
    column, so a transform built from this is the L1a-shaped half of §5's
    fit-scope taxonomy (as opposed to a label-dependent transform like
    target encoding, which is L1b-shaped).
    """

    feature_cols: tuple
    means_: dict = field(default=None, init=False)
    stds_: dict = field(default=None, init=False)
    fit_scope_: frozenset = field(default_factory=frozenset, init=False)

    def fit(self, data: pd.DataFrame, record_id_col: str) -> "StandardScaler":
        _validate_record_ids(data, record_id_col)
        self.means_ = {c: float(data[c].mean()) for c in self.feature_cols}
        self.stds_ = {c: (float(data[c].std(ddof=0)) or 1.0) for c in self.feature_cols}
        self.fit_scope_ = frozenset(data[record_id_col])
        return self

    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.means_ is None:
            raise RuntimeError("StandardScaler.apply() called before fit()")
        out = pd.DataFrame(index=data.index)
        for c in self.feature_cols:
            out[c] = (data[c] - self.means_[c]) / self.stds_[c]
        return out
