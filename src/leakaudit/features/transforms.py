"""Feature transforms with a strict fit/apply split.

Each transform records the record IDs seen by `.fit()` in `fit_scope_`, so a
fit-scope (L1) check can later compare it against a split. No L1 detector is
built on it yet.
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
    """Standardize numeric columns with the mean/std seen at fit time.

    Label-independent (L1a), unlike label-dependent transforms such as target
    encoding (L1b).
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
