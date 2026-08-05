"""A thin wrapper around scikit-learn's `LogisticRegression` — a fast,
robust, well-understood default model family. Methodology §6.5 treats
"model family" as a blocking/experimental factor; this is the one family M5
provides, with a clear extension point (`model_factory` callables accepted
throughout `models/pipeline.py`) for adding others later rather than
building a multi-family registry ahead of need.

Reuses scikit-learn directly rather than a hand-rolled classifier:
convergence and numerical stability of the fitting procedure are exactly the
kind of thing a mature, widely-used library gets right that a bespoke
implementation risks getting subtly wrong — the same reasoning `bootstrap.py`
used for BCa and `hashing.py` used for perceptual image hashing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression as _SkLogisticRegression


@dataclass
class LogisticRegressionModel:
    seed: int
    max_iter: int = 1000
    classes_: np.ndarray = field(default=None, init=False)
    _model: _SkLogisticRegression = field(default=None, init=False, repr=False)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogisticRegressionModel":
        self._model = _SkLogisticRegression(max_iter=self.max_iter, random_state=self.seed)
        self._model.fit(features, labels)
        self.classes_ = self._model.classes_
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LogisticRegressionModel.predict() called before fit()")
        return self._model.predict(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Columns are aligned to `self.classes_`, matching scikit-learn's
        own convention — callers needing one class's probability column
        look it up via `list(self.classes_).index(that_class)`.
        """
        if self._model is None:
            raise RuntimeError("LogisticRegressionModel.predict_proba() called before fit()")
        return self._model.predict_proba(features)
