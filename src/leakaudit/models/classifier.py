"""Thin wrappers around scikit-learn model families. Methodology §6.5 treats
"model family" as a blocking/experimental factor; `LogisticRegressionModel`
was M5's first family, with a clear extension point (`model_factory`
callables accepted throughout `models/pipeline.py`, unchanged since M5) for
adding others later rather than building a multi-family registry ahead of
need. `LinearSVMModel` and `RandomForestModel` below populate that same
extension point for the multi-model comparison
(`experiment/run_multi_model_comparison.py`); no change to `models/pipeline.py`
or anything upstream of it was needed to add either.

Reuses scikit-learn directly rather than a hand-rolled classifier:
convergence and numerical stability of the fitting procedure are exactly the
kind of thing a mature, widely-used library gets right that a bespoke
implementation risks getting subtly wrong — the same reasoning `bootstrap.py`
used for BCa and `hashing.py` used for perceptual image hashing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier as _SkRandomForestClassifier
from sklearn.linear_model import LogisticRegression as _SkLogisticRegression
from sklearn.svm import LinearSVC as _SkLinearSVC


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


@dataclass
class LinearSVMModel:
    """A second model family (methodology §6.5 treats model family as a
    blocking/experimental factor) populating the `model_factory` extension
    point `models/pipeline.py` already exposes — no change to that module
    was needed to add this.

    Wraps `sklearn.svm.LinearSVC` inside `CalibratedClassifierCV`: a plain
    `LinearSVC` has no `predict_proba` (only `decision_function`), and
    `models.pipeline.score_pipeline`'s AUROC path calls `predict_proba`
    directly — reused unmodified here, so the model must supply what that
    path already expects rather than the pipeline being changed to accept
    a different score type. `CalibratedClassifierCV` is scikit-learn's own
    mechanism for this (Platt/sigmoid calibration via internal cross-
    validation), not a bespoke calibration written for this project.
    `cv=3` (not scikit-learn's default 5) is fixed to remain workable on
    the smallest real training folds this project runs (OASIS's ~21-subject
    working set); with `shuffle=False` (scikit-learn's default for an
    integer `cv`), the internal fold split is already deterministic and
    needs no seed of its own — only the underlying `LinearSVC` does.
    """

    seed: int
    max_iter: int = 5000
    classes_: np.ndarray = field(default=None, init=False)
    _model: CalibratedClassifierCV = field(default=None, init=False, repr=False)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LinearSVMModel":
        base = _SkLinearSVC(max_iter=self.max_iter, random_state=self.seed)
        self._model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        self._model.fit(features, labels)
        self.classes_ = self._model.classes_
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LinearSVMModel.predict() called before fit()")
        return self._model.predict(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LinearSVMModel.predict_proba() called before fit()")
        return self._model.predict_proba(features)


@dataclass
class RandomForestModel:
    """A third model family (methodology §6.5), populating the same
    `model_factory` extension point as `LinearSVMModel` above. Unlike a
    linear SVM, `sklearn.ensemble.RandomForestClassifier` has native
    `predict_proba`, so no calibration wrapper is needed.
    """

    seed: int
    n_estimators: int = 200
    classes_: np.ndarray = field(default=None, init=False)
    _model: _SkRandomForestClassifier = field(default=None, init=False, repr=False)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "RandomForestModel":
        self._model = _SkRandomForestClassifier(n_estimators=self.n_estimators, random_state=self.seed)
        self._model.fit(features, labels)
        self.classes_ = self._model.classes_
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("RandomForestModel.predict() called before fit()")
        return self._model.predict(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("RandomForestModel.predict_proba() called before fit()")
        return self._model.predict_proba(features)
