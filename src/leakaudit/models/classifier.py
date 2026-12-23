"""Thin wrappers around scikit-learn classifiers.

Each class is passed to `models/pipeline.py` through a `model_factory`
callable. Model family is an experimental factor; logistic regression is the
main model, and the linear SVM and random forest are used in the multi-model
comparison (`experiment/run_multi_model_comparison.py`).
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
        """Class probabilities, with columns ordered as `self.classes_`."""
        if self._model is None:
            raise RuntimeError("LogisticRegressionModel.predict_proba() called before fit()")
        return self._model.predict_proba(features)


@dataclass
class LinearSVMModel:
    """Linear SVM with sigmoid (Platt) calibration.

    `LinearSVC` has no `predict_proba`, which the AUROC scoring path needs,
    so it is wrapped in `CalibratedClassifierCV`. `cv=3` instead of the
    default 5 so it still works on the smallest OASIS training folds (~21
    subjects). The internal folds are unshuffled and therefore deterministic.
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
    """Random forest. Has native `predict_proba`, so no calibration is needed."""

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
