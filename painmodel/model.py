"""Classifier construction, probability calibration and persistence."""

from __future__ import annotations

import pickle

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from .config import XGB_PARAMS


def build_classifier(**overrides) -> XGBClassifier:
    """XGBoost classifier with the study hyper-parameters, optionally overridden."""
    return XGBClassifier(**{**XGB_PARAMS, **overrides})


def fit_calibrated(X, y, method: str = "sigmoid", estimator=None, **overrides):
    """Fit the classifier on all data, then fit a prefit calibrator on the same data.

    ``method='sigmoid'`` applies Platt scaling; ``method='isotonic'`` applies
    isotonic regression. Both leave the ranking of predictions unchanged. Pass
    ``estimator`` to calibrate an already-configured (e.g. tuned) classifier
    instead of building one from ``XGB_PARAMS``.
    """
    base = estimator if estimator is not None else build_classifier(**overrides)
    base.fit(X, y)
    calibrator = CalibratedClassifierCV(base, cv="prefit", method=method)
    calibrator.fit(X, y)
    return calibrator


def predict_proba(model, X) -> np.ndarray:
    """Positive-class probability."""
    return np.asarray(model.predict_proba(X))[:, 1]


def save_bundle(path: str, model, preprocessor, features) -> None:
    with open(path, "wb") as fh:
        pickle.dump({"model": model, "preprocessor": preprocessor,
                     "features": list(features)}, fh)


def load_bundle(path: str):
    with open(path, "rb") as fh:
        return pickle.load(fh)
