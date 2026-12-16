"""SHAP-based feature ranking.

A reference XGBoost model is fitted on all candidate predictors inside each
cross-validation fold; the absolute SHAP values are accumulated across folds
into one ranking, so the selection is not driven by a single split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .config import CV_FOLDS, SEED, TOP_K, XGB_PARAMS
from .data import Preprocessor


def rank_features(X: pd.DataFrame, y: pd.Series, folds: int = CV_FOLDS, seed: int = SEED):
    """Return (ranking, importances) where importance is the summed |SHAP| per feature."""
    importance = pd.Series(0.0, index=X.columns)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    for train_idx, _ in splitter.split(X, y):
        prep = Preprocessor().fit(X.iloc[train_idx])
        X_train = prep.transform(X.iloc[train_idx])
        model = XGBClassifier(**XGB_PARAMS)
        model.fit(X_train, y.iloc[train_idx])
        values = np.asarray(shap.TreeExplainer(model).shap_values(X_train))
        if values.ndim == 3:  # (n_samples, n_features, n_outputs)
            values = values[:, :, 0]
        importance += pd.Series(np.abs(values).sum(axis=0), index=X.columns)

    return importance.sort_values(ascending=False), importance


def select_top_features(X: pd.DataFrame, y: pd.Series, k: int = TOP_K,
                        folds: int = CV_FOLDS, seed: int = SEED):
    """Return the ``k`` highest-ranked feature names and the full ranking."""
    ranking, _ = rank_features(X, y, folds=folds, seed=seed)
    return ranking.index[:k].tolist(), ranking
