"""Cross-validated performance estimation.

Sensitivity and specificity are reported at a fixed specificity of 95%, i.e. at
the ROC point whose false-positive rate is closest to 0.05. This keeps the
reported values comparable across models with different score distributions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from .config import CV_FOLDS, SEED, SPECIFICITY_TARGET
from .data import Preprocessor
from .model import fit_calibrated, predict_proba


def point_metrics(y_true, prob, specificity_target: float = SPECIFICITY_TARGET) -> dict:
    """AUROC, accuracy, F1, precision, sensitivity and specificity at one ROC point."""
    y_true = np.asarray(y_true).ravel()
    prob = np.asarray(prob).ravel()

    fpr, tpr, _ = roc_curve(y_true, prob)
    idx = int(np.argmin(np.abs(fpr - (1.0 - specificity_target))))
    sensitivity, specificity = float(tpr[idx]), float(1.0 - fpr[idx])

    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    tp = sensitivity * n_pos
    fp = (1.0 - specificity) * n_neg
    tn = n_neg - fp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0

    return {
        "AUROC": float(roc_auc_score(y_true, prob)),
        "ACC": float((tp + tn) / len(y_true)),
        "F1": float(f1),
        "Precision": float(precision),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
    }


def cross_validate(X: pd.DataFrame, y: pd.Series, folds: int = CV_FOLDS, seed: int = SEED,
                   calibrate: bool = True, method: str = "sigmoid", **overrides) -> pd.DataFrame:
    """Fold-by-fold metrics; preprocessing and calibration are fitted inside each fold."""
    rows = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        prep = Preprocessor().fit(X.iloc[train_idx])
        X_train, X_test = prep.transform(X.iloc[train_idx]), prep.transform(X.iloc[test_idx])
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        if calibrate:
            model = fit_calibrated(X_train, y_train, method=method, **overrides)
        else:
            from .model import build_classifier
            model = build_classifier(**overrides)
            model.fit(X_train, y_train)

        row = point_metrics(y_test.to_numpy(), predict_proba(model, X_test))
        row["fold"] = fold
        rows.append(row)

    return pd.DataFrame(rows).set_index("fold")


def summarise(fold_table: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Mean and t-distribution confidence interval across folds.

    A metric that is constant across folds has zero standard error; its interval
    collapses to the point estimate instead of returning NaN.
    """
    summary = pd.DataFrame(index=fold_table.columns)
    summary["mean"] = fold_table.mean()

    lows, highs = [], []
    for column in fold_table.columns:
        values = fold_table[column]
        error = st.sem(values)
        if not np.isfinite(error) or error == 0:
            lows.append(values.mean())
            highs.append(values.mean())
        else:
            low, high = st.t.interval(confidence, len(values) - 1,
                                      loc=values.mean(), scale=error)
            lows.append(low)
            highs.append(high)

    summary["ci_low"] = lows
    summary["ci_high"] = highs
    return summary.round(3)


def compare_models(X: pd.DataFrame, y: pd.Series, models: dict | None = None,
                   folds: int = CV_FOLDS, seed: int = SEED) -> pd.DataFrame:
    """Per-fold metrics for several estimators evaluated on identical splits.

    Returns a long table indexed by ``(fold, model)``; use
    :func:`summarise_models` to aggregate it. Estimators are cloned per fold so
    no state leaks between folds.
    """
    from sklearn.base import clone

    from .models import build_models

    models = models if models is not None else build_models(seed)
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))

    rows = []
    for name, estimator in models.items():
        for fold, (train_idx, test_idx) in enumerate(splits):
            prep = Preprocessor().fit(X.iloc[train_idx])
            X_train = prep.transform(X.iloc[train_idx])
            X_test = prep.transform(X.iloc[test_idx])
            model = clone(estimator).fit(X_train, y.iloc[train_idx])
            row = point_metrics(y.iloc[test_idx].to_numpy(), predict_proba(model, X_test))
            row.update({"fold": fold, "model": name})
            rows.append(row)

    return pd.DataFrame(rows).set_index(["fold", "model"]).sort_index()


def summarise_models(table: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Aggregate a :func:`compare_models` table to mean and CI per model.

    Returned index is ``(model, metric)``; columns are ``mean``, ``ci_low`` and
    ``ci_high``.
    """
    frames = []
    for model, block in table.groupby(level="model"):
        summary = summarise(block.droplevel("model"), confidence)
        summary.insert(0, "model", model)
        frames.append(summary)

    combined = pd.concat(frames)
    combined.index.name = "metric"
    return combined.set_index("model", append=True).reorder_levels(["model", "metric"]).sort_index()
