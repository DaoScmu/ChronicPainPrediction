"""Model zoo used for the head-to-head comparison, and the tuning wrapper."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import CV_FOLDS, PARAM_GRID, SEED, XGB_PARAMS


def build_models(seed: int = SEED) -> dict:
    """Return the five classifiers compared in the study, keyed by short name.

    Each entry is the factory configuration: a scaled logistic regression, a
    random forest, a single hidden-layer perceptron, an RBF support vector
    machine with balanced class weights, and XGBoost with the study
    hyper-parameters. XGBoost runs on CPU histogram building, which keeps the
    pipeline portable across machines without a GPU.
    """
    return {
        "LR": LogisticRegression(random_state=seed),
        "RF": RandomForestClassifier(random_state=seed, n_jobs=-1),
        "NN": MLPClassifier(random_state=seed, learning_rate="adaptive",
                            learning_rate_init=0.001, alpha=1),
        "SVM": SVC(probability=True, class_weight="balanced", kernel="rbf",
                   random_state=seed),
        "XGB": XGBClassifier(**{**XGB_PARAMS, "random_state": seed}),
    }


def make_search(estimator, name: str, param_grid: dict | None = None,
                folds: int = CV_FOLDS, seed: int = SEED):
    """Wrap ``estimator`` in an inner grid search when ``name`` has a space.

    The inner splitter is stratified and separate from the outer one, so the
    returned object can be fitted on an outer training fold and scored on the
    matching test fold without leakage. Callers that want factory settings pass
    ``param_grid={}``; names absent from the mapping are returned unchanged.
    """
    space = (PARAM_GRID if param_grid is None else param_grid or {}).get(name)
    if not space:
        return estimator

    inner = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return GridSearchCV(estimator, space, scoring="roc_auc", cv=inner,
                        n_jobs=-1, refit=True)
