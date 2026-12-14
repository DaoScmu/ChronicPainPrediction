"""Model zoo used for the head-to-head comparison."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import SEED, XGB_PARAMS


def build_models(seed: int = SEED) -> dict:
    """Return the five classifiers compared in the study, keyed by short name.

    The configurations follow the original comparison: an unregularised-scaled
    logistic regression, a random forest, a single hidden-layer perceptron, an
    RBF support vector machine with balanced class weights, and XGBoost with the
    study hyper-parameters. XGBoost runs on CPU histogram building; the original
    experiment used ``tree_method='gpu_hist'``, which is not portable.
    """
    return {
        "LR": LogisticRegression(random_state=seed),
        "RF": RandomForestClassifier(random_state=seed),
        "NN": MLPClassifier(random_state=seed, learning_rate="adaptive",
                            learning_rate_init=0.001, alpha=1),
        "SVM": SVC(probability=True, class_weight="balanced", kernel="rbf",
                   random_state=seed),
        "XGB": XGBClassifier(**{**XGB_PARAMS, "random_state": seed}),
    }
