"""End-to-end checks on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from painmodel.config import SEED
from painmodel.data import Preprocessor, derive_cpspf, get_target
from painmodel.evaluate import compare_models, cross_validate, point_metrics, summarise, summarise_models
from painmodel.features import select_top_features
from painmodel.model import fit_calibrated, load_bundle, predict_proba, save_bundle
from painmodel.synthetic import make_synthetic

METRICS = {"AUROC", "ACC", "F1", "Precision", "Sensitivity", "Specificity"}


@pytest.fixture(scope="module")
def data():
    X, y_frame = make_synthetic(n=240, seed=SEED)
    return X[list(X.columns)], get_target(y_frame, "CPSPF")


def test_preprocess_removes_missing_values(data):
    X, _ = data
    out = Preprocessor().fit_transform(X)
    assert out.shape == X.shape
    assert not out.isna().any().any()
    assert np.isfinite(out.to_numpy()).all()


def test_preprocess_is_fitted_on_train_only(data):
    X, _ = data
    train, test = X.iloc[:150], X.iloc[150:]
    prep = Preprocessor().fit(train)
    out = prep.transform(test)
    assert list(out.columns) == prep.columns
    assert out.shape == test.shape


def test_derived_phenotype_matches_rule():
    pcs = [3, 3, 2, 4]
    pits = [2, 1, 5, 5]
    pro = [3, 5, 5, 2]
    assert derive_cpspf(pcs, pits, pro).tolist() == [1, 0, 0, 0]


def test_feature_selection_returns_k_names(data):
    X, y = data
    features, ranking = select_top_features(X, y, k=6, folds=3)
    assert len(features) == 6
    assert len(ranking) == X.shape[1]
    assert set(features).issubset(set(X.columns))


def test_point_metrics_uses_95_percent_specificity():
    rng = np.random.default_rng(SEED)
    y = np.r_[np.zeros(100), np.ones(100)]
    prob = np.r_[rng.normal(0.0, 1.0, 100), rng.normal(0.8, 1.0, 100)]
    prob = np.clip(prob, 0, 1)
    metrics = point_metrics(y, prob)
    assert 0.6 < metrics["AUROC"] < 0.95
    # with 100 negatives the false-positive rate grid is 0.01, so the reported
    # operating point lands within one step of the targeted 0.05
    assert 0.93 <= metrics["Specificity"] <= 0.96
    assert 0.0 <= metrics["Sensitivity"] <= 1.0


def test_point_metrics_stay_within_unit_interval():
    rng = np.random.default_rng(SEED)
    y = rng.integers(0, 2, 200)
    prob = rng.uniform(0, 1, 200)
    metrics = point_metrics(y, prob)
    for name, value in metrics.items():
        assert 0.0 <= value <= 1.0, name


def test_summarise_handles_constant_metric():
    table = pd.DataFrame({"AUROC": [0.8, 0.82, 0.79], "Specificity": [0.95, 0.95, 0.95]})
    summary = summarise(table)
    assert summary.loc["Specificity", "ci_low"] == summary.loc["Specificity", "ci_high"] == 0.95
    assert summary.loc["AUROC", "ci_low"] < summary.loc["AUROC", "mean"] < summary.loc["AUROC", "ci_high"]


def test_model_zoo_returns_the_five_compared_estimators():
    from painmodel.models import build_models

    models = build_models()
    assert list(models) == ["LR", "RF", "NN", "SVM", "XGB"]
    assert models["XGB"].get_params()["n_estimators"] == 500


def test_make_search_wraps_only_configured_models():
    from sklearn.model_selection import GridSearchCV

    from painmodel.models import build_models, make_search

    estimator = build_models()["LR"]
    assert make_search(estimator, "LR", param_grid={}) is estimator
    assert isinstance(make_search(estimator, "LR"), GridSearchCV)


def test_compare_models_tunes_inside_each_fold(data):
    from painmodel.models import build_models

    X, y = data
    features, _ = select_top_features(X, y, k=6, folds=3)
    subset = {"LR": build_models()["LR"]}
    grid = {"LR": {"C": [0.01, 1.0]}}

    table = compare_models(X[features], y, models=subset, folds=3, param_grid=grid)
    best = table.attrs["best_params"]
    assert set(best) == {(fold, "LR") for fold in range(3)}
    assert all(params["C"] in {0.01, 1.0} for params in best.values())


def test_compare_models_uses_identical_splits(data):
    from painmodel.models import build_models

    X, y = data
    features, _ = select_top_features(X, y, k=6, folds=3)
    subset = {name: est for name, est in build_models().items() if name in {"LR", "XGB"}}

    table = compare_models(X[features], y, models=subset, folds=3, param_grid={})
    assert table.index.names == ["fold", "model"]
    assert set(table.index.get_level_values("model")) == {"LR", "XGB"}
    assert METRICS.issubset(table.columns)

    summary = summarise_models(table)
    assert ("XGB", "AUROC") in summary.index
    assert set(summary.columns) == {"mean", "ci_low", "ci_high"}


def test_cross_validate_and_bundle_roundtrip(data, tmp_path):
    X, y = data
    features, _ = select_top_features(X, y, k=6, folds=3)
    X = X[features]

    table = cross_validate(X, y, folds=3, n_estimators=40)
    assert METRICS.issubset(table.columns)
    assert table["AUROC"].between(0, 1).all()
    assert summarise(table).shape[0] == len(METRICS)

    prep = Preprocessor().fit(X)
    X_prep = prep.transform(X)
    model = fit_calibrated(X_prep, y, n_estimators=40)
    prob = predict_proba(model, X_prep)
    assert prob.shape == (len(y),)
    assert ((prob >= 0) & (prob <= 1)).all()

    path = tmp_path / "model.pkl"
    save_bundle(path, model, prep, features)
    bundle = load_bundle(path)
    assert bundle["features"] == features
    again = predict_proba(bundle["model"], bundle["preprocessor"].transform(X))
    assert np.allclose(prob, again)
