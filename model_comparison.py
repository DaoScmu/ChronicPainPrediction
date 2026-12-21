import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import xgboost
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_NAMES = ("LR", "RF", "NN", "SVM", "XGBoost")
PROJECT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    target: str = "CPSPF"
    outer_folds: int = 5
    inner_folds: int = 5
    iterations: int = 30
    seed: int = 42
    jobs: int = 2
    models: tuple = MODEL_NAMES


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_data(features_path, labels_path, target):
    features = pd.read_csv(features_path, index_col="Line")
    labels = pd.read_csv(labels_path, index_col="Line")
    if not features.index.is_unique or not labels.index.is_unique:
        raise ValueError("Input Line indices must be unique")
    if not features.index.equals(labels.index):
        raise ValueError("Feature and label indices must match in the same order")
    if target not in labels:
        raise ValueError(f"Target {target} is missing")
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
        raise ValueError("All input features must be numeric")
    if np.isinf(features.to_numpy()).any():
        raise ValueError("Input features contain infinity")
    labels = labels[target]
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError(f"{target} must contain both binary labels without missing values")
    return features, labels.astype(int)


def make_model(name, seed):
    if name == "LR":
        estimator = LogisticRegression(max_iter=2000, random_state=seed)
        parameters = {
            "model__C": loguniform(1e-4, 1e4),
            "model__class_weight": [None, "balanced"],
        }
    elif name == "RF":
        estimator = RandomForestClassifier(n_jobs=1, random_state=seed)
        parameters = {
            "model__n_estimators": [100, 150, 300, 500, 800],
            "model__max_depth": [None, 3, 5, 10, 20, 30, 40],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 5, 10, 20],
            "model__max_features": ["sqrt", "log2", 0.3, 0.5, 1.0],
            "model__class_weight": [None, "balanced"],
        }
    elif name == "NN":
        estimator = MLPClassifier(max_iter=300, early_stopping=True, random_state=seed)
        parameters = {
            "model__hidden_layer_sizes": [
                (20,), (30,), (60,), (100,), (200,), (30, 15), (60, 30),
                (100, 50), (100, 50, 25),
            ],
            "model__alpha": loguniform(1e-6, 20),
            "model__learning_rate_init": loguniform(1e-5, 3e-2),
        }
    elif name == "SVM":
        estimator = SVC(kernel="rbf", probability=False, random_state=seed)
        parameters = {
            "model__C": loguniform(1e-4, 1e3),
            "model__gamma": loguniform(1e-5, 2),
            "model__class_weight": [None, "balanced"],
        }
    elif name == "XGBoost":
        estimator = XGBClassifier(
            objective="binary:logistic", tree_method="hist", n_jobs=1, random_state=seed
        )
        parameters = {
            "model__n_estimators": [100, 300, 500, 800],
            "model__max_depth": [1, 2, 3, 4, 5, 6, 7],
            "model__learning_rate": loguniform(0.005, 0.3),
            "model__subsample": [0.5, 0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.5, 0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 5, 10, 15],
            "model__gamma": [0, 1, 3, 5],
            "model__reg_lambda": loguniform(0.01, 100),
            "model__reg_alpha": [0, 0.01, 0.1, 1, 10],
            "model__scale_pos_weight": [1, 2, 3, 6, 10, 15],
        }
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="mean", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    ), parameters


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    return value


def fit_fold(features, labels, name, fold, train, test, settings):
    seed = settings.seed + fold
    model, parameters = make_model(name, seed)
    inner = StratifiedKFold(n_splits=settings.inner_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        model,
        parameters,
        n_iter=settings.iterations,
        scoring="roc_auc",
        cv=inner,
        n_jobs=settings.jobs,
        pre_dispatch=settings.jobs,
        random_state=seed,
        refit=True,
        error_score="raise",
        return_train_score=False,
    )
    started = time.monotonic()
    with joblib.parallel_backend("loky", inner_max_num_threads=1):
        search.fit(features.iloc[train], labels.iloc[train])
    estimator = search.best_estimator_
    if name == "SVM":
        estimator = clone(estimator).set_params(model__probability=True)
        estimator.fit(features.iloc[train], labels.iloc[train])
    probabilities = estimator.predict_proba(features.iloc[test])[:, 1]
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"{name} fold {fold} produced invalid probabilities")
    truth = labels.iloc[test].to_numpy()
    candidates = [
        {
            "parameters": json_value(params),
            "mean_inner_auc": float(mean),
            "std_inner_auc": float(std),
            "rank": int(rank),
        }
        for params, mean, std, rank in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            search.cv_results_["rank_test_score"],
        )
    ]
    return {
        "model": name,
        "fold": fold,
        "elapsed_seconds": time.monotonic() - started,
        "train_count": len(train),
        "test_count": len(test),
        "best_parameters": json_value(search.best_params_),
        "best_inner_auc": float(search.best_score_),
        "candidates": candidates,
        "test_indices": test.tolist(),
        "truth": truth.tolist(),
        "probabilities": probabilities.tolist(),
        "auc": float(roc_auc_score(truth, probabilities)),
        "average_precision": float(average_precision_score(truth, probabilities)),
        "brier": float(brier_score_loss(truth, probabilities)),
    }


def summarize(features, labels, output, settings):
    summaries = []
    predictions = pd.DataFrame({"row_position": np.arange(len(labels)), "truth": labels.to_numpy()})
    folds = []
    fold_predictions = {}
    for model in settings.models:
        probabilities = np.full(len(labels), np.nan)
        seen = np.zeros(len(labels), dtype=int)
        model_folds = []
        for fold in range(1, settings.outer_folds + 1):
            path = output / "folds" / f"{model}_fold{fold}.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            indices = np.asarray(result["test_indices"], dtype=int)
            truth = np.asarray(result["truth"], dtype=int)
            if not np.array_equal(labels.iloc[indices].to_numpy(), truth):
                raise ValueError(f"Saved labels do not match for {model} fold {fold}")
            probabilities[indices] = result["probabilities"]
            seen[indices] += 1
            model_folds.append(result)
            folds.append(
                {
                    "model": model,
                    "fold": fold,
                    "auc": result["auc"],
                    "average_precision": result["average_precision"],
                    "brier": result["brier"],
                    "best_inner_auc": result["best_inner_auc"],
                    "best_parameters": json.dumps(result["best_parameters"], ensure_ascii=False),
                }
            )
        if not np.all(seen == 1) or not np.isfinite(probabilities).all():
            raise ValueError(f"Out-of-fold predictions for {model} are incomplete or duplicated")
        predictions[model] = probabilities
        summary = {"model": model}
        for metric in ("auc", "average_precision", "brier"):
            values = [item[metric] for item in model_folds]
            summary[f"{metric}_fold_mean"] = float(np.mean(values))
            summary[f"{metric}_fold_sd"] = float(np.std(values, ddof=1))
        summary["auc_pooled_oof"] = float(roc_auc_score(labels, probabilities))
        summary["average_precision_pooled_oof"] = float(average_precision_score(labels, probabilities))
        summary["brier_pooled_oof"] = float(brier_score_loss(labels, probabilities))
        summaries.append(summary)
        fold_predictions[model] = model_folds

    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(folds).to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    plot_results(labels.to_numpy(), predictions, fold_predictions, output, settings)


def plot_results(truth, predictions, fold_predictions, output, settings):
    fig, axis = plt.subplots(figsize=(7, 6))
    base_fpr = np.linspace(0, 1, 101)
    for name in settings.models:
        curves = []
        scores = []
        for result in fold_predictions[name]:
            fpr, tpr, _ = roc_curve(result["truth"], result["probabilities"])
            interpolated = np.interp(base_fpr, fpr, tpr)
            interpolated[0], interpolated[-1] = 0.0, 1.0
            curves.append(interpolated)
            scores.append(result["auc"])
        axis.plot(base_fpr, np.mean(curves, axis=0), label=f"{name} (mean fold AUC {np.mean(scores):.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{settings.target}: mean outer-fold ROC")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "roc_mean_folds.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    for name in settings.models:
        probability = predictions[name].to_numpy()
        fpr, tpr, _ = roc_curve(truth, probability)
        axis.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(truth, probability):.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title=f"{settings.target}: pooled out-of-fold ROC")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "roc_oof.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    for name in settings.models:
        probability = predictions[name].to_numpy()
        precision, recall, _ = precision_recall_curve(truth, probability)
        axis.plot(recall, precision, label=f"{name} (AP {average_precision_score(truth, probability):.3f})")
    axis.axhline(truth.mean(), color="black", linestyle="--", linewidth=1, label="Prevalence")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"{settings.target}: pooled out-of-fold precision-recall")
    axis.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "precision_recall_oof.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    for name in settings.models:
        fraction, mean = calibration_curve(truth, predictions[name], n_bins=5, strategy="quantile")
        axis.plot(mean, fraction, marker="o", label=name)
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title=f"{settings.target}: pooled out-of-fold calibration")
    axis.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "calibration_oof.pdf")
    plt.close(fig)


def outside_code_directory(path):
    resolved = Path(path).resolve()
    if resolved == PROJECT or PROJECT in resolved.parents:
        raise ValueError(f"Output must be outside the code directory: {resolved}")
    return resolved


def run_experiment(features_path, labels_path, output, settings, resume=False, feature_names=None, metadata=None):
    if settings.outer_folds < 2 or settings.inner_folds < 2 or settings.iterations < 1 or settings.jobs < 1:
        raise ValueError("Fold counts must be at least 2; iterations and jobs must be positive")
    if not settings.models or len(set(settings.models)) != len(settings.models):
        raise ValueError("Models must be nonempty and unique")
    if any(model not in MODEL_NAMES for model in settings.models):
        raise ValueError("Unknown model in settings")
    features_path, labels_path = Path(features_path), Path(labels_path)
    output = outside_code_directory(output)
    features, labels = load_data(features_path, labels_path, settings.target)
    if feature_names is not None:
        if not feature_names or len(set(feature_names)) != len(feature_names):
            raise ValueError("Selected feature names must be nonempty and unique")
        missing = [name for name in feature_names if name not in features.columns]
        if missing:
            raise ValueError(f"Selected features are missing from the input: {missing}")
        features = features.loc[:, feature_names]
    if labels.value_counts().min() < settings.outer_folds:
        raise ValueError("Insufficient samples in a target class for outer cross-validation")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = {
        "settings": json_value(asdict(settings)),
        "feature_sha256": file_hash(features_path),
        "label_sha256": file_hash(labels_path),
        "script_sha256": file_hash(Path(__file__)),
        "feature_columns": features.columns.tolist(),
        "metadata": metadata or {},
        "feature_count": int(features.shape[1]),
        "sample_count": int(features.shape[0]),
        "positive_count": int(labels.sum()),
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "xgboost": xgboost.__version__,
            "joblib": joblib.__version__,
        },
    }
    if manifest_path.exists():
        if not resume:
            raise FileExistsError("Output already exists; use --resume to continue the same experiment")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Cannot resume: data, code, settings, or environment differ from the manifest")
    else:
        if any(output.iterdir()):
            raise FileExistsError("Output directory is not empty and has no matching manifest")
        atomic_json(manifest_path, manifest)
    (output / "folds").mkdir(exist_ok=True)
    outer = StratifiedKFold(n_splits=settings.outer_folds, shuffle=True, random_state=settings.seed)
    splits = list(outer.split(features, labels))
    for fold, (train, test) in enumerate(splits, start=1):
        if labels.iloc[train].value_counts().min() < settings.inner_folds:
            raise ValueError(f"Insufficient samples for inner cross-validation in outer fold {fold}")
        for model in settings.models:
            path = output / "folds" / f"{model}_fold{fold}.json"
            if path.exists():
                print(f"Skipping completed {model} fold {fold}", flush=True)
                continue
            print(f"Starting {model} fold {fold}/{settings.outer_folds}", flush=True)
            result = fit_fold(features, labels, model, fold, train, test, settings)
            atomic_json(path, result)
            print(
                f"Completed {model} fold {fold}: AUC={result['auc']:.3f}, "
                f"seconds={result['elapsed_seconds']:.1f}",
                flush=True,
            )
    summarize(features, labels, output, settings)
    print(f"Finished. Results: {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Nested cross-validation for model comparison.")
    parser.add_argument("--features", type=Path, required=True, help="Preprocessed feature CSV")
    parser.add_argument("--labels", type=Path, required=True, help="Binary outcome CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output directory outside the code directory")
    parser.add_argument("--target", choices=("CPSPF", "PCS", "PITS", "PRO"), default="CPSPF")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Continue a matching interrupted experiment")
    args = parser.parse_args()
    run_experiment(
        args.features,
        args.labels,
        args.output,
        Settings(target=args.target, iterations=args.iterations, jobs=args.jobs),
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
