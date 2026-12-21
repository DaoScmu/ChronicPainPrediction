import argparse
import json
import sys
from pathlib import Path

from model_comparison import atomic_json, file_hash, load_data, make_model, outside_code_directory, plt

import numpy as np
import pandas as pd
import shap
import xgboost
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.model_selection import StratifiedKFold


def cross_validated_contributions(features_path, labels_path, comparison, target):
    features, labels = load_data(features_path, labels_path, target)
    comparison = Path(comparison)
    manifest = json.loads((comparison / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["settings"]
    if settings["target"] != target or "XGBoost" not in settings["models"]:
        raise ValueError("Comparison must contain XGBoost results for the requested target")
    if manifest["feature_sha256"] != file_hash(Path(features_path)):
        raise ValueError("Feature data differs from the comparison run")
    if manifest["label_sha256"] != file_hash(Path(labels_path)):
        raise ValueError("Label data differs from the comparison run")
    if manifest["feature_count"] != features.shape[1]:
        raise ValueError("SHAP explanations require a full-feature model comparison")
    if "feature_columns" in manifest and manifest["feature_columns"] != features.columns.tolist():
        raise ValueError("Feature column order differs from the comparison run")
    saved_xgb = manifest["versions"]["xgboost"]
    if xgboost.__version__ != saved_xgb:
        raise ValueError(f"XGBoost version must match the comparison run: {saved_xgb}")
    values = np.full(features.shape, np.nan)
    seen = np.zeros(len(features), dtype=int)
    outer = StratifiedKFold(
        n_splits=settings["outer_folds"], shuffle=True, random_state=settings["seed"]
    )
    for fold, (train, test) in enumerate(outer.split(features, labels), start=1):
        path = comparison / "folds" / f"XGBoost_fold{fold}.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["model"] != "XGBoost" or result["fold"] != fold:
            raise ValueError(f"Incorrect checkpoint identity: {path}")
        if not np.array_equal(test, result["test_indices"]):
            raise ValueError(f"Comparison split differs in fold {fold}")
        if not np.array_equal(labels.iloc[test].to_numpy(), result["truth"]):
            raise ValueError(f"Comparison labels differ in fold {fold}")
        model, _ = make_model("XGBoost", settings["seed"] + fold)
        model.set_params(**result["best_parameters"])
        model.fit(features.iloc[train], labels.iloc[train])
        predicted = model.predict_proba(features.iloc[test])[:, 1]
        if not np.allclose(predicted, result["probabilities"], rtol=1e-5, atol=1e-7):
            raise ValueError(
                f"Refitted predictions do not match fold {fold}; check the comparison code and environment"
            )
        transformed = model[:-1].transform(features.iloc[test])
        matrix = xgboost.DMatrix(transformed)
        booster = model.named_steps["model"].get_booster()
        contributions = booster.predict(matrix, pred_contribs=True)
        margin = booster.predict(matrix, output_margin=True)
        if contributions.shape != (len(test), features.shape[1] + 1):
            raise ValueError(f"Unexpected SHAP contribution shape in fold {fold}: {contributions.shape}")
        if not np.allclose(contributions.sum(axis=1), margin, rtol=1e-4, atol=1e-4):
            raise ValueError(f"SHAP contributions do not sum to the model margin in fold {fold}")
        values[test] = contributions[:, :-1]
        seen[test] += 1
        print(f"Explained XGBoost fold {fold}/{settings['outer_folds']}", flush=True)
    if not np.all(seen == 1) or not np.isfinite(values).all():
        raise ValueError("SHAP values are incomplete or not finite")
    return features, values


def feature_names(features, mapping_path):
    if mapping_path is None:
        return {name: name for name in features.columns}
    mapping = pd.read_csv(mapping_path)
    if not {"Features", "Fullname"}.issubset(mapping.columns):
        raise ValueError("Feature mapping must contain Features and Fullname columns")
    if mapping["Features"].duplicated().any() or mapping[["Features", "Fullname"]].isna().any().any():
        raise ValueError("Feature mapping contains duplicate keys or missing values")
    names = dict(zip(mapping["Features"], mapping["Fullname"]))
    missing = [name for name in features.columns if name not in names]
    if missing:
        print(f"Feature mapping omits {len(missing)} columns; original names will be used", file=sys.stderr)
    return {name: names.get(name, name) for name in features.columns}


def generate_explanations(features, values, names, output, target, provenance):
    output = outside_code_directory(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Explanation output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    importance = np.mean(np.abs(values), axis=0)
    order = np.argsort(importance)[::-1][:20]
    ranking = pd.DataFrame(
        {
            "rank": np.arange(1, len(order) + 1),
            "feature": features.columns[order],
            "display_name": [names[features.columns[i]] for i in order],
            "mean_absolute_shap": importance[order],
        }
    )
    ranking_path = output / "top20_features.csv"
    ranking.to_csv(ranking_path, index=False)
    atomic_json(output / "explanation_manifest.json", {**provenance, "ranking_sha256": file_hash(ranking_path)})
    np.random.seed(42)
    display_data = features.rename(columns=names)
    shap.summary_plot(values, display_data, max_display=20, plot_size=(15, 10), show=False)
    plt.title(target)
    plt.tight_layout()
    plt.savefig(output / "shap_summary.pdf")
    plt.close("all")
    with PdfPages(output / "shap_top20_dependence.pdf") as pdf:
        for index in order:
            feature = features.columns[index]
            x = features[feature].to_numpy()
            present = ~pd.isna(x)
            fig, axis = plt.subplots(figsize=(8, 6))
            points = axis.scatter(x[present], values[present, index], c=x[present])
            axis.set_xlabel(names[feature])
            axis.set_ylabel("SHAP value (model margin)")
            fig.colorbar(points, ax=axis)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved explanations to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Explain out-of-fold XGBoost models with SHAP values.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True, help="Full-feature model comparison output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", choices=("CPSPF", "PCS", "PITS", "PRO"), default="CPSPF")
    parser.add_argument("--display-names", type=Path, help="Optional CSV with Features and Fullname columns")
    args = parser.parse_args()
    output = outside_code_directory(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Explanation output directory is not empty: {output}")
    features, values = cross_validated_contributions(
        args.features, args.labels, args.comparison, args.target
    )
    generate_explanations(
        features,
        values,
        feature_names(features, args.display_names),
        output,
        args.target,
        {
            "target": args.target,
            "feature_sha256": file_hash(args.features),
            "label_sha256": file_hash(args.labels),
            "comparison_manifest_sha256": file_hash(args.comparison / "manifest.json"),
            "explanation_script_sha256": file_hash(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
