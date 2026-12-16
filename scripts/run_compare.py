"""Head-to-head comparison of the five classifiers.

By default the comparison runs on all candidate predictors, before any SHAP
shortlist exists; pass ``--top-k`` to compare on the shortlist instead.

Example
-------
    python scripts/run_compare.py --x datas/synth_X.csv --y datas/synth_y.csv
    python scripts/run_compare.py --x datas/my.csv --y datas/myy.csv --top-k 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from painmodel.config import CV_FOLDS  # noqa: E402
from painmodel.data import get_target, load_frames  # noqa: E402
from painmodel.evaluate import compare_models, summarise_models  # noqa: E402
from painmodel.features import select_top_features  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Compare LR / RF / NN / SVM / XGB.")
    parser.add_argument("--x", default="datas/synth_X.csv", help="feature table (csv)")
    parser.add_argument("--y", default="datas/synth_y.csv", help="label table (csv)")
    parser.add_argument("--target", default="CPSPF")
    parser.add_argument("--top-k", type=int, default=0,
                        help="compare on the top-k SHAP-ranked features; 0 = all candidates")
    parser.add_argument("--folds", type=int, default=CV_FOLDS)
    parser.add_argument("--no-tune", action="store_true",
                        help="skip the inner grid search and use factory settings")
    parser.add_argument("--out", default="out/model_comparison.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    X, y_frame = load_frames(args.x, args.y)
    y = get_target(y_frame, args.target)

    if args.top_k:
        features, _ = select_top_features(X, y, k=args.top_k, folds=args.folds)
        X = X[features]
        Path("out").mkdir(exist_ok=True)
        Path("out/selected_features.txt").write_text("\n".join(features))
        print(f"features: {len(features)}")

    table = compare_models(X, y, folds=args.folds,
                           param_grid={} if args.no_tune else None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out)

    best = table.attrs.get("best_params") or {}
    if best:
        params = pd.DataFrame(
            [{"fold": fold, "model": model, **values} for (fold, model), values in best.items()]
        )
        params.to_csv(Path(args.out).with_name("best_params.csv"), index=False)
        print(f"\ntuned per fold: {len(params)} fits -> best_params.csv")

    summary = summarise_models(table)
    print("\nAUROC (mean, 95% CI) per model")
    for model, block in summary.groupby(level="model"):
        row = block.loc[(model, "AUROC")]
        print("  %-4s %.3f (%.3f-%.3f)" % (model, row["mean"], row["ci_low"], row["ci_high"]))

    pivot = summary["mean"].unstack("model")
    order = ["AUROC", "ACC", "F1", "Precision", "Sensitivity", "Specificity"]
    print("\nmean metrics (rows) by model (columns)")
    print(pivot.loc[order].to_string())
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
