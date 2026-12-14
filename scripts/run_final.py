"""Train on all available data and export a deployable bundle.

Example
-------
    python scripts/run_final.py --x datas/synth_X.csv --y datas/synth_y.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from painmodel.config import PARAM_GRID, TOP_K  # noqa: E402
from painmodel.data import Preprocessor, get_target, load_frames  # noqa: E402
from painmodel.features import select_top_features  # noqa: E402
from painmodel.model import fit_calibrated, predict_proba, save_bundle  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Fit and export the final CPSP model.")
    parser.add_argument("--x", default="datas/synth_X.csv", help="feature table (csv)")
    parser.add_argument("--y", default="datas/synth_y.csv", help="label table (csv)")
    parser.add_argument("--target", default="CPSPF")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="0 keeps all features")
    parser.add_argument("--features-file", default="", help="reuse a saved feature list")
    parser.add_argument("--method", default="sigmoid", choices=["sigmoid", "isotonic"])
    parser.add_argument("--tune", action="store_true",
                        help="grid-search the classifier before calibration (see PARAM_GRID)")
    parser.add_argument("--out", default="models/model.pkl")
    return parser.parse_args()


def main():
    args = parse_args()
    X, y_frame = load_frames(args.x, args.y)
    y = get_target(y_frame, args.target)

    if args.features_file:
        features = Path(args.features_file).read_text().split()
    elif args.top_k:
        features, ranking = select_top_features(X, y, k=args.top_k)
        Path("out").mkdir(exist_ok=True)
        ranking.round(3).to_csv("out/shap_ranking.csv", header=["importance"])
    else:
        features = list(X.columns)

    X_sel = X[features]
    prep = Preprocessor().fit(X_sel)
    X_prep = prep.transform(X_sel)

    estimator = None
    if args.tune:
        from painmodel.model import build_classifier
        from painmodel.models import make_search

        estimator = make_search(build_classifier(), "XGB", PARAM_GRID).fit(X_prep, y).best_estimator_
        print(f"tuned          : {estimator.get_params()['n_estimators']} trees, "
              f"depth {estimator.get_params()['max_depth']}, "
              f"lr {estimator.get_params()['learning_rate']}")

    model = fit_calibrated(X_prep, y, method=args.method, estimator=estimator)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_bundle(args.out, model, prep, features)

    prob = predict_proba(model, X_prep)
    print(f"features       : {len(features)}")
    print(f"calibration    : {args.method}")
    print(f"predicted mean : {prob.mean():.4f}  range [{prob.min():.4f}, {prob.max():.4f}]")
    print(f"positive rate  : {y.mean():.4f}  (n={len(y)})")
    print(f"saved bundle   : {args.out}")


if __name__ == "__main__":
    main()
