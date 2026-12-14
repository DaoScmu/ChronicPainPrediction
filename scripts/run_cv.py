"""Cross-validated evaluation.

Example
-------
    python scripts/run_cv.py --x datas/synth_X.csv --y datas/synth_y.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from painmodel.config import CV_FOLDS, PARAM_GRID, TOP_K  # noqa: E402
from painmodel.data import get_target, load_frames  # noqa: E402
from painmodel.evaluate import cross_validate, summarise  # noqa: E402
from painmodel.features import select_top_features  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Cross-validated CPSP prediction metrics.")
    parser.add_argument("--x", default="datas/synth_X.csv", help="feature table (csv)")
    parser.add_argument("--y", default="datas/synth_y.csv", help="label table (csv)")
    parser.add_argument("--target", default="CPSPF", help="label column")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="0 keeps all features")
    parser.add_argument("--folds", type=int, default=CV_FOLDS)
    parser.add_argument("--method", default="sigmoid", choices=["sigmoid", "isotonic"])
    parser.add_argument("--tune", action="store_true",
                        help="grid-search the classifier inside every fold (see PARAM_GRID)")
    parser.add_argument("--out", default="out/cv_metrics.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    X, y_frame = load_frames(args.x, args.y)
    y = get_target(y_frame, args.target)

    if args.top_k:
        features, ranking = select_top_features(X, y, k=args.top_k, folds=args.folds)
        X = X[features]
        Path("out").mkdir(exist_ok=True)
        Path("out/selected_features.txt").write_text("\n".join(features))
        ranking.round(3).to_csv("out/shap_ranking.csv", header=["importance"])
        print(f"selected {len(features)} features -> out/selected_features.txt")

    table = cross_validate(X, y, folds=args.folds, method=args.method,
                           param_grid=PARAM_GRID if args.tune else None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out)
    print("\nper-fold metrics")
    print(table.round(3).to_string())
    print("\nsummary (mean, 95% CI)")
    print(summarise(table).to_string())


if __name__ == "__main__":
    main()
