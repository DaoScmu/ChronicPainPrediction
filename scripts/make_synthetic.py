"""Write a synthetic dataset with the same schema as the study data.

Example
-------
    python scripts/make_synthetic.py --n 600 --outdir datas
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from painmodel.synthetic import make_synthetic  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic CPSP data.")
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", default="datas")
    args = parser.parse_args()

    X, y = make_synthetic(n=args.n, seed=args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    X.to_csv(outdir / "synth_X.csv")
    y.to_csv(outdir / "synth_y.csv")
    print(f"{X.shape[0]} rows x {X.shape[1]} features -> {outdir}/synth_X.csv")
    print(f"CPSP prevalence {y['CPSPF'].mean():.3f} -> {outdir}/synth_y.csv")


if __name__ == "__main__":
    main()
