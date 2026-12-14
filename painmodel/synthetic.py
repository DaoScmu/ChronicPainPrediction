"""Synthetic data generator.

Clinical data cannot be redistributed with this repository, so the pipeline ships
with a generator that mimics the schema, missingness and label prevalence well
enough to run every script end-to-end. It carries no clinical information and
must not be used for any inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import SEED

COLUMNS_FILE = Path(__file__).with_name("columns.txt")

# Plausible ranges for the variables that drive the simulated risk.
RANGES = {
    "preNRS": (0, 10),
    "%time": (0, 100),
    "oMinpain": (0, 10),
    "rrME": (0, 200),
    "SurgeryType": (0, 6),
    "ioRmfntnlDose": (0, 5000),
    "Intrfr Outbed": (0, 10),
    "Min": (30, 600),
    "Intrf sleep": (0, 10),
    "ioMEProph": (0, 40),
    "BMI": (17, 40),
    "Drowsiness": (0, 10),
    "age": (18, 90),
    "wME": (0, 300),
    "Dizziness": (0, 10),
    "Relief": (0, 10),
    "Nausea": (0, 10),
    "ioMEAcuteDose": (0, 100),
    "ioRaType": (0, 5),
    "baME": (0, 100),
}

# Columns with noticeable missingness in the source cohort.
MISSING_RATE = {
    "ioRmfntnlDose": 0.25,
    "ioMEAcuteDose": 0.24,
    "Min": 0.21,
    "Intrfr Outbed": 0.19,
    "ioMEProph": 0.17,
    "rrME": 0.12,
    "wME": 0.10,
}


def read_schema(path: Path | str = COLUMNS_FILE) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def make_synthetic(n: int = 600, seed: int = SEED, columns: list[str] | None = None):
    """Return (X, y) with a feature table and the four phenotype scores."""
    columns = columns or read_schema()
    rng = np.random.default_rng(seed)

    X = pd.DataFrame(index=pd.Index(np.arange(1, n + 1), name="Line"))
    for col in columns:
        if col in RANGES:
            low, high = RANGES[col]
            draw = rng.normal((low + high) / 2, (high - low) / 6, n)
            X[col] = np.clip(np.round(draw, 1), low, high)
        else:
            X[col] = rng.integers(0, 2, n)

    def standardise(series: pd.Series) -> pd.Series:
        values = series.to_numpy(dtype=float)
        return pd.Series((values - np.nanmean(values)) / np.nanstd(values), index=series.index)

    # Latent pain severity driven by the predictors, standardised to unit variance.
    latent = (
        0.60 * standardise(X["preNRS"])
        + 0.45 * standardise(X["%time"])
        + 0.50 * standardise(X["oMinpain"])
        + 0.35 * standardise(X["Intrfr Outbed"])
        + 0.30 * standardise(X["Nausea"])
        - 0.25 * standardise(X["Relief"])
        + 0.90 * rng.normal(0, 1, n)
    )
    severity = (latent - latent.mean()) / latent.std()

    # Intercepts are calibrated so the joint CPSP prevalence is about 10%.
    def score(intercept: float, slope: float) -> np.ndarray:
        raw = intercept + slope * severity + rng.normal(0, 1.0, n)
        return np.clip(np.round(raw), 0, 10).astype(int)

    y = pd.DataFrame({
        "PCS": score(0.0, 2.4),
        "PITS": score(0.2, 2.0),
        "PRO": score(-0.1, 2.4),
    }, index=X.index)
    y["CPSPF"] = ((y["PCS"] >= 3) & (y["PITS"] >= 2) & (y["PRO"] >= 3)).astype(int)

    for col, rate in MISSING_RATE.items():
        if col in X.columns:
            mask = rng.random(n) < rate
            X.loc[mask, col] = np.nan

    return X, y
