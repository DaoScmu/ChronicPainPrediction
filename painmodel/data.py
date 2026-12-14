"""Data loading and preprocessing.

Preprocessing order is fixed and must be identical at training and inference
time: standardise first, then impute. ``StandardScaler`` ignores NaN when
computing the mean and variance, and the imputer is fitted on the standardised
scale, so missing values end up at the feature mean (zero after scaling).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def load_frames(x_path: str, y_path: str | None = None, index_col: str = "Line"):
    """Read the feature table and, optionally, the label table."""
    X = pd.read_csv(x_path, index_col=index_col)
    if y_path is None:
        return X, None
    y = pd.read_csv(y_path, index_col=index_col)
    return X, y


def derive_cpspf(pcs, pits, pro) -> pd.Series:
    """CPSP phenotype: PCS >= 3 and PITS >= 2 and PRO >= 3."""
    pcs, pits, pro = (np.asarray(v, dtype=float) for v in (pcs, pits, pro))
    return pd.Series(((pcs >= 3) & (pits >= 2) & (pro >= 3)).astype(int))


def get_target(y_frame: pd.DataFrame, name: str = "CPSPF") -> pd.Series:
    """Return the requested label column, deriving CPSP from the sub-scores if needed."""
    if name in y_frame.columns:
        return y_frame[name].astype(int)
    required = {"PCS", "PITS", "PRO"}
    if required.issubset(y_frame.columns):
        return derive_cpspf(y_frame["PCS"], y_frame["PITS"], y_frame["PRO"])
    raise KeyError(f"label '{name}' not found and cannot be derived from {list(y_frame.columns)}")


class Preprocessor:
    """Standardisation followed by mean imputation, with a fixed column order."""

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="mean")
        self.columns: list[str] = []

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.columns = list(X.columns)
        X = X[self.columns]
        self.scaler.fit(X)
        self.imputer.fit(pd.DataFrame(self.scaler.transform(X), columns=self.columns))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(np.asarray(X), columns=self.columns) if not isinstance(X, pd.DataFrame) else X[self.columns]
        scaled = pd.DataFrame(self.scaler.transform(X), columns=self.columns)
        return pd.DataFrame(self.imputer.transform(scaled), columns=self.columns)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)
