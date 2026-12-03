"""Z-score anomaly baseline and ridge regression model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGETS

ALPHAS = np.logspace(-6, 3, 19)


@dataclass
class ZScoreBaseline:
    """Flag a row when any channel's z-score exceeds ``threshold``.

    Mean and std are fitted on a healthy reference taken from training rows
    only (decay pairs with kMc >= ``kmc_ref`` and kMt >= ``kmt_ref``), separately
    for each ship speed, because every channel moves far more with operating
    point than with decay. A row is flagged when it departs from healthy
    behaviour at its own speed.
    """

    channels: list[str]
    threshold: float = 3.0
    kmc_ref: float = 0.995
    kmt_ref: float = 0.9975

    def reference(self, train: pd.DataFrame) -> pd.DataFrame:
        return train[(train["kMc"] >= self.kmc_ref) & (train["kMt"] >= self.kmt_ref)]

    def fit(self, train: pd.DataFrame) -> "ZScoreBaseline":
        ref = self.reference(train)
        if ref.empty:
            raise ValueError("no healthy reference rows in training data")
        self.n_ref_ = len(ref)
        g = ref.groupby("v")[self.channels]
        self.mean_ = g.mean()
        self.std_ = g.std(ddof=0).replace(0, np.nan)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        """Max absolute z-score across channels (the anomaly score)."""
        mu = self.mean_.loc[df["v"]].to_numpy()
        sd = self.std_.loc[df["v"]].to_numpy()
        z = (df[self.channels].to_numpy() - mu) / sd
        return np.nanmax(np.abs(z), axis=1)

    def flag(self, df: pd.DataFrame) -> np.ndarray:
        return self.score(df) > self.threshold


def ridge_pipeline(alpha: float = 1.0) -> Pipeline:
    """Standardiser + ridge; the scaler is fitted inside the pipeline (train rows only)."""
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def fit_ridge(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> GridSearchCV:
    """Choose alpha by grouped CV on training data (folds never split a decay pair)."""
    search = GridSearchCV(
        ridge_pipeline(),
        {"ridge__alpha": ALPHAS},
        cv=GroupKFold(n_splits=n_splits),
        scoring="neg_mean_absolute_error",
    )
    search.fit(X, y, groups=groups)
    return search


def pair_groups(df: pd.DataFrame) -> np.ndarray:
    return df.groupby(TARGETS, sort=True).ngroup().to_numpy()
