"""Channel selection and condition indicators.

Indicators use a 3-point window over ship speed within each decay pair (the
pair's 9 steady-state rows sorted by speed). This is a window over operating
points, not a physical time window; it is a stated simplification. Indicators
only use rows of the same decay pair, so they cannot leak information across
the train/test split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import INPUTS, TARGETS

#: Operating-point settings, not measurements.
SETTINGS = ["lp", "v"]
WINDOW = 3


def select_channels(train: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Measured channels worth using, decided on training rows only.

    Drops channels that are constant in training data and channels that are an
    exact copy of an earlier channel. Returns (kept, {dropped: reason}).
    """
    kept, dropped = [], {}
    for c in INPUTS:
        if c in SETTINGS:
            continue
        col = train[c].to_numpy()
        if np.ptp(col) == 0:
            dropped[c] = f"constant ({col[0]:g}) in training data"
            continue
        dup = next((k for k in kept if np.array_equal(train[k].to_numpy(), col)), None)
        if dup:
            dropped[c] = f"identical to {dup}"
            continue
        kept.append(c)
    return kept, dropped


def _window_slope(v: np.ndarray, y: np.ndarray) -> float:
    if len(v) < 2:
        return np.nan
    vc = v - v.mean()
    return float((vc * (y - y.mean())).sum() / (vc**2).sum())


def indicators_for_series(v: np.ndarray, y: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Rolling mean, rolling std (ddof=1) and slope dy/dv over a centred window.

    ``v`` must be sorted ascending. At the ends the window is truncated to the
    available points (2 for a 3-point window). Returns an (n, 3) array.
    """
    v, y = np.asarray(v, float), np.asarray(y, float)
    if np.any(np.diff(v) <= 0):
        raise ValueError("v must be strictly increasing")
    h = window // 2
    out = np.empty((len(y), 3))
    for k in range(len(y)):
        lo, hi = max(0, k - h), min(len(y), k + h + 1)
        yy, vv = y[lo:hi], v[lo:hi]
        out[k] = (yy.mean(), yy.std(ddof=1) if len(yy) > 1 else 0.0, _window_slope(vv, yy))
    return out


def add_indicators(df: pd.DataFrame, channels: list[str], window: int = WINDOW) -> pd.DataFrame:
    """Return a copy of ``df`` with ``<ch>_rmean``, ``<ch>_rstd``, ``<ch>_trend`` columns."""
    out = df.copy()
    new = {f"{c}_{s}": np.empty(len(df)) for c in channels for s in ("rmean", "rstd", "trend")}
    for _, g in df.groupby(TARGETS, sort=False):
        g = g.sort_values("v")
        pos = df.index.get_indexer(g.index)
        for c in channels:
            ind = indicators_for_series(g["v"].to_numpy(), g[c].to_numpy(), window)
            new[f"{c}_rmean"][pos], new[f"{c}_rstd"][pos], new[f"{c}_trend"][pos] = ind.T
    return out.assign(**new)


def feature_columns(channels: list[str]) -> list[str]:
    return SETTINGS + channels + [f"{c}_{s}" for c in channels for s in ("rmean", "rstd", "trend")]
