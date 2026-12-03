import numpy as np
import pandas as pd
import pytest

from turbinecheck.data import load_dataset
from turbinecheck.features import add_indicators, indicators_for_series, select_channels
from turbinecheck.models import ZScoreBaseline, fit_ridge, pair_groups
from turbinecheck.split import lattice_split

V = np.arange(3.0, 28.0, 3.0)  # 9 speeds


def test_linear_series_indicators():
    y = 2.0 * V + 1.0
    ind = indicators_for_series(V, y)
    # interior: centred 3-point window
    assert np.allclose(ind[1:-1, 0], y[1:-1])            # mean = centre value
    assert np.allclose(ind[1:-1, 1], 6.0)                # std of (y-6, y, y+6), ddof=1
    assert np.allclose(ind[:, 2], 2.0)                   # slope dy/dv everywhere
    # ends: truncated 2-point window
    assert ind[0, 0] == pytest.approx((y[0] + y[1]) / 2)
    assert ind[0, 1] == pytest.approx(np.std(y[:2], ddof=1))


def test_constant_and_known_values():
    ind = indicators_for_series(V, np.full(9, 5.0))
    assert np.allclose(ind[:, 0], 5.0) and np.allclose(ind[:, 1], 0.0) and np.allclose(ind[:, 2], 0.0)
    y = np.array([1, 4, 2, 8, 5, 7, 3, 6, 9], float)
    ind = indicators_for_series(V, y)
    assert ind[3, 0] == pytest.approx((2 + 8 + 5) / 3)
    assert ind[3, 1] == pytest.approx(np.std([2, 8, 5], ddof=1))
    assert ind[3, 2] == pytest.approx(np.polyfit(V[2:5], y[2:5], 1)[0])


def test_unsorted_speed_rejected():
    with pytest.raises(ValueError):
        indicators_for_series(V[::-1], V)


def test_indicators_ignore_file_order_and_stay_in_pair(synthetic_file):
    df = load_dataset(synthetic_file)
    a = add_indicators(df, ["GTT"]).sort_values(["kMc", "kMt", "v"]).reset_index(drop=True)
    shuffled = df.sample(frac=1, random_state=3).reset_index(drop=True)
    b = add_indicators(shuffled, ["GTT"]).sort_values(["kMc", "kMt", "v"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    # changing another pair's data must not change this pair's indicators
    other = df.copy()
    mask = (other.kMc == 0.95) & (other.kMt == 0.975)
    other.loc[mask, "GTT"] += 100
    c = add_indicators(other, ["GTT"])
    keep = ~mask
    assert np.allclose(c.loc[keep, "GTT_rmean"], add_indicators(df, ["GTT"]).loc[keep, "GTT_rmean"])


def test_select_channels_drops_constant_and_duplicate(synthetic_file):
    df = load_dataset(synthetic_file)
    df["T1"] = 288.0
    df["Tp"] = df["Ts"]
    kept, dropped = select_channels(df)
    assert "T1" in dropped and "Tp" in dropped and "Ts" in kept
    assert "lp" not in kept and "v" not in kept


def test_zscore_fitted_on_training_healthy_rows_only(synthetic_file):
    df = load_dataset(synthetic_file)
    s = lattice_split(df)
    train, test = df.iloc[s.train_idx], df.iloc[s.test_idx]
    z = ZScoreBaseline(["GTT"]).fit(train)
    ref = train[(train.kMc >= 0.995) & (train.kMt >= 0.9975)]
    assert z.n_ref_ == len(ref)
    assert np.allclose(z.mean_["GTT"], ref.groupby("v")["GTT"].mean())
    assert z.score(test).shape == (len(test),)


def test_ridge_scaler_sees_training_rows_only(synthetic_file):
    df = load_dataset(synthetic_file)
    s = lattice_split(df)
    train = df.iloc[s.train_idx]
    X, y = train[["GTT", "GTn"]].to_numpy(), train[["kMc", "kMt"]].to_numpy()
    model = fit_ridge(X, y, pair_groups(train), n_splits=3).best_estimator_
    assert np.allclose(model.named_steps["scale"].mean_, X.mean(axis=0))
