"""Shared fixtures. The synthetic file mimics the UCI layout (full decay grid
x 9 speeds = 11,934 rows, 18 space-separated columns in scientific notation)
so tests run without the real dataset."""

import itertools
import os

import numpy as np
import pandas as pd
import pytest

from turbinecheck.data import COLUMNS, KMC_GRID, KMT_GRID, SPEED_GRID


def make_synthetic(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = list(itertools.product(KMC_GRID, KMT_GRID, SPEED_GRID))
    rng.shuffle(rows)  # file order should not matter to the split
    kmc, kmt, v = (np.array(x) for x in zip(*rows))
    n = len(rows)
    data = {c: rng.normal(size=n) for c in COLUMNS}
    data["v"] = v.astype(float)
    data["lp"] = v / 3.0
    data["kMc"], data["kMt"] = kmc, kmt
    return pd.DataFrame(data)[COLUMNS]


@pytest.fixture(scope="session")
def synthetic_file(tmp_path_factory):
    df = make_synthetic()
    path = tmp_path_factory.mktemp("data") / "data.txt"
    np.savetxt(path, df.to_numpy(), fmt="%.7e", delimiter="   ")
    return path


@pytest.fixture(scope="session")
def real_file():
    p = os.environ.get("TURBINECHECK_DATA")
    if not p or not os.path.isfile(p):
        pytest.skip("TURBINECHECK_DATA not set; real-data checks skipped")
    return p
