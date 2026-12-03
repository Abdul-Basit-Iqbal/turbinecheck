import numpy as np
import pytest

from turbinecheck.data import KMC_GRID, KMT_GRID, load_dataset
from turbinecheck.split import (
    check_no_overlap, lattice_split, lattice_test_pairs, random_split,
)


@pytest.fixture(scope="module")
def df(synthetic_file):
    return load_dataset(synthetic_file)


def test_lattice_no_overlap(df):
    s = lattice_split(df)
    info = check_no_overlap(df, s)
    assert info["overlap_pairs"] == 0
    assert info["test_pairs"] + info["train_pairs"] == 1326
    assert info["test_rows"] == 9 * info["test_pairs"]


def test_lattice_is_deterministic_and_spread():
    a, b = lattice_test_pairs(), lattice_test_pairs()
    assert a == b
    assert 0.18 < len(a) / 1326 < 0.22
    kmc_held = {c for c, _ in a}
    kmt_held = {t for _, t in a}
    assert kmc_held == set(KMC_GRID.tolist())   # every kMc value is tested
    assert kmt_held == set(KMT_GRID.tolist())   # every kMt value is tested
    held = set(a)
    step = 0.001
    for c, t in a:  # no two held-out pairs adjacent along either axis
        assert (round(c + step, 3), t) not in held
        assert (c, round(t + step, 3)) not in held


def test_lattice_ignores_row_order(df):
    shuffled = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    assert lattice_split(df).test_pairs == lattice_split(shuffled).test_pairs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_split_no_overlap_and_seeded(df, seed):
    s1, s2 = random_split(df, seed=seed), random_split(df, seed=seed)
    assert s1.test_pairs == s2.test_pairs
    check_no_overlap(df, s1)


def test_overlap_is_detected(df):
    s = lattice_split(df)
    leaked = type(s)(np.append(s.train_idx, s.test_idx[0]), s.test_idx, s.test_pairs, s.method)
    with pytest.raises(AssertionError):
        check_no_overlap(df, leaked)
