"""Train/test split by decay state.

Every (kMc, kMt) pair is one decay state. A whole pair goes to either train or
test, never both, so the model is always scored on decay states it has not
seen. Rows are never split at random or by file order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import KMC_GRID, KMT_GRID, TARGETS

Pair = tuple[float, float]


@dataclass(frozen=True)
class GroupSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_pairs: tuple[Pair, ...]
    method: str

    def to_frame(self) -> pd.DataFrame:
        """Held-out pairs as a table, for writing to the outputs."""
        return pd.DataFrame(self.test_pairs, columns=TARGETS)


def lattice_test_pairs(step: int = 5, offset: int = 0) -> list[Pair]:
    """Fixed, evenly spread held-out pairs on the full decay grid.

    A pair with grid indices (i, j) (i over kMc, j over kMt) is held out when
    ``(i + 2*j + offset) % step == 0``. With ``step=5`` this holds out 1 in 5
    pairs on a diagonal lattice: every kMc and every kMt value appears in both
    train and test, and held-out pairs never sit next to each other along
    either axis. No randomness is involved.
    """
    pairs = []
    for i, c in enumerate(KMC_GRID):
        for j, t in enumerate(KMT_GRID):
            if (i + 2 * j + offset) % step == 0:
                pairs.append((float(c), float(t)))
    return pairs


def random_test_pairs(pairs: list[Pair], frac: float = 0.2, seed: int = 0) -> list[Pair]:
    """Seeded random sample of whole pairs (used for repeated-seed uncertainty)."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(frac * len(pairs))))
    pick = rng.choice(len(pairs), size=n, replace=False)
    return sorted(pairs[k] for k in pick)


def _pair_keys(df: pd.DataFrame) -> pd.Series:
    return pd.Series(list(zip(df["kMc"].round(3), df["kMt"].round(3))), index=df.index)


def split_by_pairs(df: pd.DataFrame, test_pairs: list[Pair], method: str = "custom") -> GroupSplit:
    keys = _pair_keys(df)
    wanted = {(round(c, 3), round(t, 3)) for c, t in test_pairs}
    is_test = keys.isin(wanted).to_numpy()
    present = sorted(set(keys[is_test]))
    return GroupSplit(
        train_idx=np.flatnonzero(~is_test),
        test_idx=np.flatnonzero(is_test),
        test_pairs=tuple(present),
        method=method,
    )


def lattice_split(df: pd.DataFrame, step: int = 5, offset: int = 0) -> GroupSplit:
    return split_by_pairs(df, lattice_test_pairs(step, offset), method=f"lattice(step={step},offset={offset})")


def random_split(df: pd.DataFrame, frac: float = 0.2, seed: int = 0) -> GroupSplit:
    pairs = sorted(set(_pair_keys(df)))
    return split_by_pairs(df, random_test_pairs(pairs, frac, seed), method=f"random(frac={frac},seed={seed})")


def check_no_overlap(df: pd.DataFrame, split: GroupSplit) -> dict:
    """Confirm no decay pair is in both train and test. Raises on overlap."""
    keys = _pair_keys(df).to_numpy()
    train = set(map(tuple, keys[split.train_idx]))
    test = set(map(tuple, keys[split.test_idx]))
    overlap = train & test
    if overlap:
        raise AssertionError(f"{len(overlap)} decay pairs in both train and test")
    if len(split.train_idx) + len(split.test_idx) != len(df):
        raise AssertionError("split does not cover every row exactly once")
    if np.intersect1d(split.train_idx, split.test_idx).size:
        raise AssertionError("a row index is in both train and test")
    return {
        "method": split.method,
        "train_rows": int(len(split.train_idx)),
        "test_rows": int(len(split.test_idx)),
        "train_pairs": len(train),
        "test_pairs": len(test),
        "overlap_pairs": 0,
    }
