"""Load the UCI naval propulsion (CODLAG) benchmark file and check it.

The file (``data.txt``) is not distributed with this package. Download it from
https://archive.ics.uci.edu/dataset/316 (DOI 10.24432/C5K31K) and pass its path
to :func:`load_dataset`, or set the ``TURBINECHECK_DATA`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

#: Short column names, in file order (columns 1-18 of the UCI README).
COLUMNS: list[str] = [
    "lp",    # Lever position [-]
    "v",     # Ship speed [knots]
    "GTT",   # Gas Turbine shaft torque [kN m]
    "GTn",   # Gas Turbine rate of revolutions [rpm]
    "GGn",   # Gas Generator rate of revolutions [rpm]
    "Ts",    # Starboard Propeller Torque [kN]
    "Tp",    # Port Propeller Torque [kN]
    "T48",   # HP Turbine exit temperature [C]
    "T1",    # GT Compressor inlet air temperature [C]
    "T2",    # GT Compressor outlet air temperature [C]
    "P48",   # HP Turbine exit pressure [bar]
    "P1",    # GT Compressor inlet air pressure [bar]
    "P2",    # GT Compressor outlet air pressure [bar]
    "Pexh",  # Gas Turbine exhaust gas pressure [bar]
    "TIC",   # Turbine Injection Control [%]
    "mf",    # Fuel flow [kg/s]
    "kMc",   # GT Compressor decay state coefficient [-]  (target)
    "kMt",   # GT Turbine decay state coefficient [-]     (target)
]

UNITS: dict[str, str] = {
    "lp": "-", "v": "knots", "GTT": "kN m", "GTn": "rpm", "GGn": "rpm",
    "Ts": "kN", "Tp": "kN", "T48": "C", "T1": "C", "T2": "C",
    "P48": "bar", "P1": "bar", "P2": "bar", "Pexh": "bar", "TIC": "%",
    "mf": "kg/s", "kMc": "-", "kMt": "-",
}

TARGETS: list[str] = ["kMc", "kMt"]
INPUTS: list[str] = [c for c in COLUMNS if c not in TARGETS]

EXPECTED_ROWS = 11_934
EXPECTED_COLS = 18

# Decay grids stated in the UCI README (verified in the kickoff brief).
KMC_GRID = np.round(np.arange(950, 1001) / 1000, 3)   # 0.950 .. 1.000, 51 values
KMT_GRID = np.round(np.arange(975, 1001) / 1000, 3)   # 0.975 .. 1.000, 26 values
SPEED_GRID = np.arange(3, 28, 3)                      # 3 .. 27 knots, 9 values

ENV_VAR = "TURBINECHECK_DATA"


class DatasetError(ValueError):
    """Raised when the data file does not match the documented layout."""


def resolve_path(path: str | os.PathLike | None = None) -> Path:
    """Return the data file path from the argument or ``$TURBINECHECK_DATA``."""
    if path is None:
        path = os.environ.get(ENV_VAR)
    if path is None:
        raise FileNotFoundError(
            "No data path given. Pass a path or set TURBINECHECK_DATA to the "
            "location of the UCI data.txt file (see README)."
        )
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Data file not found: {p}")
    return p


def load_dataset(path: str | os.PathLike | None = None, *, check: bool = True) -> pd.DataFrame:
    """Read ``data.txt`` into a DataFrame with named columns.

    Decay coefficients are rounded to 3 decimals so that grid values compare
    exactly when grouping by decay pair.
    """
    p = resolve_path(path)
    df = pd.read_csv(p, sep=r"\s+", header=None, engine="python", dtype=float)
    if df.shape[1] != EXPECTED_COLS:
        raise DatasetError(f"Expected {EXPECTED_COLS} columns, found {df.shape[1]} in {p}")
    df.columns = COLUMNS
    df[TARGETS] = df[TARGETS].round(3)
    if check:
        validate(df)
    return df


def validate(df: pd.DataFrame, *, expected_rows: int | None = EXPECTED_ROWS) -> dict:
    """Check shape, missing values and the documented grids.

    Returns a small summary dict; raises :class:`DatasetError` on failure.
    """
    problems: list[str] = []
    if list(df.columns) != COLUMNS:
        problems.append("column names/order differ from COLUMNS")
    if expected_rows is not None and len(df) != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {len(df)}")
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        problems.append(f"{n_missing} missing values")
    if not np.isin(df["kMc"], KMC_GRID).all():
        problems.append("kMc has values off the 0.950..1.000 step 0.001 grid")
    if not np.isin(df["kMt"], KMT_GRID).all():
        problems.append("kMt has values off the 0.975..1.000 step 0.001 grid")
    if not np.isin(df["v"].round(6), SPEED_GRID).all():
        problems.append("ship speed has values off the 3..27 knot grid")
    if problems:
        raise DatasetError("; ".join(problems))

    per_pair = df.groupby(TARGETS).size()
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing": n_missing,
        "decay_pairs": int(per_pair.size),
        "rows_per_pair_min": int(per_pair.min()),
        "rows_per_pair_max": int(per_pair.max()),
        "speeds": sorted(df["v"].round(6).unique().tolist()),
    }
