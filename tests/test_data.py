import numpy as np
import pytest

from turbinecheck.data import COLUMNS, DatasetError, load_dataset, validate


def test_loader_shape_and_names(synthetic_file):
    df = load_dataset(synthetic_file)
    assert df.shape == (11_934, 18)
    assert list(df.columns) == COLUMNS
    assert df.isna().sum().sum() == 0


def test_validate_summary(synthetic_file):
    s = validate(load_dataset(synthetic_file, check=False))
    assert s["decay_pairs"] == 51 * 26
    assert s["rows_per_pair_min"] == s["rows_per_pair_max"] == 9
    assert s["speeds"] == list(range(3, 28, 3))


def test_wrong_column_count_rejected(tmp_path):
    p = tmp_path / "bad.txt"
    np.savetxt(p, np.ones((5, 17)))
    with pytest.raises(DatasetError, match="18 columns"):
        load_dataset(p)


def test_off_grid_decay_rejected(synthetic_file):
    df = load_dataset(synthetic_file)
    df.loc[0, "kMc"] = 0.9405
    with pytest.raises(DatasetError, match="kMc"):
        validate(df)


def test_missing_path_message(monkeypatch):
    monkeypatch.delenv("TURBINECHECK_DATA", raising=False)
    with pytest.raises(FileNotFoundError, match="TURBINECHECK_DATA"):
        load_dataset()


def test_real_file_matches_brief(real_file):
    df = load_dataset(real_file)
    s = validate(df)
    assert s["rows"] == 11_934 and s["columns"] == 18 and s["missing"] == 0
