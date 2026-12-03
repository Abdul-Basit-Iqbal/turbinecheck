# Changelog

## [Unreleased]

### Added
- Project skeleton (pyproject with pinned dependencies, `src/propsense`, tests).
- `propsense.data`: loader with named columns and units; checks for 11,934 rows,
  18 columns, no missing values, and the documented kMc / kMt / speed grids.
- `propsense.split`: train/test split by (kMc, kMt) decay pair, with a fixed
  lattice of held-out pairs and a seeded random option; overlap check.
- `scripts/check_split.py`: prints the data and split summary and writes the
  held-out pairs to `outputs/test_pairs.csv`.
- Tests for the loader and split integrity (synthetic data; real-data check
  runs when `PROPSENSE_DATA` is set).
