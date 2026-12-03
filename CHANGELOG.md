# Changelog

## [0.1.0] - 2026-12-03

First release, under the MIT License. Simulated benchmark data only.

### Added
- Project skeleton (pyproject with pinned dependencies, `src/turbinecheck`, tests).
- `turbinecheck.data`: loader with named columns and units; checks for 11,934 rows,
  18 columns, no missing values, and the documented kMc / kMt / speed grids.
- `turbinecheck.split`: train/test split by (kMc, kMt) decay pair, with a fixed
  lattice of held-out pairs and a seeded random option; overlap check.
- `turbinecheck.features`: channel selection (drops constant and duplicate
  channels) and 3-point rolling mean, std and trend over ship speed per pair.
- `turbinecheck.models`: z-score anomaly baseline (healthy reference from training
  rows) and ridge pipeline with grouped CV for alpha.
- `scripts/run_all.py`: one command for the metrics table (group-bootstrap CI
  and repeated seeded splits), figure and failure analysis.
- Tests for the loader, split integrity, indicators and train-only fitting (synthetic data; real-data check
  runs when `TURBINECHECK_DATA` is set).

### Results (lattice test set, simulated data)
- Ridge MAE 0.00044 (kMc), 0.00029 (kMt); R² 0.998, 0.997.
- Detection AUROC: ridge 1.000, z-score baseline 0.808.
