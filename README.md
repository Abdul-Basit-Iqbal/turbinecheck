# TurbineCheck

> **Simulated data only.** TurbineCheck works on a simulated benchmark dataset.
> No result here is measured on, or validated against, a real vessel.

TurbineCheck computes simple condition indicators from simulated naval
propulsion-plant (CODLAG gas turbine) measurements and predicts the compressor
and turbine decay coefficients (kMc, kMt) from them. It is a small, reproducible
benchmark study of an open method, not a product.

## What it does
1. Loads the UCI data file and checks its shape, values and decay grid.
2. Splits by decay state: whole (kMc, kMt) pairs are held out for testing,
   never individual rows.
3. Computes a rolling mean, rolling standard deviation and trend for each
   measured channel over ship speed within each decay state.
4. Baseline: a z-score anomaly flag fitted on healthy training rows.
5. Model: ridge regression on standardised measurements and indicators.
6. Reports one metrics table (with uncertainty), one figure and a failure analysis.

See [docs/method.md](docs/method.md) for details and limitations.

## Results (simulated data, 266 held-out decay pairs)

| Method | kMc MAE | kMt MAE | kMc R² | kMt R² | Detection AUROC |
|---|---|---|---|---|---|
| Mean of training targets | 0.01278 | 0.00652 | 0.000 | 0.000 | n/a |
| Z-score baseline | n/a | n/a | n/a | n/a | 0.808 |
| Ridge | 0.00044 | 0.00029 | 0.998 | 0.997 | 1.000 |

Full table with 95% confidence intervals: `outputs/metrics.md` after a run.
The simulator output is smooth and noise-free, so these numbers are not an
estimate of performance on real sensor data.

![Predicted against true decay coefficients](docs/pred_vs_true.png)

## Data
The dataset is **not** included in this repository. Download it from the UCI
Machine Learning Repository:

- "Condition Based Maintenance of Naval Propulsion Plants",
  <https://archive.ics.uci.edu/dataset/316>, DOI [10.24432/C5K31K](https://doi.org/10.24432/C5K31K)

Unzip it and place `data.txt` at `data/data.txt` (ignored by git), or point to it:

```bash
export TURBINECHECK_DATA=/path/to/data.txt
```

## Install and run
Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest                             # the real-data test runs only if TURBINECHECK_DATA is set
python scripts/run_all.py --data data/data.txt
```

`run_all.py` writes `outputs/metrics.md`, `metrics.csv`, `test_pairs.csv`,
`failure_analysis.md`, `pred_vs_true.png` and `run_info.json`. Seeds are fixed,
so repeated runs give identical results.

## Layout
```
src/turbinecheck/   data.py (loader), split.py, features.py, models.py
scripts/         run_all.py
tests/           pytest tests (synthetic data, plus one real-data check)
docs/            method.md
```

## Citation
If you use TurbineCheck, please cite it using [CITATION.cff](CITATION.cff).
Please also cite the dataset authors, as the dataset README asks:

A. Coraddu, L. Oneto, A. Ghio, S. Savio, D. Anguita, M. Figari, *Machine
Learning Approaches for Improving Condition-Based Maintenance of Naval
Propulsion Plants*, Journal of Engineering for the Maritime Environment, 2014,
DOI: 10.1177/1475090214540874.

## Licence
The TurbineCheck code is released under the [MIT License](LICENSE). The dataset is
not part of this repository and is covered by its own terms on the UCI page.
