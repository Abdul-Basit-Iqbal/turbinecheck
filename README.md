# PropSense

> **Simulated data only.** PropSense works on the simulated UCI benchmark below.
> No result here is measured on, or validated against, a real vessel.

PropSense computes simple condition indicators from simulated naval
propulsion-plant (CODLAG) measurements and predicts the gas-turbine compressor
and turbine decay coefficients (kMc, kMt) from them. It is a reproducible
benchmark study of an open method, not a product.

Status: **work in progress (v0.1.0 not yet released).** Day 1 covers the
loader and the decay-pair split.

## Data

The dataset is **not** included in this repository. Download it yourself from
the UCI Machine Learning Repository:

- "Condition Based Maintenance of Naval Propulsion Plants",
  <https://archive.ics.uci.edu/dataset/316>, DOI [10.24432/C5K31K](https://doi.org/10.24432/C5K31K)

Place `data.txt` at `data/data.txt` (ignored by git), or anywhere and point to it:

```bash
export PROPSENSE_DATA=/path/to/data.txt
```

Please cite the dataset authors when you use the data:

A. Coraddu, L. Oneto, A. Ghio, S. Savio, D. Anguita, M. Figari, *Machine
Learning Approaches for Improving Condition-Based Maintenance of Naval
Propulsion Plants*, Journal of Engineering for the Maritime Environment, 2014,
DOI: 10.1177/1475090214540874.

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest                                   # real-data check runs only if PROPSENSE_DATA is set
python scripts/check_split.py --data data/data.txt
```

## Licence

Not chosen yet (pending review). See CHANGELOG.
