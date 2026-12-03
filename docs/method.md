# TurbineCheck method note (v0.1.0)

**All data is simulated.** TurbineCheck uses the UCI "Condition Based Maintenance of
Naval Propulsion Plants" dataset (DOI 10.24432/C5K31K), produced by a numerical
simulator of a frigate's CODLAG gas-turbine plant. No result here comes from,
or has been validated on, a real vessel.

## Data
11,934 steady-state rows, 18 numeric columns, no missing values. The file is a
full grid: 51 compressor decay values (kMc 0.950 to 1.000) x 26 turbine decay
values (kMt 0.975 to 1.000) = 1,326 decay pairs, each at 9 ship speeds (3 to 27
knots). Rows are stored pair by pair in increasing speed. T1 and P1 are constant
and Tp equals Ts in every row; these three are dropped (decided on training rows
only). T1 = 288 is labelled degrees C in the dataset README but matches 15 C in
kelvin; units are reported as the README gives them.

## Split
Each (kMc, kMt) pair is one decay state and goes wholly to train or test. Test
pairs form a fixed lattice: pair (i, j) on the grid is held out when
(i + 2j) mod 5 = 0, giving 266 test pairs (2,394 rows) and 1,060 training pairs.
Every kMc and kMt value appears in both sets and no two test pairs are adjacent.

## Indicators
For each of the 11 kept channels: rolling mean, rolling standard deviation and
linear trend (slope against speed) over a centred 3-point window across the 9
speeds of each decay pair, truncated to 2 points at the ends. This is a window
over operating points, not a physical time window; it is a simplification.
Indicators use only rows of the same pair, so they cannot leak across the split.

## Baseline
Z-score anomaly flag. Per-speed mean and standard deviation of each channel are
fitted on healthy training rows (kMc >= 0.995 and kMt >= 0.9975, 126 rows). A
row is flagged when any channel's |z| exceeds 3; the max |z| is its anomaly
score. Fitted on all training rows instead, the score ranked degraded rows no
better than chance (AUROC about 0.49), because every decay state is then
"normal".

## Model
A standard scaler and ridge regression in one pipeline, fitted on training rows
only, predicting kMc and kMt from lp, v, the 11 channels and their 33
indicators (46 features). Alpha is chosen by 5-fold cross-validation grouped by
decay pair, over 1e-6 to 1e3.

## Evaluation
MAE, RMSE and R^2 per target, against a reference that predicts the training
mean. Detection: a row is "degraded" when kMc < 0.975 or kMt < 0.9875; we report
AUROC of the baseline score and of the ridge model's predicted decay.
Uncertainty: 95% group bootstrap over the test pairs (1,000 resamples) and 10
seeded random 20% pair splits. `scripts/run_all.py` regenerates every number
(seed 0); see `outputs/metrics.md`.

Headline (lattice test set): ridge MAE 0.00044 (kMc) and 0.00029 (kMt), R^2
0.998 and 0.997; detection AUROC 1.000 for ridge and 0.808 for the z-score
baseline. Errors are largest at low speeds (3 to 9 knots) and at the edges of
the decay grid, especially kMc = 0.950 and pairs with kMc or kMt = 1.000.

## Limitations
- Simulated, noise-free, steady-state data. High R^2 here says nothing about
  performance with real sensor noise, drift, faults or transients.
- Test pairs lie inside the training grid (interpolation). Decay beyond
  kMc 0.95 or kMt 0.975 is not tested.
- Indicators need a sweep across speeds for each decay state, which an
  operating ship would not provide in one go.
- One simulator and one plant type. No claim of use on operational ships.

## Parking list
Ideas for later, not in v0.1.0: edge-band (extrapolation) test split; noise
injection to test robustness; non-linear models for comparison; fault
isolation and obsolescence stages.
