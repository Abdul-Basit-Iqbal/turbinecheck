# PropSense method note (draft)

All data is simulated (UCI CODLAG benchmark, DOI 10.24432/C5K31K).

## Data structure
The file is a full grid: 51 kMc values x 26 kMt values = 1,326 decay pairs,
each with 9 steady-state rows (ship speed 3 to 27 knots in 3-knot steps),
giving 11,934 rows. Rows are steady-state operating points, not a time series.

Checked on the real file (2026-12-03):
- Rows are stored pair by pair, and within each pair in increasing ship speed,
  so file order within a pair equals speed order.
- Lever position and ship speed map one to one (the README says speed is a
  linear function of lever position).
- T1 (288.0) and P1 (0.998) are constant across all rows, so they carry no
  information and cannot be standardised; they will be dropped as features.
- Ts and Tp (starboard and port propeller torque) are identical in every row;
  only one will be kept.
- T1 = 288 is labelled degrees C in the README but matches 15 C in kelvin.
  The units are reported as the README gives them; this is noted, not corrected.

## Split
Each (kMc, kMt) pair is one decay state and goes wholly to train or test.
Held-out set (approved 2026-12-03): a fixed diagonal lattice, pair (i, j) held out when
(i + 2j) mod 5 = 0 (266 of 1,326 pairs, about 20%). Every kMc and kMt value
appears in both sets, and no two held-out pairs are adjacent. This tests
interpolation between seen decay values, not extrapolation beyond the grid.
Seeded random pair splits are available for repeated-seed uncertainty.

## Indicators
Decided 2026-12-03: for each measured channel, a 3-point rolling mean,
rolling standard deviation and linear trend (slope against ship speed),
computed over the 9 rows of each decay pair sorted by speed. This is a
window over operating points, not a physical time window; it is a
simplification.

## Features and standardisation
Channels constant in training data (T1, P1) and exact duplicates (Tp = Ts) are
dropped, decided on training rows only. Features: lp, v, the 11 remaining
channels and their 3 indicators (46 in all). A StandardScaler inside the model
pipeline is fitted on training rows only.

## Baseline
Z-score anomaly flag. Per-speed mean and standard deviation of each channel are
fitted on a healthy reference taken from training rows only (decay pairs with
kMc >= 0.995 and kMt >= 0.9975, 126 rows). A row is flagged when any channel's
|z| exceeds 3. Its max |z| is used as an anomaly score.
A variant fitted on all training rows was tried and ranked degraded rows no
better than chance (AUROC about 0.49), because all decay states are then
"normal"; the healthy reference is the conventional choice.

## Model
Ridge regression (scaler + ridge pipeline) predicting kMc and kMt together.
Alpha is chosen by 5-fold grouped cross-validation on training pairs (folds
never split a decay pair), over 1e-6 to 1e3.

## Evaluation
Regression: MAE, RMSE, R^2 per target, against a reference that predicts the
training mean. Detection: "degraded" = kMc < 0.975 or kMt < 0.9875 (past the
midpoint of either range); AUROC of the baseline's max |z| and of the ridge
model's predicted decay. Uncertainty: 95% group bootstrap over held-out pairs
(1,000 resamples), plus 10 seeded random 20% pair splits.

## Limitations
- Simulated data only; no claim about operational vessels.
- The simulator output is smooth and noise-free, which makes the regression
  much easier than it would be on measured data. High R^2 here says nothing
  about performance with real sensor noise, drift or faults.
- Test pairs lie inside the training grid (interpolation). Performance on
  decay beyond kMc 0.95 or kMt 0.975 is not tested.
- Indicators need the full 3 to 27 knot sweep for each decay state, which an
  operating vessel would not provide in one go.

## Parking list
(New ideas go here, not into the code.)
