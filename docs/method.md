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

## Limitations
- Simulated data only; no claim about operational vessels.

## Parking list
(New ideas go here, not into the code.)
