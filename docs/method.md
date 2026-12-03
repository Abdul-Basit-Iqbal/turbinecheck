# PropSense method note (draft)

All data is simulated (UCI CODLAG benchmark, DOI 10.24432/C5K31K).

## Data structure
The file is a full grid: 51 kMc values x 26 kMt values = 1,326 decay pairs,
each with 9 steady-state rows (ship speed 3 to 27 knots in 3-knot steps),
giving 11,934 rows. Rows are steady-state operating points, not a time series.

## Split
Each (kMc, kMt) pair is one decay state and goes wholly to train or test.
Default held-out set: a fixed diagonal lattice, pair (i, j) held out when
(i + 2j) mod 5 = 0 (266 of 1,326 pairs, about 20%). Every kMc and kMt value
appears in both sets, and no two held-out pairs are adjacent. This tests
interpolation between seen decay values, not extrapolation beyond the grid.
Seeded random pair splits are available for repeated-seed uncertainty.

## Indicators
To be confirmed (see open decisions).

## Limitations
- Simulated data only; no claim about operational vessels.

## Parking list
(New ideas go here, not into the code.)
