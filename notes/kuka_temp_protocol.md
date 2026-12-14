# E4T: explain-or-ratchet on KUKA with a temperature covariate (protocol fixed before the runs)

Written and committed **before** any E4T result was computed (13 Dec 2026).

## Question

Can a measured covariate (joint temperature) explain benign indicator changes so that the one-way
monitor keeps its low false-alarm rate on fingerprints the main E4 analysis excluded, without
losing the real leak?

## Data (what is new, what was seen)

- KUKA E4 data, **without** the authors' temperature filter (`--no-filter`): fingerprints taken
  while the robot was cold (J3 temperature < 39.5 C, after each of the 13 cool-downs) are now
  included in train, calib and stream. These cold fingerprints were never used in any analysis.
- The leak and drain phases themselves were seen in E4 (filtered). This is disclosed in the
  results; E4T is a robustness and method test, not a fresh-data test of detection.
- Same file subset as E4 (every second fingerprint file), same splits, same indicators I1-I3,
  same OWA settings (span 25, beta 0.05, block bootstrap), seeds 0-4.

## Covariate model (fixed now, not tuned)

- Covariate: J3 RTD temperature `temp_j3` (the variable the dataset authors use for their filter).
- Per task and per indicator, least squares on the healthy fit set (train + calib):
  x = a + b * T. **Sign constraint: b = min(b_ls, 0)**, so temperature may only explain a
  *higher* indicator when the joint is *colder* (higher lubricant viscosity). A wear-driven heating
  can therefore never explain away a wear-driven rise.
- The monitor runs on the residual x - b * (T - mean T_fit). Nothing else changes.

## Systems

- `plain`: one-way (and frozen, symmetric, cusum) on the raw indicators, no filter.
- `tempcov`: the same monitors on the temperature residuals, no filter.

## Predictions

- **Q1.** plain one-way, no filter: healthy-stream false alarms > 5 per 1000 (mean over seeds).
- **Q2.** tempcov one-way: false alarms <= 5 per 1000 in 5/5 seeds, and lower than plain one-way.
- **Q3.** tempcov one-way detects the leak (>= 1 alarm in the leak phase) in 5/5 seeds, with mean
  delay <= 24 h after leak onset (2x the filtered E4 delay of 11.8 h).

Outputs: `results/csv/E4T_kuka_owa_plain`, `results/csv/E4T_kuka_owa_tempcov`; analysis with
`scripts/e4_analysis.py` and `notes/kuka_temp_results.md`.
