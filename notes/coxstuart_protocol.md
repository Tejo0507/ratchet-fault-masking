# E5CS: Cox-Stuart trend test as a baseline for the one-way monitor (protocol fixed before the runs)

Written and committed **before** any Cox-Stuart run (14 Dec 2026).

## Why

Nentwich and Reinhart (2021, *Applied Sciences* 11:10403, "CATS") monitor robot-gear health
indicators with a frozen anomaly detector **plus a separate trend detector**, and select the
**Cox-Stuart test** as the best trend detector on synthetic data and two accelerated wear tests.
That is the closest published alternative to our one-way monitor (a slow-wear detector run beside
an anomaly detector), so it is the baseline a reviewer will ask for.

## Method (fixed now, not tuned)

- Same physics indicators, same per-task standardisation (calibration mean/sd), same splits as
  the one-way runs. Only the statistic changes.
- Per task and per indicator, the raw standardised series since the stream start (or since the
  last alarm, re-arm as for the other modes) is tested with the one-sided Cox-Stuart statistic
  z = (S+ - n'/2) / sqrt(n'/4) (pairs x_i, x_{i+ceil(n/2)}, ties and the odd middle value dropped).
  Score = max over indicators. The test starts once 20 values are available.
  `src/fmask/oneway.py: cox_stuart_z`, mode `coxstuart`.
- **Threshold: the same block bootstrap as every other mode** (familywise beta = 0.05 over the
  stream horizon, 200 resamples, blocks of 10), so all monitors are compared at the same
  calibrated false-alarm budget. Raw Cox-Stuart p-values would ignore autocorrelation and repeated
  testing; the bootstrap fixes that for every monitor alike.
- Primary: `coxstuart` = growing window, as in CATS (they grow the analysed slice over time).
- Secondary (reported, no prediction): `coxstuart_w200` = sliding window of 200 cycles.

## Runs

- E2LF (voraus-AD friction ramps, long horizon): `run_owa_voraus.py --out E2LF_ramp --horizon 1200
  --slopes 0.002 0.0005 0.0002 0.0001 --seeds 0 1 2 3 4 5 6 7 8 9 --modes coxstuart coxstuart_w200`
  (the same streams and seeds as the existing one-way results; new files only).
- KUKA E4 (filtered, as the main E4 analysis): `run_owa.py --dataset kuka --modes coxstuart
  coxstuart_w200 --out E5CS_kuka_owa`, seeds 0-4.
- CPU only.

## Predictions (primary `coxstuart` vs `oneway`)

- **CS1 (E2LF).** For every slope and condition cell (8 cells x 10 seeds), Cox-Stuart detects no
  more runs than one-way, and where both detect in at least 5/10 runs, its median delay is longer.
- **CS2 (E2LF).** Cox-Stuart raises no alarm before onset in at least 76/80 runs (calibration holds).
- **CS3 (KUKA).** Cox-Stuart detects the leak (at least one alarm in the leak phase) in 5/5 seeds.
- **CS4 (KUKA).** Cox-Stuart's healthy-phase false alarms per 1000 cycles are higher than
  one-way's (1.93, E4), because temperature and duty cycles create local monotone stretches that
  a trend test reads as trends.

Whatever the outcome, all four results are reported. If Cox-Stuart matches or beats one-way, that
is stated as it is.

Outputs: `results/csv/E2LF_ramp/*/owa__phys__coxstuart*`, `results/csv/E5CS_kuka_owa`; analysis in
`scripts/e5cs_eval.py` and `notes/coxstuart_results.md`.
