# two_level results (12 Dec 2026)

Design and frozen hyperparameters: `notes/two_level_design.md`. They were written and frozen on voraus E2/E2L before any ME-AD run.

- **Run conditions.** AE, seeds 0-4, `dataset_mid` labels, CPU, 3 workers, all at the frozen defaults. Each stream was evaluated once.
- **Numbers.** Mean ± 95% t-interval over the 5 seeds, from `compute_metrics.py --ref label0 --slow-time 0.80 1.01`.
- **final alarm.** The fraction of label-1 (final-50) cycles that alarm. It is computed from the score CSVs.

## Design in two sentences
Level 1 is finetune_recal, which proposes alarms. Level 2 is the anchor guard's per-task CUSUM S_t: it confirms a proposal when S_t ≥ h_c = 10 and level 1 alarmed within the last w = 20 cycles, and it alarms alone through the guard's normal rule (S_t > 10 and Mann-Kendall).

The low-h_c "fast confirmation" variant failed the voraus false-alarm check (amendment 1 in the design note). The frozen rule is therefore "guard, with the Mann-Kendall requirement waived while finetune_recal is alarming".

## Table 1: held-out test, ME-AD family 2 / campaign B
The stream is ops 2000-3100 (`run_e1.py --streams f2`, `results/csv/E1f2_mid`). It has 12,506 stream cycles: 3,842 reference (label 0), 400 final (label 1) and 8,264 ignored (−1).

| strategy | delay | missed | FA/1000 ref | AUROC | AUPRC | alarm slow | final alarm |
|---|---|---|---|---|---|---|---|
| frozen | 131 ± 43 | 0/5 | 181.1 ± 9.0 | 0.50 ± 0.00 | 0.09 ± 0.00 | 0.035 | 0.075 |
| finetune | 183 ± 11 | 0/5 | 1.0 ± 0.4 | 0.56 ± 0.01 | 0.14 ± 0.00 | 0.003 | 0.009 |
| finetune_recal | 142 ± 0 | 0/5 | 90.7 ± 19.2 | 0.56 ± 0.01 | 0.14 ± 0.00 | 0.032 | 0.091 |
| conformal_adaptive | 94 ± 9 | 0/5 | 10.2 ± 0.2 | 0.50 ± 0.00 | 0.09 ± 0.00 | 0.013 | 0.011 |
| guard | 225 ± 30 | 0/5 | 0.3 ± 0.6 | 0.56 ± 0.04 | 0.30 ± 0.07 | 0.000 | 0.012 |
| guard_v2 | 52 ± 9 | 0/5 | 29.6 ± 3.8 | 0.47 ± 0.04 | 0.09 ± 0.01 | 0.018 | 0.029 |
| **two_level** | 167 ± 44 | 0/5 | 3.2 ± 6.6 | 0.56 ± 0.04 | 0.30 ± 0.07 | 0.022 | **0.124** |

Per-seed detail:
- **two_level:** delay 147 / 147 / 227 / 144 / 171; FA 12.2 / 0 / 0 / 3.9 / 0 per 1000; final alarm 0.12 / 0.13 / 0.08 / 0.15 / 0.14.
- **guard:** delay 251 / 235 / 227 / 224 / 186; final alarm 0.010-0.015.
- **finetune_recal:** the reference alarm rate is 0.065-0.10, the same as its final alarm rate (0.087-0.098).

## Table 2: secondary, ME-AD family 1 (seen before, not a fair test)
two_level comes from `results/csv/E1_twolevel/f1_mid` (labels copied from E1f1_mid). The other rows are the existing E1f1_mid runs.

| strategy | delay | missed | FA/1000 ref | AUROC | AUPRC | final alarm |
|---|---|---|---|---|---|---|
| frozen | 1 ± 1 | 0/5 | 76.9 ± 24.3 | 0.85 ± 0.04 | 0.56 ± 0.08 | 0.53 |
| finetune | – | 5/5 | 0.4 ± 0.0 | 0.85 ± 0.02 | 0.62 ± 0.01 | 0.00 |
| finetune_recal | 1 ± 1 | 0/5 | 10.2 ± 1.6 | 0.85 ± 0.02 | 0.62 ± 0.01 | 0.22 |
| guard | 36 ± 26 | 0/5 | 2.7 ± 0.8 | 0.78 ± 0.09 | 0.22 ± 0.15 | 0.03 |
| **two_level** | 0 ± 1 | 0/5 | **48.3 ± 37.8** | 0.78 ± 0.09 | 0.22 ± 0.14 | 0.70 |

## Does family 2 have slow wear? Barely, and frozen AE cannot see the end-stage fault either
- **No slow rise.** The frozen AE's slow-phase rise is **−0.37 z** pooled and −0.46 z per op: the score falls rather than rises.
- **No discrimination.** Pooled AUROC is 0.50 and per-op AUROC 0.55. Frozen alarms *less* often on final cycles (0.075) than on reference cycles (0.18 per op).
- **Consequence.**
  - E1 already suggested little slow wear in campaign B, and this stream confirms it.
  - Masking cannot be measured on family 2: the frozen rise is negative, so masking ratios such as finetune's 2.1 are ratios of noise.
  - Delays are not meaningful for methods with high FA (frozen 181, finetune_recal 91, guard_v2 30 per 1000).
- **What remains.** The only signal is alarm-level discrimination between final and reference cycles at a low FA rate.

## Verdict (honest)
- **Family 2, held-out test.** two_level is the only method that alarms on a noticeable share of final-phase cycles at a low false-alarm rate: 12 % of final cycles, at 3.2 ± 6.6 FA per 1000 reference cycles (0 in 3 of 5 seeds).
  - The guard alone alarms on 1 % of final cycles, at 0.3 FA/1000.
  - finetune_recal alarms on 9 % of final cycles, but just as often on healthy reference cycles (91/1000).
  - two_level is also faster than the guard: 167 vs 225 cycles.
  - It alarms in the same 3 of 8 ops as the guard. AUROC is no better than chance-level baselines (0.56), because the score is the guard's CUSUM.
  - The effect is real in all 5 seeds, but it is small, on a stream with almost no detectable wear. The FA cost is seed-dependent (one seed has 12/1000).
- **Family 1, secondary.** two_level is not acceptable there: 48 ± 38 FA/1000, against 2.7 for guard and 10 for finetune_recal.
  - The cause: finetune_recal alarms often on f1, and the guard's CUSUM on healthy f1 data crosses 10 often, so waiving Mann-Kendall lets many of those crossings through.
  - The zero-false-alarm voraus selection did not transfer to real healthy data. The same thing happened with guard_v2.
- **On voraus (in-sample).**
  - With AE, two_level equals the guard.
  - With iforest it gains about 25-30 % on the slowest ramp.
  - The originally intended low-threshold confirmation could not be made false-alarm-safe even on voraus.
- **Overall.** two_level is not a convincing new method. It gives a modest held-out gain on family 2 (more final-phase alarms at a low FA rate) but fails the false-alarm budget on family 1. It should be reported as a negative or mixed result, not as the paper's method.

## Files
- Strategy: `src/fmask/strategies/two_level.py`.
- Selection: `scripts/tune_two_level.py`, `results/tuning_two_level/sweep.csv`.
- Runs: `results/csv/E1f2_mid/`, `results/csv/E1_twolevel/f1_mid/`, `results/csv/E2L_ramp/*/core__*__two_level__*`.
- Metrics: `results/metrics/E1f2_mid_*`, `results/metrics/E1_twolevel/f1_mid_*`, `results/metrics/E1f2_mid_perop_*`.
