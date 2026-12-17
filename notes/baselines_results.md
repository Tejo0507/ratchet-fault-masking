# Two textbook baselines on the frozen detector: EWMA chart and periodic threshold re-check

Script: `scripts/baselines.py` (one command, no model runs, about 1 min). Every number below is printed by that script. Mean ± 95% t-interval over seeds 0-4.

## Why
A reviewer will ask: "Instead of a self-updating detector or our guard, why not keep the detector frozen and put a standard control chart on its score, or just re-check the alarm threshold now and then?" Both are post-processing of the frozen detector's per-cycle scores, so we computed them from the existing frozen CSVs (same method, detector and seed).

## Setup (fixed before looking at results; nothing tuned)
**1. frozen + EWMA (`frozen_ewma`).**
- e_t = λ x_t + (1 − λ) e_{t−1}, λ = 0.2 (textbook default), e_0 = 0.
- x_t = frozen score standardised per task_id with the mean and std of that task's calibration cycles. The EWMA runs separately per task_id, because the ops/tasks are interleaved (as for the guard). A task without calibration cycles uses the pooled calibration statistics.
- Control limit = 99th percentile of e_t over the calibration cycles (alpha = 0.01, the docs/data_format.md threshold convention). The CSV score is e_t.
- **Calibration cycles (never any fault data).** The real calibration split (ME-AD files 20-44, voraus calib, NIST rep 2) is not in the score CSVs, so we used the healthy cycles that come first in each stream:
  - **E1 (ME-AD):** the healthy stream head, i.e. the 25 files per op that `load_split(n_stream_healthy=25)` moved from the calibration pool to the start of the stream (label 0 under `dataset`, label −1 under `dataset_mid`, time key < 0.04). They come before monitoring and lie outside every metric window. This is the closest thing to "calibration" in the CSVs.
  - **E1, sensitivity (`frozen_ewma_refcal`):** calibrate on the label-0 reference window itself (time key 0.50-0.80). This is what "the label-0 reference window" in the brief means. Its FA/1000 ref is then in-sample (≈10 by construction).
  - **E2 / E2L:** the 120 pre-onset cycles (40 per task in `tasks`). The reported FA/1000 is then in-sample. To get an honest false-alarm rate we also ran the zero-drift streams (`E2Z_zero`, `E2LZ_zero`, frozen scores, slope 0) with the same rule and counted alarms after cycle 120.
  - **E3 (NIST):** the first stream block, rep 3 of the training condition (task 0, 55 cycles). The five changed conditions never appear before monitoring, so they use these pooled statistics.

**2. frozen + periodic threshold re-check (`frozen_recheckN`).**
- Every N stream cycles (N = 100 main; 50 and 200 as sensitivity) the threshold is reset to the 99th percentile of the most recent N frozen scores that did not alarm (under this rule's own alarms). Pooled over tasks, like the frozen threshold. The first N cycles use the frozen calibration threshold (so they equal frozen's alarms). The score is the unchanged frozen score, so its score-level masking is 0 by construction.
- **This literal rule is a downward ratchet.** A non-alarmed score is by definition ≤ the current threshold, so the 99th percentile of non-alarmed scores can never be above the current threshold. Every re-check lowers (or keeps) the threshold, and on a long stream it ends up alarming on almost everything. We report it as specified anyway.
- **Extra variant, also not tuned (`frozen_recheckall100`):** the same re-check every 100 cycles, but on all of the most recent 100 scores (alarmed ones included). This is the version that can follow a drift upwards, i.e. that can mask. It is the periodic cousin of the existing `conformal_adaptive` (window 100, updated every cycle), which we show next to it.

**Files and metrics.**
- Score CSVs in docs/data_format.md format, method `baseline`: `results/csv/E1f1_baselines`, `E1_baselines` (all 16 ops), `E2_baselines/<set>`, `E2L_baselines/<set>`, `E2Z_baselines/`, `E2LZ_baselines/`, `E3_baselines_nist`, `E3_baselines_nist_notemp`. Each folder has a copy of the source `labels.csv` and `baseline/<det>/frozen` (the frozen CSV copied verbatim, only the method column renamed) as the masking reference.
- Metrics with exactly the flags of each experiment: E1 `compute_metrics.py --ref label0 --slow-time 0.80 1.01` (as `run_e1.py`), E2/E2L `--ref label0` (as `run_e2.py`), E3 `run_e3.run_metrics` / `summarise`. Outputs: `results/metrics/E1f1_baselines_*`, `E1_baselines_*`, `E2_baselines/`, `E2L_baselines/`, `E2*_baselines_per_run.csv`, `E3_baselines_nist*_*`, `baselines_zero_drift_per_run.csv`, and the comparison tables `baselines_comparison_{E1f1,E1all16,E2,E2L,E3_nist,E3_nist_notemp}.csv`.
- Comparison rows (frozen, conformal_adaptive, finetune, taad, finetune_recal, guard, guard_v2) come from the existing per-run metrics files, aggregated the same way.

**Sanity check (passed).** The plain `baseline/frozen` rows reproduce the existing frozen metrics exactly (max abs difference 0.0 on every per-run metric) for E1f1, E1 all16, all 10 E2 sets, all 10 E2L sets, E3 nist and E3 nist_notemp. So the metric flags are the same as in the original runs.

## E1, ME-AD family 1 alone (f1, `dataset_mid`), main real-wear result
FA/1000 ref = alarms per 1000 reference-window cycles (time key 0.50-0.80). Alarm slow = share of slow-phase cycles (time key ≥ 0.80, before the final 50 files) that alarm. Delay is the mean over the seeds that detected (n in brackets). Masking is n/a for the EWMA because its score is a smoothed, re-standardised statistic, not comparable to the frozen score.

| det | strategy | delay (n det.) | missed | FA/1000 ref | AUROC | mask final | alarm slow |
|---|---|---|---|---|---|---|---|
| ae | frozen | 1 ± 1 (5) | 0/5 | 76.9 ± 24.3 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.137 ± 0.029 |
| ae | frozen_ewma | 0 ± 0 (5) | 0/5 | 969.9 ± 19.5 | 1.00 ± 0.00 | n/a | 1.000 ± 0.000 |
| ae | frozen_ewma_refcal | 0 ± 0 (5) | 0/5 | 10.2 ± 0.0 | 1.00 ± 0.00 | n/a | 0.297 ± 0.097 |
| ae | frozen_recheck100 | 0 ± 0 (5) | 0/5 | 999.8 ± 0.3 | 0.85 ± 0.04 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| ae | frozen_recheck50 | 0 ± 0 (5) | 0/5 | 1000.0 ± 0.0 | 0.85 ± 0.04 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| ae | frozen_recheck200 | 0 ± 0 (5) | 0/5 | 688.5 ± 73.3 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.946 ± 0.051 |
| ae | frozen_recheckall100 | 2 ± 0 (5) | 0/5 | 20.4 ± 1.4 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.024 ± 0.004 |
| ae | conformal_adaptive | 32 ± 84 (5) | 0/5 | 11.6 ± 0.6 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.011 ± 0.001 |
| ae | finetune | – (0) | 5/5 | 0.4 ± 0.0 | 0.85 ± 0.02 | 0.20 ± 0.12 | 0.000 ± 0.000 |
| ae | finetune_recal | 1 ± 1 (5) | 0/5 | 10.2 ± 1.6 | 0.85 ± 0.02 | 0.20 ± 0.12 | 0.013 ± 0.002 |
| ae | guard | 36 ± 26 (5) | 0/5 | 2.7 ± 0.8 | 0.78 ± 0.09 | n/a | 0.004 ± 0.002 |
| ae | guard_v2 | 53 ± 93 (5) | 0/5 | 3.2 ± 5.4 | 0.80 ± 0.10 | n/a | 0.008 ± 0.017 |
| vae | frozen | 2 ± 0 (5) | 0/5 | 79.5 ± 34.0 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.120 ± 0.012 |
| vae | frozen_ewma | 0 ± 0 (5) | 0/5 | 878.9 ± 72.6 | 1.00 ± 0.00 | n/a | 0.987 ± 0.030 |
| vae | frozen_ewma_refcal | 0 ± 0 (5) | 0/5 | 10.2 ± 0.0 | 1.00 ± 0.00 | n/a | 0.188 ± 0.082 |
| vae | frozen_recheck100 | 0 ± 0 (5) | 0/5 | 998.7 ± 0.8 | 0.70 ± 0.01 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| vae | frozen_recheckall100 | 2 ± 0 (5) | 0/5 | 24.4 ± 4.5 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.026 ± 0.005 |
| vae | conformal_adaptive | 3 ± 2 (5) | 0/5 | 13.8 ± 2.0 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.012 ± 0.003 |
| vae | finetune | – (0) | 5/5 | 0.4 ± 0.1 | 0.79 ± 0.01 | -0.83 ± 0.41 | 0.000 ± 0.000 |
| vae | finetune_recal | 1 ± 1 (5) | 0/5 | 15.7 ± 4.5 | 0.79 ± 0.01 | -0.83 ± 0.41 | 0.008 ± 0.002 |
| vae | guard | 82 ± 52 (5) | 0/5 | 0.4 ± 0.8 | 0.90 ± 0.07 | n/a | 0.001 ± 0.001 |
| vae | guard_v2 | 79 ± 152 (5) | 0/5 | 4.9 ± 10.1 | 0.80 ± 0.13 | n/a | 0.012 ± 0.023 |
| iforest | frozen | 0 ± 0 (5) | 0/5 | 55.4 ± 9.2 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.130 ± 0.013 |
| iforest | frozen_ewma | 0 ± 0 (5) | 0/5 | 859.5 ± 66.9 | 0.96 ± 0.02 | n/a | 0.980 ± 0.045 |
| iforest | frozen_ewma_refcal | 0 ± 0 (5) | 0/5 | 10.2 ± 0.0 | 1.00 ± 0.00 | n/a | 0.215 ± 0.094 |
| iforest | frozen_recheck100 | 0 ± 0 (5) | 0/5 | 999.9 ± 0.2 | 0.96 ± 0.01 | 0.00 ± 0.00 | 1.000 ± 0.000 |
| iforest | frozen_recheckall100 | 38 ± 48 (5) | 0/5 | 20.1 ± 0.1 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.019 ± 0.001 |
| iforest | conformal_adaptive | 103 ± 56 (5) | 0/5 | 9.9 ± 0.7 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.009 ± 0.001 |
| iforest | finetune | 149 ± 159 (5) | 0/5 | 32.2 ± 15.8 | 0.57 ± 0.01 | 0.93 ± 0.00 | 0.034 ± 0.016 |
| iforest | finetune_recal | 23 ± 34 (5) | 0/5 | 13.8 ± 1.2 | 0.57 ± 0.01 | 0.93 ± 0.00 | 0.012 ± 0.002 |
| iforest | guard | 82 ± 102 (5) | 0/5 | 3.9 ± 0.8 | 0.76 ± 0.06 | n/a | 0.005 ± 0.001 |
| iforest | guard_v2 | 6 ± 8 (5) | 0/5 | 49.5 ± 0.3 | 0.50 ± 0.01 | n/a | 0.055 ± 0.000 |

recheck50 / recheck200 for vae and iforest (all detect at delay 0): FA/1000 ref 999.8 / 670.0 (vae), 1000.0 / 905.4 (iforest).

**Why the head-calibrated EWMA alarms almost everywhere.** Relative to the head (per task), the frozen score in the reference window sits on average 4.21 (ae), 3.09 (vae) and 1.66 (iforest) head-std above the head mean, and its spread is 4.21 / 3.39 / 1.29 times the head spread (script diagnostic). The 25 head files per op are much tighter than the later healthy operation, so a chart calibrated on them sees the whole mid-stream as out of control. The plain frozen threshold, set on the bigger calibration split, has the same problem in milder form (77 FA/1000 ref instead of 10).

## E1, all 16 ops interleaved (AE only shown; vae and iforest in `baselines_comparison_E1all16.csv`)
| det | strategy | delay (n det.) | missed | FA/1000 ref | AUROC | alarm slow |
|---|---|---|---|---|---|---|
| ae | frozen | 80 ± 7 (5) | 0/5 | 49.1 ± 7.2 | 0.66 ± 0.01 | 0.042 ± 0.004 |
| ae | frozen_ewma | 2 ± 0 (5) | 0/5 | 575.8 ± 20.2 | 0.69 ± 0.02 | 0.602 ± 0.005 |
| ae | frozen_ewma_refcal | 2 ± 1 (5) | 0/5 | 10.1 ± 0.0 | 0.88 ± 0.01 | 0.126 ± 0.036 |
| ae | frozen_recheck100 | 0 ± 0 (5) | 0/5 | 999.9 ± 0.1 | 0.66 ± 0.01 | 1.000 ± 0.000 |
| ae | frozen_recheckall100 | 154 ± 75 (5) | 0/5 | 31.7 ± 2.3 | 0.66 ± 0.01 | 0.031 ± 0.002 |
| ae | conformal_adaptive | 101 ± 3 (5) | 0/5 | 14.0 ± 0.9 | 0.66 ± 0.01 | 0.013 ± 0.001 |
| ae | finetune_recal | 300 ± 174 (5) | 0/5 | 8.8 ± 3.3 | 0.62 ± 0.01 | 0.013 ± 0.002 |
| ae | guard | 346 ± 120 (5) | 0/5 | 0.8 ± 0.4 | 0.58 ± 0.03 | 0.001 ± 0.000 |
| ae | guard_v2 | 47 ± 29 (5) | 0/5 | 6.6 ± 12.4 | 0.75 ± 0.18 | 0.008 ± 0.014 |

The head-to-reference shift is smaller here (2.54 / 2.25 / 1.30 head-std for ae / vae / iforest), but the head-calibrated EWMA still makes 531-652 FA/1000 ref. The reference-calibrated EWMA has the best AUROC of all rows (0.88 ae, 0.87 vae, 0.83 iforest) with delay 2.

## E2 / E2L, voraus-AD synthetic ramps (AE)
Cell = delay (missed k/5) ; FA/1000 on the 120 pre-onset cycles ; AUROC. Slopes in training-std per cycle (0.02 = 1 std after 50 cycles, 0.001 = after 1000). For the baselines the pre-onset FA is in-sample; see the zero-drift table for honest false alarms.

**E2, tasks, ae**
| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 7 (0) ; 667 ; 0.90 | 16 (0) ; 667 ; 0.87 | 22 (0) ; 667 ; 0.78 | 40 (0) ; 667 ; 0.58 | 40 (0) ; 667 ; 0.54 |
| frozen_ewma | 6 (0) ; 17 ; 0.99 | 8 (0) ; 17 ; 0.99 | 13 (0) ; 17 ; 0.98 | 19 (0) ; 17 ; 0.77 | 28 (0) ; 17 ; 0.67 |
| frozen_recheck100 | 3 (0) ; 667 ; 0.90 | 3 (0) ; 667 ; 0.87 | 8 (0) ; 667 ; 0.78 | 12 (0) ; 667 ; 0.58 | 12 (0) ; 667 ; 0.54 |
| frozen_recheckall100 | 34 (0) ; 500 ; 0.90 | 40 (0) ; 500 ; 0.87 | 40 (0) ; 500 ; 0.78 | 41 (0) ; 500 ; 0.58 | 42 (0) ; 500 ; 0.54 |
| conformal_adaptive | 34 (0) ; 37 ; 0.90 | 40 (0) ; 37 ; 0.87 | 40 (0) ; 37 ; 0.78 | 41 (0) ; 37 ; 0.58 | 42 (0) ; 37 ; 0.54 |
| finetune_recal | 7 (0) ; 667 ; 0.93 | 15 (0) ; 667 ; 0.78 | 18 (0) ; 667 ; 0.50 | 23 (0) ; 667 ; 0.36 | 32 (0) ; 667 ; 0.35 |
| guard | 9 (0) ; 0 ; 0.99 | 16 (0) ; 0 ; 0.99 | 24 (0) ; 0 ; 0.98 | 59 (0) ; 0 ; 0.97 | 126 (0) ; 0 ; 0.88 |
| guard_v2 | 20 (0) ; 0 ; 0.94 | 24 (0) ; 0 ; 0.94 | 32 (0) ; 0 ; 0.93 | 51 (0) ; 0 ; 0.92 | 93 (0) ; 0 ; 0.88 |

**E2, notask, ae**
| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 7 (0) ; 12 ; 0.99 | 16 (0) ; 12 ; 0.98 | 22 (0) ; 12 ; 0.96 | 73 (0) ; 12 ; 0.90 | 138 (0) ; 12 ; 0.79 |
| frozen_ewma | 7 (0) ; 17 ; 0.99 | 9 (0) ; 17 ; 0.98 | 19 (0) ; 17 ; 0.96 | 42 (0) ; 17 ; 0.93 | 74 (0) ; 17 ; 0.87 |
| frozen_recheck100 | 5 (0) ; 12 ; 0.99 | 10 (0) ; 12 ; 0.98 | 17 (0) ; 12 ; 0.96 | 19 (0) ; 12 ; 0.90 | 30 (0) ; 12 ; 0.79 |
| frozen_recheckall100 | 6 (0) ; 12 ; 0.99 | 13 (0) ; 12 ; 0.98 | 18 (0) ; 12 ; 0.96 | 19 (0) ; 12 ; 0.90 | 41 (0) ; 12 ; 0.79 |
| conformal_adaptive | 8 (0) ; 17 ; 0.99 | 16 (0) ; 17 ; 0.98 | 31 (0) ; 17 ; 0.96 | 73 (0) ; 17 ; 0.90 | 119 (0) ; 17 ; 0.79 |
| finetune_recal | 8 (0) ; 10 ; 0.99 | 16 (0) ; 10 ; 0.97 | 19 (0) ; 10 ; 0.95 | 56 (2) ; 10 ; 0.82 | – (5) ; 10 ; 0.56 |
| guard | 11 (0) ; 0 ; 0.99 | 18 (0) ; 0 ; 0.98 | 25 (0) ; 0 ; 0.96 | 54 (0) ; 0 ; 0.93 | 93 (0) ; 0 ; 0.83 |
| guard_v2 | 20 (0) ; 0 ; 0.89 | 24 (0) ; 0 ; 0.89 | 32 (0) ; 0 ; 0.87 | 52 (0) ; 0 ; 0.86 | 88 (0) ; 0 ; 0.85 |

**E2L (long horizon, 1200 cycles after onset), AE, slowest slope s = 0.001:** frozen_ewma 33 (0) ; 17 ; 0.92 (tasks) and 74 (0) ; 17 ; 0.98 (notask); guard 126 / 93 with FA 0; frozen 40 / 141; finetune_recal 32 with AUROC 0.32 (tasks) and 5/5 missed (notask). All E2L rows and the Isolation Forest tables are printed by the script and in `baselines_comparison_E2L.csv` / `_E2.csv`. Isolation Forest shows the same pattern (tasks: frozen_ewma delay 3-5 at FA 17 vs guard 7-125 at FA 0).

recheck50 / recheck200 (E2, ae): on `tasks` FA 667 at every slope; on `notask` recheck50 has FA 25 and delay 2-5 at every slope (alarms come from the lowered threshold, not from the drift, see below), recheck200 behaves like frozen at fast slopes (7 / 16 / 22 / 73) and gives 87 at s = 0.001.

### Zero-drift control: honest false alarms of the baselines
Same rules on the slope-0 streams (no fault at all). Alarms per 1000 cycles at stream order ≥ 120, i.e. on cycles never used for calibration.

| stream | cond | det | frozen | frozen_ewma | frozen_recheck100 | frozen_recheck50 | frozen_recheck200 | frozen_recheckall100 |
|---|---|---|---|---|---|---|---|---|
| E2 (332 cycles) | tasks | ae | 623 ± 0 | 85 ± 35 | 634 ± 12 | 695 ± 44 | 623 ± 0 | 32 ± 3 |
| E2 (332 cycles) | tasks | iforest | 625 ± 8 | 115 ± 27 | 650 ± 18 | 682 ± 14 | 637 ± 17 | 16 ± 13 |
| E2 (332 cycles) | notask | ae | 0 ± 0 | 9 ± 4 | 27 ± 5 | 93 ± 22 | 11 ± 7 | 18 ± 3 |
| E2 (332 cycles) | notask | iforest | 6 ± 3 | 35 ± 14 | 73 ± 44 | 154 ± 40 | 28 ± 11 | 17 ± 9 |
| E2L (1320 cycles) | tasks | ae | 669 ± 0 | 94 ± 40 | 732 ± 23 | 827 ± 59 | 687 ± 8 | 18 ± 3 |
| E2L (1320 cycles) | tasks | iforest | 665 ± 8 | 95 ± 31 | 747 ± 28 | 841 ± 22 | 688 ± 13 | 18 ± 3 |
| E2L (1320 cycles) | notask | ae | 6 ± 2 | 34 ± 6 | 109 ± 24 | 344 ± 24 | 47 ± 9 | 23 ± 2 |
| E2L (1320 cycles) | notask | iforest | 10 ± 1 | 41 ± 11 | 140 ± 71 | 412 ± 80 | 58 ± 10 | 19 ± 4 |

## E3, NIST UR5 (no fault: every alarm is a false alarm), FA/1000
| det | strategy | all | train cond (rep 3) | changed cond | changed rep 1 | changed rep 3 |
|---|---|---|---|---|---|---|
| ae | frozen | 802 ± 1 | 18 ± 0 | 843 ± 1 | 760 ± 0 | 782 ± 1 |
| ae | frozen_ewma | 877 ± 0 | 18 ± 0 | 922 ± 0 | 760 ± 0 | 1000 ± 0 |
| ae | frozen_recheck100 | 926 ± 0 | 18 ± 0 | 974 ± 0 | 920 ± 0 | 1000 ± 0 |
| ae | frozen_recheckall100 | 398 ± 3 | 18 ± 0 | 418 ± 3 | 572 ± 2 | 473 ± 8 |
| ae | conformal_adaptive | 24 ± 2 | 73 ± 0 | 21 ± 2 | 41 ± 5 | 18 ± 1 |
| ae | finetune_recal | 70 ± 1 | 655 ± 0 | 39 ± 1 | 113 ± 3 | 4 ± 2 |
| ae | guard | 33 ± 1 | 0 ± 0 | 35 ± 1 | 18 ± 3 | 43 ± 2 |
| ae | guard_v2 | 49 ± 0 | 18 ± 0 | 51 ± 0 | 33 ± 0 | 61 ± 0 |
| iforest | frozen | 124 ± 60 | 7 ± 12 | 130 ± 63 | 139 ± 75 | 127 ± 60 |
| iforest | frozen_ewma | 660 ± 74 | 18 ± 0 | 694 ± 78 | 653 ± 77 | 721 ± 85 |
| iforest | frozen_recheck100 | 244 ± 84 | 7 ± 12 | 257 ± 88 | 198 ± 75 | 316 ± 107 |
| iforest | frozen_recheckall100 | 57 ± 5 | 7 ± 12 | 60 ± 6 | 68 ± 11 | 79 ± 12 |
| iforest | conformal_adaptive | 13 ± 1 | 4 ± 10 | 14 ± 2 | 22 ± 2 | 9 ± 6 |
| iforest | finetune_recal | 62 ± 11 | 11 ± 12 | 65 ± 12 | 113 ± 32 | 30 ± 8 |
| iforest | guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| iforest | guard_v2 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

recheck50 / recheck200, all cycles: ae 930 / 907, iforest 553 / 156. Without the temperature channels (`nist_notemp`, all cycles): frozen 4 (ae) / 79 (iforest), frozen_ewma 8 / 559, recheck100 239 / 216, recheck50 947 / 408, recheck200 54 / 123, recheckall100 51 / 60, conformal_adaptive 11 / 15, finetune_recal 9 / 23, guard 2 / 0, guard_v2 0 / 0. The train-condition FA of the EWMA (18) is in-sample.

## What this means (honest reading)
1. **The literal periodic re-check (99th percentile of recent non-alarmed scores) is not a usable fix.** It can only lower the threshold, so on the long ME-AD stream it ends up alarming on 67-100% of healthy f1 reference cycles (N = 200 to 50) and on E3 it raises the false-alarm rate (ae 926 vs frozen 802 per 1000). Its short E2 delays are a side effect of the falling threshold: on the zero-drift stream E2L/notask it already makes 109 (ae) and 140 (iforest) false alarms per 1000 with N = 100, and 344 / 412 with N = 50, against 6 / 10 for frozen.
2. **The "re-check on all recent scores" version (recheckall100) behaves like conformal_adaptive: it trades alarms for masking.** On f1 it keeps FA low (20-24 per 1000 ref) and still detects the final fault (delay 2 for ae and vae), but its slow-phase alarm rate drops from 0.12-0.14 (frozen) to 0.02-0.03: the threshold follows the slow wear. On all16 the AE delay grows from 80 to 154. This is threshold-level masking, the same mechanism we report for conformal_adaptive.
3. **The EWMA chart is only as good as its calibration data.**
   - Calibrated on the healthy head of the ME-AD stream (the only pre-monitoring data in the CSVs), it alarms on 86-97% of reference cycles on f1, because the healthy operation later in the campaign scores 1.7-4.2 head-std higher. A practitioner would see an alarm storm and switch it off.
   - Calibrated on the mid-stream healthy reference window (in-sample FA ≈ 10 by construction), it is **the strongest detector in the f1 table**: delay 0, AUROC 1.00 for all three detectors, and 19-30% of slow-phase cycles alarm (frozen 12-14%, finetune 0%, guard ≤ 0.5%). On all16 it has the best AUROC (0.83-0.88). This is an in-sample, hindsight result, not a deployable baseline: with the limit set on the real calibration split, the same chart alarms on 87-95% of healthy cycles (section "Added check" at the end). It still supports the paper's main claim: the wear signal is present in the frozen score; smoothing it makes it clearer, adapting the model removes it.
   - The catch: this needs a long, known-healthy, *mid-stream* window to set the limit, chosen after the fact. Its FA/1000 ref is in-sample, so it is not a fair false-alarm comparison with the guard (2.7 / 0.4 / 3.9 FA/1000, out of sample).
   - On E2 with task changes, the per-task EWMA removes the task offsets (it uses the task id, like the guard): delays are shorter than the guard's at every slope (ae 6-28 vs 9-126 cycles) with AUROC 0.67-0.99. But its honest false-alarm rate on the zero-drift streams is 85-115 per 1000 with task changes and 9-41 without, against 0 pre-onset alarms for the guard. On E3 it is worse than frozen (ae 877, iforest 660 vs 802 / 124), because the changed NIST conditions have no calibration data and a smoothed shift alarms persistently.
4. **Net.** Neither textbook baseline beats the guard on false alarms under harmless changes (E2 tasks, E3). The EWMA on frozen scores beats the guard on delay and AUROC only where a good healthy calibration window exists, at a false-alarm cost of tens per 1000. On ME-AD such a window exists only in hindsight: calibrated on the real calibration split, the EWMA alarms on 87-95% of healthy cycles (section "Added check" below). The simple threshold re-check either collapses (literal rule) or masks the slow wear like conformal_adaptive (all-scores rule).

## Caveats
- EWMA calibration on E1 uses 25 cycles per op (200 on f1, 400 on all16); on E2 40 per task; on E3 55 cycles for one of six conditions. Small calibration sets are part of why the out-of-sample FA is above the nominal 10/1000.
- The EWMA FA in the calibration window itself is ≈ 10-18/1000 by construction; only the zero-drift table and the E1 head variant give out-of-sample false-alarm rates for it.
- Masking scores of the EWMA are not reported (smoothed statistic, different scale). Masking of the re-check variants is 0 by construction (same scores as frozen); their masking is at the alarm level (see alarm slow).
- λ = 0.2, N = 100, alpha = 0.01 were fixed before any result was seen and not tuned.

## Added check: EWMA calibrated on the real calibration split (ME-AD f1, `scripts/ewma_calib.py`)

The fair, deployable version of the chart sets its limit on the same 200 calibration cycles (ME-AD files 20-44) that set the plain frozen threshold. Those scores are not in the CSVs, so `scripts/ewma_calib.py` re-creates the frozen detectors.
- **Exact reproduction.** It uses the same code path (`fmask.stream.run_one`), the same seeds and the same devices as the saved runs: ae on CPU with 6 threads, vae and iforest on CUDA (`results/metrics/E1_runtime.csv`). All 15 re-created runs reproduce the saved E1f1_mid frozen scores **exactly** (max difference 0, alarms identical).
- **Thread count matters.** With 2, 4 or 12 CPU threads the AE scores differ by up to 0.0019 and some alarms change. The script therefore stops if a run does not match.
- **How the chart runs.** It runs per task over the calibration cycles and then on into the stream, with λ = 0.2 and the 99th percentile of the calibration EWMA as the limit, exactly as `baselines.ewma`.
- **Metrics:** `--ref label0 --slow-time 0.80 1.01`. Folder `results/csv/E1f1_baselines_cal`.

| detector | strategy | delay | missed | FA/1000 ref | AUROC | slow alarm rate |
|---|---|---|---|---|---|---|
| ae | frozen | 0.8 | 0/5 | 76.9 | 0.846 | 0.137 |
| ae | frozen_ewma_cal | 0.0 | 0/5 | 953.8 | 0.998 | 1.000 |
| vae | frozen | 2.0 | 0/5 | 79.5 | 0.704 | 0.120 |
| vae | frozen_ewma_cal | 0.0 | 0/5 | 866.9 | 0.999 | 0.999 |
| iforest | frozen | 0.0 | 0/5 | 55.4 | 0.964 | 0.130 |
| iforest | frozen_ewma_cal | 0.0 | 0/5 | 910.6 | 0.925 | 0.992 |

(means over seeds 0-4)

**Reading.** Calibrated fairly, the EWMA chart alarms on 87-95% of the healthy reference cycles, so it is unusable: an alarm storm, like the head-calibrated version. Its high AUROC only says that the smoothed score ranks the worn cycles above the healthy ones. Its good f1 result above (`frozen_ewma_refcal`) needs the limit to be set on the mid-stream reference window, which is part of the evaluated stream and was chosen after the fact. That result is in-sample and must not be presented as a deployable baseline. The underlying reason is the same as frozen's 77 FA/1000: healthy operation later in the campaign scores higher than the calibration files. Smoothing amplifies this shift, while it also amplifies the wear.
