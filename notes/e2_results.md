# E2 results: detection delay vs. drift speed (voraus-AD, synthetic ramps)

**Run.** `scripts/run_e2.py` (plan / run / metrics / report), 12 Dec 2026.
- Hardware: CPU (FMASK_DEVICE=cpu), 4 workers with 2 torch threads each, because E1 was still running on the GPU.
- Jobs: 950, none failed. Wall time 75 min (4518 s).
- Every number below comes from `results/metrics/E2_ramp_per_run.csv`. That file is built from the score CSVs in `results/csv/E2_ramp/<condition>_s<slope>/`.

## Setup (fixed before the run)

**Data.** voraus-AD normal variant PRE_A, split by time: train 474, calib 142, stream 332 cycles, 36 channels.

**Ramp.** `inject_ramp` adds a linear drift to the 18 torque/current channels.
- Onset: stream cycle 120.
- Slope: in training-std per cycle. The five slopes are 0.02, 0.01, 0.005, 0.002 and 0.001, so the drift reaches 1 std after 50, 100, 200, 500 and 1000 cycles.
- Horizon: only 212 cycles follow the onset. By the end of the stream the drift is therefore 4.2 / 2.1 / 1.06 / 0.42 / 0.21 std.
- Labels: cycles at or after the onset are 1; the 120 pre-onset cycles are 0.

**Task conditions.**
- `tasks` (primary): `simulate_task_changes` with 3 tasks cycled in segments of 40 cycles, offset_std 0.5 and speed ±10 %. Every task appears once before the onset, and the onset falls at the start of a task-0 segment.
- `notask` (control): no task changes.

**Strategies, detectors and seeds.**
- Library defaults throughout. The guard sees the simulated task id.
- AE: all 8 strategies plus 5 guard ablations.
- Isolation Forest: no adabn.
- Seeds 0-4.

**Metrics.** `compute_metrics.py --ref label0`, so the reference is the pre-onset cycles.
- **delay:** cycles from the onset to the first alarm. The mean is over the seeds that detected the ramp; `k/5` is the number of missed runs.
- **FA/1000:** alarms per 1000 pre-onset cycles.
- **AUROC:** pre-onset vs. post-onset cycles.
- **masking:** 1 − rise/rise_frozen, with z-scores taken on the pre-onset cycles.
  - Not applicable to guard, whose scores are CUSUM statistics.
  - Trivially 0 for the conformal variants, whose scores equal frozen.

## Findings (plain English)

### 1. With task changes, every baseline alarm is meaningless

Healthy pre-onset false alarms per 1000 cycles:
- frozen, finetune(_recal), adabn and conformal: 667, which is exactly the two foreign tasks;
- adabn_recal: 333;
- conformal_adaptive: 37.

At the slow speeds the AE AUROC of these baselines falls to 0.35-0.63. Their "delays" measure task alarms, not drift detection:
- 0 cycles for finetune and adabn;
- about 40 cycles for frozen and conformal, which is where the next foreign-task segment starts.

Guard is the only method with 0 false alarms in every run, in both conditions and with both detectors. It still detects every ramp:
- AE delay from fast to slow: 9 / 16 / 24 / 59 / 126 cycles;
- AE AUROC: 0.88-0.995;
- Isolation Forest gives a similar picture.

### 2. Adaptation masks slow drift even without task changes

On the clean `notask` stream, at ramps of 2 std per 100 cycles or faster, all AE strategies detect within about 8-18 cycles.

At slower ramps the adaptive models learn the drift away:
- adabn misses 5/5 at s ≤ 0.002;
- adabn_recal misses 2/5 already at s = 0.005;
- finetune_recal misses 2/5 at s = 0.002;
- finetune and finetune_recal both miss 5/5 at s = 0.001.

AE masking scores for finetune and adabn are 0.83-0.98 at every speed. Where these strategies still detect fast ramps, they do so before the update window absorbs the drift. Even then, their score rise is about 85-95 % smaller than frozen's.

AE AUROC at s = 0.001:

| frozen | finetune | adabn | guard |
|---|---|---|---|
| 0.79 | 0.56 | 0.52 | 0.83 |

### 3. Guard is the fastest detector at slow speeds

AE guard delay in `notask`, compared with frozen:

| slope | guard | frozen |
|---|---|---|
| 0.002 | 54 | 73 |
| 0.001 | 93 | 138 |

At s = 0.002, finetune_recal's 56 is not comparable: it only counts the 3/5 seeds that detected. At fast speeds guard is 2-4 cycles slower than frozen.

For Isolation Forest at s = 0.001, guard's delay is 64 (`notask`). The frozen Isolation Forest delay there comes from a chance alarm (see caveats).

Guard ablations:
- **guard_nocusum** (MK only) is slightly faster at slow speeds but raises false alarms in `notask` (5/1000).
- **guard_noreset and guard_noupdate** lose AUROC under task changes (0.79 and 0.76, against 0.88 for guard at s = 0.001). Without task changes they are identical to guard, as expected.
- **guard_gap** never alarms without task changes (AUROC 0.5), as designed.

## Caveats and things that look odd

- **Short horizon.** The two slowest ramps reach only 0.42 and 0.21 std by the end of the stream, so the "1000-cycle" ramps are only partly developed.
- **Delay covers detected runs only.** It is averaged over the seeds that detected the ramp; always read it together with the missed count.
- **Some Isolation Forest delays are chance alarms.** The "delay 19" of Isolation Forest frozen and finetune(_recal) at the slow speeds is the alarm on stream cycle 139, which goes off with almost no drift (0.02 std). A single alarm like this cannot be told apart from the healthy false-alarm rate (8/1000).
- **Masking ratios under `tasks` at s ≤ 0.002 are unstable.** Values such as 2.61, 12.7 and −5.6 appear because frozen's rise is tiny next to the score spread the tasks cause. Read masking only where frozen's rise is clearly positive: at fast speeds, or in `notask`.
- **Recalibration only moves thresholds.** finetune_recal equals finetune and adabn_recal equals adabn in AUROC and masking, by construction.
- **Limited scope.** These are synthetic ramps on one dataset variant with simulated tasks, and the guard is given the oracle task id.

**Figure:** `notes/e2_delay_vs_speed.png`. AE only; delay and missed rate vs. ramp speed; top row `tasks`, bottom row `notask`.

## Tables (mean ± 95 % t-interval over 5 seeds; delay cells read "delay / missed")
<!-- TABLES (generated by run_e2.py report) -->

### tasks / ae: delay (mean ± 95% CI over detected seeds) / missed

| strategy | s=0.02 (50 cyc) | s=0.01 (100 cyc) | s=0.005 (200 cyc) | s=0.002 (500 cyc) | s=0.001 (1000 cyc) |
|---|---|---|---|---|---|
| frozen | 7 ± 1 / 0/5 | 16 ± 0 / 0/5 | 22 ± 8 / 0/5 | 40 ± 0 / 0/5 | 40 ± 0 / 0/5 |
| finetune | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 |
| finetune_recal | 7 ± 0 / 0/5 | 15 ± 0 / 0/5 | 18 ± 2 / 0/5 | 23 ± 12 / 0/5 | 32 ± 14 / 0/5 |
| adabn | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 | 0 ± 0 / 0/5 |
| adabn_recal | 6 ± 0 / 0/5 | 10 ± 3 / 0/5 | 16 ± 2 / 0/5 | 27 ± 14 / 0/5 | 32 ± 14 / 0/5 |
| conformal | 9 ± 0 / 0/5 | 17 ± 2 / 0/5 | 35 ± 3 / 0/5 | 40 ± 0 / 0/5 | 40 ± 0 / 0/5 |
| conformal_adaptive | 34 ± 2 / 0/5 | 40 ± 0 / 0/5 | 40 ± 0 / 0/5 | 41 ± 1 / 0/5 | 42 ± 1 / 0/5 |
| guard | 9 ± 0 / 0/5 | 16 ± 0 / 0/5 | 24 ± 1 / 0/5 | 59 ± 4 / 0/5 | 126 ± 9 / 0/5 |
| guard_nocusum | 9 ± 1 / 0/5 | 13 ± 2 / 0/5 | 22 ± 2 / 0/5 | 42 ± 8 / 0/5 | 103 ± 32 / 0/5 |
| guard_nomk | 9 ± 0 / 0/5 | 16 ± 0 / 0/5 | 24 ± 1 / 0/5 | 59 ± 4 / 0/5 | 126 ± 9 / 0/5 |
| guard_noreset | 9 ± 0 / 0/5 | 16 ± 0 / 0/5 | 24 ± 1 / 0/5 | 70 ± 5 / 0/5 | 129 ± 1 / 0/5 |
| guard_noupdate | 9 ± 0 / 0/5 | 16 ± 0 / 0/5 | 24 ± 1 / 0/5 | 50 ± 14 / 0/5 | 100 ± 51 / 0/5 |
| guard_gap | 12 ± 0 / 0/5 | 12 ± 0 / 0/5 | 22 ± 5 / 0/5 | 63 ± 6 / 0/5 | 112 ± 53 / 0/5 |

#### tasks / ae: false alarms per 1000 pre-onset cycles

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 |
| finetune | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 |
| finetune_recal | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 |
| adabn | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 |
| adabn_recal | 333 ± 0 | 333 ± 0 | 333 ± 0 | 333 ± 0 | 333 ± 0 |
| conformal | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 | 667 ± 0 |
| conformal_adaptive | 37 ± 6 | 37 ± 6 | 37 ± 6 | 37 ± 6 | 37 ± 6 |
| guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_nocusum | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_nomk | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_noreset | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_noupdate | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_gap | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

#### tasks / ae: AUROC (pre-onset vs post-onset)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0.905 ± 0.006 | 0.867 ± 0.001 | 0.780 ± 0.016 | 0.583 ± 0.012 | 0.543 ± 0.014 |
| finetune | 0.932 ± 0.003 | 0.780 ± 0.019 | 0.502 ± 0.017 | 0.362 ± 0.024 | 0.352 ± 0.018 |
| finetune_recal | 0.932 ± 0.003 | 0.780 ± 0.019 | 0.502 ± 0.017 | 0.362 ± 0.024 | 0.352 ± 0.018 |
| adabn | 0.908 ± 0.015 | 0.735 ± 0.011 | 0.665 ± 0.010 | 0.626 ± 0.004 | 0.622 ± 0.003 |
| adabn_recal | 0.908 ± 0.015 | 0.735 ± 0.011 | 0.665 ± 0.010 | 0.626 ± 0.004 | 0.622 ± 0.003 |
| conformal | 0.905 ± 0.006 | 0.867 ± 0.001 | 0.780 ± 0.016 | 0.583 ± 0.012 | 0.543 ± 0.014 |
| conformal_adaptive | 0.905 ± 0.006 | 0.867 ± 0.001 | 0.780 ± 0.016 | 0.583 ± 0.012 | 0.543 ± 0.014 |
| guard | 0.995 ± 0.000 | 0.990 ± 0.003 | 0.978 ± 0.002 | 0.965 ± 0.010 | 0.882 ± 0.019 |
| guard_nocusum | 0.995 ± 0.000 | 0.990 ± 0.003 | 0.978 ± 0.002 | 0.963 ± 0.010 | 0.878 ± 0.016 |
| guard_nomk | 0.995 ± 0.000 | 0.990 ± 0.003 | 0.978 ± 0.002 | 0.965 ± 0.010 | 0.882 ± 0.019 |
| guard_noreset | 0.994 ± 0.000 | 0.990 ± 0.003 | 0.976 ± 0.002 | 0.939 ± 0.013 | 0.786 ± 0.028 |
| guard_noupdate | 0.992 ± 0.001 | 0.985 ± 0.004 | 0.969 ± 0.004 | 0.840 ± 0.020 | 0.764 ± 0.036 |
| guard_gap | 0.903 ± 0.013 | 0.903 ± 0.013 | 0.893 ± 0.015 | 0.758 ± 0.018 | 0.739 ± 0.016 |

#### tasks / ae: masking score (1 - rise/rise_frozen)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.89 ± 0.02 | 0.86 ± 0.02 | 1.01 ± 0.02 | 2.61 ± 0.43 | 12.69 ± 7.19 |
| finetune_recal | 0.89 ± 0.02 | 0.86 ± 0.02 | 1.01 ± 0.02 | 2.61 ± 0.43 | 12.69 ± 7.19 |
| adabn | 0.93 ± 0.01 | 0.90 ± 0.01 | 0.79 ± 0.02 | -0.11 ± 0.24 | -5.59 ± 3.65 |
| adabn_recal | 0.93 ± 0.01 | 0.90 ± 0.01 | 0.79 ± 0.02 | -0.11 ± 0.24 | -5.59 ± 3.65 |
| conformal | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| conformal_adaptive | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### tasks / iforest: delay (mean ± 95% CI over detected seeds) / missed

| strategy | s=0.02 (50 cyc) | s=0.01 (100 cyc) | s=0.005 (200 cyc) | s=0.002 (500 cyc) | s=0.001 (1000 cyc) |
|---|---|---|---|---|---|
| frozen | 7 ± 1 / 0/5 | 14 ± 7 / 0/5 | 19 ± 1 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 |
| finetune | 7 ± 9 / 0/5 | 4 ± 3 / 0/5 | 5 ± 3 / 0/5 | 5 ± 3 / 0/5 | 6 ± 3 / 0/5 |
| finetune_recal | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 |
| conformal | 19 ± 1 / 0/5 | 19 ± 0 / 0/5 | 28 ± 15 / 0/5 | 42 ± 4 / 0/5 | 43 ± 5 / 0/5 |
| conformal_adaptive | 121 ± 63 / 0/5 | 92 ± 16 / 0/5 | 124 ± 36 / 0/5 | 170 ± 12 / 0/5 | 175 ± 12 / 0/5 |
| guard | 7 ± 1 / 0/5 | 10 ± 1 / 0/5 | 15 ± 2 / 0/5 | 22 ± 1 / 0/5 | 125 ± 4 / 0/5 |

#### tasks / iforest: false alarms per 1000 pre-onset cycles

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 653 ± 24 | 653 ± 24 | 653 ± 24 | 653 ± 24 | 653 ± 24 |
| finetune | 347 ± 52 | 347 ± 52 | 347 ± 52 | 347 ± 52 | 347 ± 52 |
| finetune_recal | 270 ± 49 | 270 ± 49 | 270 ± 49 | 270 ± 49 | 270 ± 49 |
| conformal | 228 ± 152 | 228 ± 152 | 228 ± 152 | 228 ± 152 | 228 ± 152 |
| conformal_adaptive | 42 ± 10 | 42 ± 10 | 42 ± 10 | 42 ± 10 | 42 ± 10 |
| guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

#### tasks / iforest: AUROC (pre-onset vs post-onset)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0.885 ± 0.034 | 0.818 ± 0.036 | 0.728 ± 0.037 | 0.604 ± 0.033 | 0.562 ± 0.018 |
| finetune | 0.738 ± 0.029 | 0.636 ± 0.035 | 0.557 ± 0.029 | 0.483 ± 0.024 | 0.460 ± 0.026 |
| finetune_recal | 0.738 ± 0.029 | 0.636 ± 0.035 | 0.557 ± 0.029 | 0.483 ± 0.024 | 0.460 ± 0.026 |
| conformal | 0.885 ± 0.034 | 0.818 ± 0.036 | 0.728 ± 0.037 | 0.604 ± 0.033 | 0.562 ± 0.018 |
| conformal_adaptive | 0.885 ± 0.034 | 0.818 ± 0.036 | 0.728 ± 0.037 | 0.604 ± 0.033 | 0.562 ± 0.018 |
| guard | 0.994 ± 0.002 | 0.993 ± 0.001 | 0.991 ± 0.002 | 0.971 ± 0.012 | 0.930 ± 0.030 |

#### tasks / iforest: masking score (1 - rise/rise_frozen)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.30 ± 0.07 | 0.53 ± 0.05 | 0.69 ± 0.05 | 1.04 ± 0.10 | 1.41 ± 0.22 |
| finetune_recal | 0.30 ± 0.07 | 0.53 ± 0.05 | 0.69 ± 0.05 | 1.04 ± 0.10 | 1.41 ± 0.22 |
| conformal | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| conformal_adaptive | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### notask / ae: delay (mean ± 95% CI over detected seeds) / missed

| strategy | s=0.02 (50 cyc) | s=0.01 (100 cyc) | s=0.005 (200 cyc) | s=0.002 (500 cyc) | s=0.001 (1000 cyc) |
|---|---|---|---|---|---|
| frozen | 7 ± 1 / 0/5 | 16 ± 0 / 0/5 | 22 ± 8 / 0/5 | 73 ± 2 / 0/5 | 138 ± 22 / 0/5 |
| finetune | 8 ± 1 / 0/5 | 16 ± 0 / 0/5 | 22 ± 8 / 0/5 | 112 ± 65 / 0/5 | – / 5/5 |
| finetune_recal | 8 ± 1 / 0/5 | 16 ± 1 / 0/5 | 19 ± 0 / 0/5 | 56 ± 79 / 2/5 | – / 5/5 |
| adabn | 8 ± 1 / 0/5 | 16 ± 0 / 0/5 | 19 ± 0 / 0/5 | – / 5/5 | – / 5/5 |
| adabn_recal | 9 ± 1 / 0/5 | 17 ± 2 / 0/5 | 19 ± 0 / 2/5 | – / 5/5 | – / 5/5 |
| conformal | 9 ± 0 / 0/5 | 17 ± 2 / 0/5 | 35 ± 4 / 0/5 | 77 ± 7 / 0/5 | 157 ± 14 / 0/5 |
| conformal_adaptive | 8 ± 1 / 0/5 | 16 ± 0 / 0/5 | 31 ± 8 / 0/5 | 73 ± 2 / 0/5 | 119 ± 12 / 0/5 |
| guard | 11 ± 1 / 0/5 | 18 ± 1 / 0/5 | 25 ± 1 / 0/5 | 54 ± 5 / 0/5 | 93 ± 8 / 0/5 |
| guard_nocusum | 11 ± 1 / 0/5 | 18 ± 1 / 0/5 | 25 ± 1 / 0/5 | 44 ± 4 / 0/5 | 85 ± 14 / 0/5 |
| guard_nomk | 9 ± 0 / 0/5 | 16 ± 0 / 0/5 | 24 ± 1 / 0/5 | 54 ± 5 / 0/5 | 92 ± 8 / 0/5 |
| guard_noreset | 11 ± 1 / 0/5 | 18 ± 1 / 0/5 | 25 ± 1 / 0/5 | 54 ± 5 / 0/5 | 93 ± 8 / 0/5 |
| guard_noupdate | 11 ± 1 / 0/5 | 18 ± 1 / 0/5 | 25 ± 1 / 0/5 | 54 ± 5 / 0/5 | 93 ± 8 / 0/5 |
| guard_gap | – / 5/5 | – / 5/5 | – / 5/5 | – / 5/5 | – / 5/5 |

#### notask / ae: false alarms per 1000 pre-onset cycles

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 12 ± 6 | 12 ± 6 | 12 ± 6 | 12 ± 6 | 12 ± 6 |
| finetune | 12 ± 6 | 12 ± 6 | 12 ± 6 | 12 ± 6 | 12 ± 6 |
| finetune_recal | 10 ± 5 | 10 ± 5 | 10 ± 5 | 10 ± 5 | 10 ± 5 |
| adabn | 13 ± 6 | 13 ± 6 | 13 ± 6 | 13 ± 6 | 13 ± 6 |
| adabn_recal | 10 ± 9 | 10 ± 9 | 10 ± 9 | 10 ± 9 | 10 ± 9 |
| conformal | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| conformal_adaptive | 17 ± 0 | 17 ± 0 | 17 ± 0 | 17 ± 0 | 17 ± 0 |
| guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_nocusum | 5 ± 6 | 5 ± 6 | 5 ± 6 | 5 ± 6 | 5 ± 6 |
| guard_nomk | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_noreset | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_noupdate | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| guard_gap | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

#### notask / ae: AUROC (pre-onset vs post-onset)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0.987 ± 0.002 | 0.976 ± 0.003 | 0.956 ± 0.003 | 0.902 ± 0.010 | 0.794 ± 0.021 |
| finetune | 0.985 ± 0.001 | 0.974 ± 0.001 | 0.950 ± 0.001 | 0.815 ± 0.019 | 0.558 ± 0.020 |
| finetune_recal | 0.985 ± 0.001 | 0.974 ± 0.001 | 0.950 ± 0.001 | 0.815 ± 0.019 | 0.558 ± 0.020 |
| adabn | 0.985 ± 0.002 | 0.973 ± 0.003 | 0.920 ± 0.012 | 0.621 ± 0.028 | 0.524 ± 0.014 |
| adabn_recal | 0.985 ± 0.002 | 0.973 ± 0.003 | 0.920 ± 0.012 | 0.621 ± 0.028 | 0.524 ± 0.014 |
| conformal | 0.987 ± 0.002 | 0.976 ± 0.003 | 0.956 ± 0.003 | 0.902 ± 0.010 | 0.794 ± 0.021 |
| conformal_adaptive | 0.987 ± 0.002 | 0.976 ± 0.003 | 0.956 ± 0.003 | 0.902 ± 0.010 | 0.794 ± 0.021 |
| guard | 0.989 ± 0.001 | 0.982 ± 0.003 | 0.961 ± 0.002 | 0.925 ± 0.015 | 0.834 ± 0.012 |
| guard_nocusum | 0.990 ± 0.001 | 0.983 ± 0.004 | 0.963 ± 0.004 | 0.930 ± 0.015 | 0.843 ± 0.017 |
| guard_nomk | 0.989 ± 0.001 | 0.981 ± 0.003 | 0.960 ± 0.003 | 0.920 ± 0.016 | 0.817 ± 0.010 |
| guard_noreset | 0.989 ± 0.001 | 0.982 ± 0.003 | 0.961 ± 0.002 | 0.925 ± 0.015 | 0.834 ± 0.012 |
| guard_noupdate | 0.989 ± 0.001 | 0.982 ± 0.003 | 0.961 ± 0.002 | 0.925 ± 0.015 | 0.834 ± 0.012 |
| guard_gap | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |

#### notask / ae: masking score (1 - rise/rise_frozen)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.90 ± 0.01 | 0.86 ± 0.02 | 0.83 ± 0.01 | 0.83 ± 0.01 | 0.92 ± 0.03 |
| finetune_recal | 0.90 ± 0.01 | 0.86 ± 0.02 | 0.83 ± 0.01 | 0.83 ± 0.01 | 0.92 ± 0.03 |
| adabn | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.96 ± 0.01 | 0.98 ± 0.02 |
| adabn_recal | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.95 ± 0.00 | 0.96 ± 0.01 | 0.98 ± 0.02 |
| conformal | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| conformal_adaptive | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### notask / iforest: delay (mean ± 95% CI over detected seeds) / missed

| strategy | s=0.02 (50 cyc) | s=0.01 (100 cyc) | s=0.005 (200 cyc) | s=0.002 (500 cyc) | s=0.001 (1000 cyc) |
|---|---|---|---|---|---|
| frozen | 7 ± 1 / 0/5 | 14 ± 7 / 0/5 | 19 ± 1 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 |
| finetune | 8 ± 6 / 0/5 | 15 ± 5 / 0/5 | 19 ± 1 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 |
| finetune_recal | 9 ± 5 / 0/5 | 13 ± 6 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 | 19 ± 0 / 0/5 |
| conformal | 19 ± 1 / 0/5 | 19 ± 0 / 0/5 | 41 ± 37 / 0/5 | 143 ± 42 / 1/5 | – / 5/5 |
| conformal_adaptive | 19 ± 1 / 0/5 | 29 ± 28 / 0/5 | 66 ± 36 / 0/5 | 112 ± 14 / 0/5 | 128 ± 5 / 0/5 |
| guard | 7 ± 1 / 0/5 | 8 ± 3 / 0/5 | 13 ± 5 / 0/5 | 21 ± 4 / 0/5 | 64 ± 10 / 0/5 |

#### notask / iforest: false alarms per 1000 pre-onset cycles

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 8 ± 0 | 8 ± 0 | 8 ± 0 | 8 ± 0 | 8 ± 0 |
| finetune | 70 ± 39 | 70 ± 39 | 70 ± 39 | 70 ± 39 | 70 ± 39 |
| finetune_recal | 12 ± 9 | 12 ± 9 | 12 ± 9 | 12 ± 9 | 12 ± 9 |
| conformal | 5 ± 6 | 5 ± 6 | 5 ± 6 | 5 ± 6 | 5 ± 6 |
| conformal_adaptive | 22 ± 16 | 22 ± 16 | 22 ± 16 | 22 ± 16 | 22 ± 16 |
| guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

#### notask / iforest: AUROC (pre-onset vs post-onset)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0.989 ± 0.004 | 0.982 ± 0.005 | 0.968 ± 0.005 | 0.922 ± 0.008 | 0.863 ± 0.014 |
| finetune | 0.967 ± 0.005 | 0.940 ± 0.009 | 0.875 ± 0.013 | 0.679 ± 0.010 | 0.543 ± 0.013 |
| finetune_recal | 0.967 ± 0.005 | 0.940 ± 0.009 | 0.875 ± 0.013 | 0.679 ± 0.010 | 0.543 ± 0.013 |
| conformal | 0.989 ± 0.004 | 0.982 ± 0.005 | 0.968 ± 0.005 | 0.922 ± 0.008 | 0.863 ± 0.014 |
| conformal_adaptive | 0.989 ± 0.004 | 0.982 ± 0.005 | 0.968 ± 0.005 | 0.922 ± 0.008 | 0.863 ± 0.014 |
| guard | 0.996 ± 0.001 | 0.993 ± 0.003 | 0.990 ± 0.005 | 0.980 ± 0.012 | 0.978 ± 0.010 |

#### notask / iforest: masking score (1 - rise/rise_frozen)

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.48 ± 0.05 | 0.55 ± 0.04 | 0.63 ± 0.04 | 0.79 ± 0.01 | 0.94 ± 0.02 |
| finetune_recal | 0.48 ± 0.05 | 0.55 ± 0.04 | 0.63 ± 0.04 | 0.79 ± 0.01 | 0.94 ± 0.02 |
| conformal | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| conformal_adaptive | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
