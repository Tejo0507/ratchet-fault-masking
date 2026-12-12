# E3 results: false alarms under harmless condition changes (NIST UR5)

Runner: `scripts/run_e3.py`. Score CSVs: `results/csv/E3_nist/` (main) and `results/csv/E3_nist_notemp/` (sensitivity). Metrics: `results/metrics/E3_nist*_{per_run,per_condition,summary}.csv`. Figure: `notes/e3_false_alarms.png`. All numbers are the mean ± 95% t-interval over 5 seeds (0-4).

## In plain English
E3 is the other side of E1. On ME-AD, self-updating detectors hide real wear. Here the robot (a UR5) has no fault at all. Only harmless things change: payload, speed and a cold start. Every alarm is therefore a false alarm. The question is whether self-updating cuts these false alarms compared with a frozen detector.

- **With all channels, yes, by a lot, for the AE.** The frozen AE alarms on 80% of the stream. Every self-updating or threshold-adapting strategy brings that down to 0.8-7%. Fine-tuning brings it down to 0.8%.
- **But that frozen 80% is almost entirely a temperature effect.** The joint temperatures barely move during the training recording, so any later temperature difference looks huge. Without the six joint-temperature channels, the frozen AE makes only 4 false alarms per 1000 cycles, and updating gains nothing.
- **Isolation Forest is the fairer test, and there the gain is modest.** Its frozen rate is 124/1000 (79 without temperature). Plain fine-tuning (refitting) does not help (98, or 90 without temperature). Re-calibrated fine-tuning and adaptive conformal thresholds do help (62 and 13 per 1000; 23 and 15 without temperature).
- **The guard makes the fewest false alarms everywhere:** 33/1000 for the AE with temperature, 0-2/1000 otherwise.

## Setup
- **Data.** `fmask.data.nist.load_split(train_condition=0, window=125, calib_stride=25)`.
  - Train: rep 1 of FullSpeed / 1.6 lb, 1 s windows with stride 63, 136 windows.
  - Calib: rep 2 of the same condition, 267 overlapping windows.
  - Stream: rep 3 of the training condition (55 windows), then reps 1, 2, 3 of the five other conditions. That is 1098 non-overlapping 1 s windows, all label 0.
- **Channels (main).** The loader's default 60 channels: positions, velocities, currents, accelerations, torques, control currents and joint temperatures.
- **No degradation run.** The NIST folder has no defined degradation run. Besides the 18 recordings there is only one xlsx with six static position deviations. All of the data is therefore treated as no-fault, and no separate degradation table is given.
- **Detectors and strategies.**
  - Detectors: AE and Isolation Forest.
  - Strategies: frozen, finetune, finetune_recal, adabn, adabn_recal, conformal, conformal_adaptive and guard, with library defaults and nothing tuned.
  - iforest × {adabn, adabn_recal} are skipped because Isolation Forest has no BatchNorm.
  - The guard on iforest adapts by refitting (its automatic fallback).
- **Runs.** 70 jobs per set (14 combinations × 5 seeds), 0 failures. They ran on the GPU (FMASK_DEVICE=cuda, 2 workers, torch threads 2).
  - Wall time: 134 s for the main set and 189 s for the sensitivity set.
  - Sum of job times for the main set: 230 s.
- **Metric.** False alarms per 1000 stream cycles, i.e. alarms / cycles × 1000, since every cycle is healthy. The nominal rate at α = 0.01 is 10.

### Windowing change (backward compatible)
- **The problem.** The original loader cut 2 s non-overlapping windows. That gave only 27 calibration windows, so the "99th percentile" was simply the largest or second-largest score.
- **The new option.** `load_split` has a new argument, `calib_stride`. Its default is `None`, which means stride = window: exactly the old behaviour, checked in `tests/test_e3.py`.
- **What E3 uses.**
  - 1 s windows with `calib_stride=25`, which gives 267 calibration windows.
  - These are still cut only from the held-out healthy rep-2 recording. No extra data and no stream data are used.
  - The overlapping windows cover many phase offsets of the 15-25 s motion.
- **Why 1 s windows.** They double the stream to 1098 cycles, which gives finer false-alarm resolution. They also make each condition's first visit (55-83 windows) longer than the guard's K + Kb = 30 hold.
- **Stream windows** stay non-overlapping.

## Table 1: false alarms per 1000 cycles (main set, all channels)
- "train cond" is the 55 stream windows of the training condition (rep 3).
- "changed cond" is all the other conditions.
- "rep 1" and "rep 3" are the first and last visits of the changed conditions.

| det | strategy | FA/1000 all | FA/1000 train cond (rep 3) | FA/1000 changed cond | changed, rep 1 | changed, rep 3 |
|---|---|---|---|---|---|---|
| ae | frozen | 802 ± 1 | 18 ± 0 | 843 ± 1 | 760 ± 0 | 782 ± 1 |
| ae | finetune | 8 ± 1 | 18 ± 0 | 7 ± 1 | 18 ± 0 | 2 ± 2 |
| ae | finetune_recal | 70 ± 1 | 655 ± 0 | 39 ± 1 | 113 ± 3 | 4 ± 2 |
| ae | adabn | 60 ± 2 | 36 ± 0 | 61 ± 2 | 81 ± 10 | 52 ± 2 |
| ae | adabn_recal | 29 ± 5 | 18 ± 0 | 29 ± 5 | 47 ± 0 | 31 ± 1 |
| ae | conformal | 802 ± 1 | 18 ± 0 | 843 ± 1 | 760 ± 0 | 782 ± 1 |
| ae | conformal_adaptive | 24 ± 2 | 73 ± 0 | 21 ± 2 | 41 ± 5 | 18 ± 1 |
| ae | guard | 33 ± 1 | 0 ± 0 | 35 ± 1 | 18 ± 3 | 43 ± 2 |
| iforest | frozen | 124 ± 60 | 7 ± 12 | 130 ± 63 | 139 ± 75 | 127 ± 60 |
| iforest | finetune | 98 ± 13 | 11 ± 20 | 102 ± 14 | 84 ± 19 | 114 ± 17 |
| iforest | finetune_recal | 62 ± 11 | 11 ± 12 | 65 ± 12 | 113 ± 32 | 30 ± 8 |
| iforest | conformal | 100 ± 48 | 4 ± 10 | 105 ± 50 | 109 ± 53 | 103 ± 50 |
| iforest | conformal_adaptive | 13 ± 1 | 4 ± 10 | 14 ± 2 | 22 ± 2 | 9 ± 6 |
| iforest | guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

## Table 2: alarm rate per condition (%, main set)

| det | strategy | 0: Full/1.6lb (train) | 1: Full/4.5lb | 2: Half/1.6lb | 3: Half/4.5lb | 4: cold/Full/4.5lb | 5: cold/Half/4.5lb |
|---|---|---|---|---|---|---|---|
| ae | frozen | 1.8 ± 0.0 | 100.0 ± 0.0 | 59.6 ± 0.3 | 66.1 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ae | finetune | 1.8 ± 0.0 | 2.9 ± 0.0 | 0.0 ± 0.0 | 0.6 ± 0.3 | 0.6 ± 0.0 | 0.0 ± 0.0 |
| ae | finetune_recal | 65.5 ± 0.0 | 15.8 ± 0.6 | 4.9 ± 0.0 | 0.4 ± 0.0 | 1.3 ± 0.4 | 0.0 ± 0.0 |
| ae | adabn | 3.6 ± 0.0 | 3.8 ± 0.4 | 8.3 ± 0.0 | 4.4 ± 0.3 | 8.4 ± 1.8 | 5.7 ± 0.0 |
| ae | adabn_recal | 1.8 ± 0.0 | 2.9 ± 0.0 | 7.8 ± 0.0 | 0.4 ± 0.0 | 4.8 ± 2.9 | 0.0 ± 0.0 |
| ae | conformal | 1.8 ± 0.0 | 100.0 ± 0.0 | 59.6 ± 0.3 | 66.1 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| ae | conformal_adaptive | 7.3 ± 0.0 | 6.3 ± 0.9 | 0.5 ± 0.0 | 1.6 ± 0.2 | 2.0 ± 0.6 | 1.2 ± 0.0 |
| ae | guard | 0.0 ± 0.0 | 2.9 ± 0.0 | 3.1 ± 0.3 | 4.2 ± 0.0 | 3.0 ± 0.6 | 3.9 ± 0.3 |
| iforest | frozen | 0.7 ± 1.2 | 11.0 ± 5.0 | 2.0 ± 1.9 | 0.3 ± 0.2 | 40.6 ± 15.3 | 15.8 ± 12.3 |
| iforest | finetune | 1.1 ± 2.0 | 27.9 ± 4.7 | 0.1 ± 0.3 | 1.0 ± 0.5 | 31.0 ± 3.5 | 0.0 ± 0.0 |
| iforest | finetune_recal | 1.1 ± 1.2 | 16.0 ± 2.9 | 3.2 ± 2.8 | 0.3 ± 0.2 | 18.2 ± 2.2 | 0.0 ± 0.0 |
| iforest | conformal | 0.4 ± 1.0 | 8.8 ± 5.4 | 0.9 ± 1.2 | 0.3 ± 0.2 | 35.4 ± 13.1 | 11.1 ± 7.9 |
| iforest | conformal_adaptive | 0.4 ± 1.0 | 2.6 ± 0.4 | 0.1 ± 0.3 | 0.3 ± 0.5 | 5.2 ± 1.0 | 0.0 ± 0.0 |
| iforest | guard | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

## Table 3: sensitivity without the joint-temperature channels (`E3_nist_notemp`, 54 channels)
This set was added after the main results showed that the scores are dominated by temperature (see the diagnostic below). It is a secondary analysis, not part of the original design.

| det | strategy | FA/1000 all | train cond | changed cond | changed, rep 1 | changed, rep 3 |
|---|---|---|---|---|---|---|
| ae | frozen | 4 ± 0 | 18 ± 0 | 3 ± 0 | 3 ± 0 | 3 ± 0 |
| ae | finetune | 3 ± 1 | 18 ± 0 | 2 ± 1 | 3 ± 0 | 2 ± 1 |
| ae | finetune_recal | 9 ± 3 | 18 ± 0 | 9 ± 3 | 21 ± 10 | 3 ± 0 |
| ae | adabn | 5 ± 0 | 18 ± 0 | 5 ± 0 | 3 ± 0 | 8 ± 0 |
| ae | adabn_recal | 5 ± 3 | 18 ± 0 | 4 ± 3 | 6 ± 8 | 3 ± 0 |
| ae | conformal | 4 ± 0 | 18 ± 0 | 3 ± 0 | 3 ± 0 | 3 ± 0 |
| ae | conformal_adaptive | 11 ± 1 | 18 ± 0 | 10 ± 1 | 11 ± 2 | 11 ± 0 |
| ae | guard | 2 ± 1 | 0 ± 0 | 2 ± 1 | 0 ± 0 | 3 ± 1 |
| iforest | frozen | 79 ± 35 | 4 ± 10 | 83 ± 36 | 89 ± 32 | 76 ± 36 |
| iforest | finetune | 90 ± 23 | 36 ± 16 | 93 ± 23 | 71 ± 21 | 107 ± 31 |
| iforest | finetune_recal | 23 ± 4 | 15 ± 10 | 23 ± 4 | 27 ± 12 | 16 ± 4 |
| iforest | conformal | 62 ± 25 | 0 ± 0 | 65 ± 26 | 74 ± 24 | 61 ± 32 |
| iforest | conformal_adaptive | 15 ± 4 | 7 ± 20 | 15 ± 4 | 20 ± 4 | 14 ± 5 |
| iforest | guard | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |

Per-condition rates for this set are in `results/metrics/E3_nist_notemp_per_condition.csv`. For iforest frozen, the false alarms sit in the 4.5 lb full-speed conditions: 19% for Full/4.5lb and 24% for cold/Full/4.5lb.

## Findings
1. **Self-updating does cut false alarms under harmless changes, but how much depends on how far the frozen detector is thrown.**
   - With temperature channels, the frozen AE alarms on 80% of cycles. finetune brings that to 0.8% and adabn_recal to 2.9%.
   - Without temperature channels, the frozen AE is already at 0.4% and updating gains nothing.
   - For Isolation Forest, re-calibrated fine-tuning cuts false alarms by about 2-3× (124 → 62; 79 → 23 without temperature), and adaptive conformal by about 5-10×.
   - Plain refitting without re-calibration does not help Isolation Forest.
2. **The false-alarm reduction comes from the same mechanism that masks wear in E1.**
   - The strategies that cut false alarms most here (finetune, conformal_adaptive) are the ones that hid the wear in E1.
   - E3 shows the price of frozen detectors; E1 shows the price of adapting. Together they are the trade-off.
3. **The guard is the only strategy that is low on both sides.**
   - Its false-alarm rate is 0-35 per 1000 here; it was 1-4 per 1000 reference cycles in E1.
   - In E1 it still detected the wear in every seed (0/5 missed), but more slowly for the AE: a delay of 346 vs 80 cycles on all16.
   - With Isolation Forest it never alarmed at all in E3, yet in E1 it detected the wear with a delay of 52 cycles.

## Suspicious points and caveats
- **The scores are dominated by temperature.**
  - Under the frozen AE, train-window scores are about 0.1, calib (rep 2, same condition) about 39, and the calib 99th percentile is 375.
  - The largest shift between train and calib is in JOINT_TEMP_J2, at 44 training standard deviations. The joint temperatures are almost constant within the training recording, so their scaler standard deviation is tiny.
  - The main-set frozen false alarms are therefore mostly "temperature differs from rep 1" alarms. Table 3 shows the effect of removing them.
- **finetune_recal on the AE alarms on 65% of the training-condition windows.** After the first fine-tune on about 20 stream windows, the threshold re-estimated on the calibration set falls from 375 to 23, and then to 1.7 after 3 updates. The updated model fits the calib recording better than the stream it was tuned on. This is the temperature effect again: it disappears without the temperature channels (18/1000).
- **adabn_recal: AdaBN on 10 windows inflates the calib threshold to about 6×10⁴.** The batch statistics of near-constant channels are tiny, so calib windows explode. It still yields few alarms, but for a degenerate reason.
- **AE results are nearly identical across seeds (CI ≈ 0).** The temperature-dominated scores make the alarm decisions seed-independent. The 18/1000 on the training condition is the same single window in every run.
- **The top calib quantile comes from one event.** With overlapping calib windows, the top 1% (about 3 windows near 375) are overlapping views of one event. The threshold is better resolved than with 27 windows, but it is not 267 independent samples.

## Addendum (12 Dec 2026): guard_v2 on E3

guard_v2 (frozen defaults, `notes/guard_v2_design.md`) was run on both channel sets for the AE and Isolation Forest, 5 seeds each: 20 jobs, GPU, 0 failures. Score CSVs: `results/csv/E3_guardv2_nist/` and `results/csv/E3_guardv2_nist_notemp/`. Metrics: `results/metrics/E3_guardv2_nist{,_notemp}_{per_run,per_condition,summary}.csv` (same `run_e3.py metrics`). The E3 figure and table in `paper/` now include guard_v2. Every cycle is healthy, so every alarm is a false alarm. Mean ± 95% t-interval over seeds 0-4; the frozen and guard rows are repeated for comparison.

All 60 channels (`E3_nist`), FA per 1000 cycles:

| det | strategy | all | train cond (rep 3) | changed cond | changed, rep 1 | changed, rep 3 |
|---|---|---|---|---|---|---|
| ae | frozen | 801.6 ± 0.5 | 18.2 ± 0.0 | 843.0 ± 0.5 | 759.6 ± 0.0 | 782.1 ± 1.5 |
| ae | guard | 33.2 ± 0.6 | 0.0 ± 0.0 | 34.9 ± 0.7 | 18.4 ± 3.1 | 43.2 ± 1.8 |
| ae | guard_v2 | 49.2 ± 0.0 | 18.2 ± 0.0 | 50.8 ± 0.0 | 32.6 ± 0.0 | 60.5 ± 0.0 |
| iforest | frozen | 124.2 ± 60.4 | 7.3 ± 12.4 | 130.4 ± 63.4 | 138.9 ± 75.2 | 127.4 ± 60.5 |
| iforest | guard | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| iforest | guard_v2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Without temperature (`E3_nist_notemp`), FA per 1000 cycles:

| det | strategy | all | train cond (rep 3) | changed cond | changed, rep 1 | changed, rep 3 |
|---|---|---|---|---|---|---|
| ae | frozen | 3.6 ± 0.0 | 18.2 ± 0.0 | 2.9 ± 0.0 | 3.0 ± 0.0 | 2.6 ± 0.0 |
| ae | guard | 2.2 ± 1.0 | 0.0 ± 0.0 | 2.3 ± 1.1 | 0.0 ± 0.0 | 3.2 ± 1.5 |
| ae | guard_v2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| iforest | frozen | 79.2 ± 34.8 | 3.6 ± 10.1 | 83.2 ± 36.4 | 89.0 ± 32.4 | 75.8 ± 36.3 |
| iforest | guard | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| iforest | guard_v2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

Observations:
- With all channels the AE guard_v2 makes 49 FA/1000 (guard: 33), about 16x fewer than frozen (802). It alarms on the same single training-condition window as frozen (18.2/1000); the guard does not.
- Without temperature the AE guard_v2 makes no false alarm (guard: 2.2).
- Isolation Forest guard_v2 never alarms, in either set.
- The AE results are almost seed-independent (CI ≈ 0), as for the other AE strategies (temperature-dominated scores).
