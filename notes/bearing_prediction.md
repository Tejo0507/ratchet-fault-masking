# Bearing prediction (NASA IMS): written before any adaptive run on real wear

**Prediction frozen: 2026-12-12 22:45 (+0530).** At that time:
- `results/csv/BR_<bearing>/` held only `labels.csv`, `_frozen_meta.csv`, `_progress.log` and the `frozen` CSVs;
- no adaptive strategy had been run on any real bearing stream.

The probe runs (`results/csv/BRP_*`) use healthy cycles + synthetic ramps only: 1,800 runs, 0 failures.

Protocol: `notes/bearing_protocol.md`. Every table below is printed by `python -I scripts/bearing_test.py predict`. `... check` verifies that every table line here is reproduced. Per-run files:
- `results/metrics/bearing_prediction1_runs.csv`
- `results/metrics/bearing_probe_runs.csv`
- `results/metrics/bearing_prediction2.csv`

**What "missed" means.** No alarm in that phase. Slow = labels −1, from the 3σ RMS onset t_d to the last 50 files. Final = the last 50 files. The group call is ≥ 3/5 seeds.

## Deviation from the protocol (prediction 2 rule), made after the probe and before any real adaptive run

The protocol's rule was: missed iff s_real < s\*_probe, with s\* the boundary below which ≥ 3/5 seeds miss. The probe showed that this assumes something false for the recal variants. On the synthetic ramps, finetune_recal and adabn_recal miss **more** at **faster** ramps. For example, S1B4 AE finetune_recal in the final window misses 1, 2, 3, 5, 5, … of 5 as the slope rises.

This is exactly the model's recal mechanism: the threshold rises with the drift absorbed. But a single "misses below s\*" boundary cannot describe it, and the old code labelled these rows "miss at every slope", which was wrong.

New rule (used below): **prediction 2 = the probe's missed fraction at the real speed**, linearly interpolated in log(slope) between grid slopes and clamped at the grid ends. The call is missed iff that fraction is ≥ 0.5. The s\* column is kept for reading. "misses below x" is the usual boundary, and "misses above x" is the recal pattern. Only probe outcomes (healthy + synthetic) were seen when making this change.

## Phases and real speeds (detector independent)

| bearing | files (life) | train | calib | HI baseline mean / sd (g) | 3σ level (g) | onset t_d (file index) | stream: ref / slow / final cycles | slow-phase speed s_slow | final-phase speed s_final |
|---|---|---|---|---|---|---|---|---|---|
| S1B3 | 2156 | 647 | 323 | 0.1100 / 0.0068 | 0.1305 | 2006 | 1036 / 100 / 50 | 0.00242 | 0.487 |
| S1B4 | 2156 | 647 | 323 | 0.0762 / 0.0054 | 0.0924 | 1512 | 542 / 594 / 50 | 0.0072 | 0.089 |
| S2B1 | 984 | 295 | 148 | 0.0772 / 0.0011 | 0.0803 | 532 | 89 / 402 / 50 | 0.055 | 1.425 |
| S3B3 | 6324 | 1897 | 949 | 0.0662 / 0.0015 | 0.0706 | 5359 | 2513 / 915 / 50 | 0.026 | 1.243 |

Speeds are in training std per cycle of the RMS features, the same units as the probe ramps.

## Frozen inputs (frozen runs on the real streams)

| bearing | detector | thr0 (median of seeds) | margin m | k slow (score/cycle) | k final | frozen: seeds alarming in slow / final | frozen FA/1000 ref |
|---|---|---|---|---|---|---|---|
| S1B3 | ae | 0.2146 | 0.1662 | -0.362 | 0.229 | 5/5 / 5/5 | 153 |
| S1B3 | iforest | 0.6680 | 0.1493 | -0.000656 | 0.00199 | 5/5 / 5/5 | 166 |
| S1B4 | ae | 0.0475 | 0.0116 | -0.0012 | 0.0098 | 5/5 / 5/5 | 343 |
| S1B4 | iforest | 0.5075 | 0.0422 | -0.000311 | 0.00106 | 5/5 / 5/5 | 186 |
| S2B1 | ae | 0.0291 | 0.0132 | 0.017 | 3.153 | 5/5 / 5/5 | 22 |
| S2B1 | iforest | 0.5588 | 0.1327 | 0.000445 | 0.00273 | 5/5 / 5/5 | 11 |
| S3B3 | ae | 0.009162 | 0.002797 | 0.00161 | 0.588 | 5/5 / 5/5 | 119 |
| S3B3 | iforest | 0.5091 | 0.0739 | 0.000182 | 0.00482 | 5/5 / 5/5 | 85 |

What the frozen runs already show:
- **Many false alarms in the "healthy" stream.** Frozen alarms on 85–343 per 1000 healthy-reference cycles on S1B3, S1B4 and S3B3. The healthy part of the stream already differs from the first 45 % of life, as early-life changes in test 1 do.
- **Heavy-tailed scores.** The S1B3 and S1B4 AE scores are so spiky that the least-squares slope k is negative in the slow phase.
- **So the ratio rule 1a is not meaningful there.** It calls "missed" because k < 0, while chance alarms make "detected" very likely. The replay (prediction 1) keeps the real noise and is the primary call.

## Prediction 1 (masking model, from frozen runs + update code only)

- **1a** = the ME-AD ratio rule (missed iff k·L_max/m < 1).
- **1** = the replay in score units (primary; protocol section 7).
- The replay masking columns give the predicted masking score. Its **sign is positive in every row**: masking is predicted for every adaptive strategy.
- Guard = exact replay of its CUSUM + Mann-Kendall loop on the frozen score; its anchor never adapts on a single-task stream.

| bearing | detector | strategy | L_max | k·L/m slow (median) | k·L/m final (median) | 1a ratio rule: missed slow / final | 1 replay: missed slow / final | replay masking slow / final (median) |
|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | finetune | 77.4 | -169.101 | 104.670 | 5/5 / 0/5 | 0/5 / 0/5 | 0.24 / 7.37 |
| S1B3 | ae | finetune_recal | 77.4 | -169.101 | 104.670 | 5/5 / 0/5 | 0/5 / 0/5 | 0.24 / 7.37 |
| S1B3 | ae | adabn | 34.5 | -75.402 | 46.672 | 5/5 / 0/5 | 0/5 / 0/5 | 0.41 / 1.36 |
| S1B3 | ae | adabn_recal | 34.5 | -75.402 | 46.672 | 5/5 / 0/5 | 0/5 / 0/5 | 0.41 / 1.36 |
| S1B3 | ae | guard | ∞ (anchor = R) | – | – | – / – | 5/5 / 0/5 | – / – |
| S1B3 | iforest | finetune | 69.5 | -0.307 | 0.899 | 5/5 / 4/5 | 5/5 / 5/5 | 0.90 / 1.08 |
| S1B3 | iforest | finetune_recal | 69.5 | -0.307 | 0.899 | 5/5 / 4/5 | 5/5 / 5/5 | 0.90 / 1.08 |
| S1B3 | iforest | guard | ∞ (anchor = R) | – | – | – / – | 4/5 / 0/5 | – / – |
| S1B4 | ae | finetune | 77.4 | -8.047 | 57.987 | 5/5 / 0/5 | 0/5 / 0/5 | 0.75 / 0.69 |
| S1B4 | ae | finetune_recal | 77.4 | -8.047 | 57.987 | 5/5 / 0/5 | 0/5 / 0/5 | 0.75 / 0.69 |
| S1B4 | ae | adabn | 34.5 | -3.588 | 25.856 | 5/5 / 0/5 | 0/5 / 0/5 | 0.76 / 0.77 |
| S1B4 | ae | adabn_recal | 34.5 | -3.588 | 25.856 | 5/5 / 0/5 | 0/5 / 0/5 | 0.76 / 0.77 |
| S1B4 | ae | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |
| S1B4 | iforest | finetune | 69.5 | -0.491 | 1.876 | 5/5 / 0/5 | 0/5 / 0/5 | 1.19 / 0.68 |
| S1B4 | iforest | finetune_recal | 69.5 | -0.491 | 1.876 | 5/5 / 0/5 | 2/5 / 5/5 | 1.19 / 0.68 |
| S1B4 | iforest | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |
| S2B1 | ae | finetune | 77.4 | 69.839 | 11627.593 | 0/5 / 0/5 | 0/5 / 0/5 | 0.60 / 0.13 |
| S2B1 | ae | finetune_recal | 77.4 | 69.839 | 11627.593 | 0/5 / 0/5 | 0/5 / 0/5 | 0.60 / 0.13 |
| S2B1 | ae | adabn | 34.5 | 31.141 | 5184.729 | 0/5 / 0/5 | 0/5 / 0/5 | 0.78 / 0.22 |
| S2B1 | ae | adabn_recal | 34.5 | 31.141 | 5184.729 | 0/5 / 0/5 | 0/5 / 0/5 | 0.78 / 0.22 |
| S2B1 | ae | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |
| S2B1 | iforest | finetune | 69.5 | 0.235 | 1.500 | 5/5 / 0/5 | 1/5 / 5/5 | 0.83 / 1.05 |
| S2B1 | iforest | finetune_recal | 69.5 | 0.235 | 1.500 | 5/5 / 0/5 | 4/5 / 5/5 | 0.83 / 1.05 |
| S2B1 | iforest | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |
| S3B3 | ae | finetune | 77.4 | 34.266 | 10031.532 | 0/5 / 0/5 | 0/5 / 0/5 | 0.24 / 0.17 |
| S3B3 | ae | finetune_recal | 77.4 | 34.266 | 10031.532 | 0/5 / 0/5 | 0/5 / 0/5 | 0.24 / 0.17 |
| S3B3 | ae | adabn | 34.5 | 15.279 | 4473.047 | 0/5 / 0/5 | 0/5 / 0/5 | 0.46 / 0.33 |
| S3B3 | ae | adabn_recal | 34.5 | 15.279 | 4473.047 | 0/5 / 0/5 | 0/5 / 0/5 | 0.46 / 0.33 |
| S3B3 | ae | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |
| S3B3 | iforest | finetune | 69.5 | 0.166 | 4.554 | 5/5 / 0/5 | 0/5 / 0/5 | 0.84 / 0.76 |
| S3B3 | iforest | finetune_recal | 69.5 | 0.166 | 4.554 | 5/5 / 0/5 | 0/5 / 5/5 | 0.84 / 0.76 |
| S3B3 | iforest | guard | ∞ (anchor = R) | – | – | – / – | 0/5 / 0/5 | – / – |

**Prediction 1 in words.**
- **AE.** Every adaptive AE strategy keeps alarming in both phases on all four bearings (0/5 missed), and masks partly in scores. Predicted median masking score: 0.13–0.78; on S1B3's final phase 1.36 (adabn) and 7.37 (finetune).
  - The reason differs by bearing. On S1B3 and S1B4 alarms come from the noisy, heavy-tailed scores. On S2B1 and S3B3 the drift inside the memory, k·L, exceeds the margin by a factor of 15 to 11,600.
- **Isolation Forest.**
  - finetune_recal is predicted to miss the final phase on all four bearings (5/5).
  - finetune is predicted to miss the final phase on S1B3 and S2B1 (5/5 each).
  - Both iforest finetune variants are predicted to miss the slow phase on S1B3 (5/5); finetune_recal also on S2B1 (4/5).
- **Guard** (exact replay) misses only the S1B3 slow phase (AE 5/5, iforest 4/5).

## Masking stress test (healthy data + synthetic ramps; no real adaptive run)

**Probe missed (of 5) in the slow window, by slope**

| bearing | detector | strategy | s=0 | s=0.001 | s=0.003 | s=0.01 | s=0.03 | s=0.1 | s=0.3 | s=1 | s=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | finetune | 5 | 5 | 5 | 5 | 5 | 5 | 0 | 0 | 0 |
| S1B3 | ae | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | adabn_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | guard | 5 | 5 | 5 | 5 | 2 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | finetune | 5 | 5 | 5 | 3 | 3 | 1 | 0 | 0 | 0 |
| S1B3 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | guard | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S1B4 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | adabn_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | guard | 2 | 2 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | guard | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | finetune | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | finetune_recal | 0 | 0 | 3 | 4 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | adabn_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | guard | 5 | 5 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | guard | 5 | 5 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | adabn_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | guard | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | guard | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Probe missed (of 5) in the final window, by slope**

| bearing | detector | strategy | s=0 | s=0.001 | s=0.003 | s=0.01 | s=0.03 | s=0.1 | s=0.3 | s=1 | s=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | finetune | 5 | 5 | 5 | 4 | 5 | 5 | 5 | 5 | 5 |
| S1B3 | ae | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | ae | adabn_recal | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 3 | 3 |
| S1B3 | ae | guard | 5 | 5 | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B3 | iforest | guard | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S1B4 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | finetune_recal | 1 | 2 | 3 | 5 | 5 | 5 | 5 | 5 | 5 |
| S1B4 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | ae | adabn_recal | 0 | 1 | 2 | 5 | 5 | 5 | 5 | 5 | 5 |
| S1B4 | ae | guard | 5 | 4 | 4 | 1 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S1B4 | iforest | guard | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S2B1 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | finetune | 5 | 5 | 5 | 4 | 4 | 4 | 3 | 3 | 3 |
| S2B1 | ae | finetune_recal | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S2B1 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | ae | adabn_recal | 1 | 3 | 4 | 5 | 5 | 5 | 5 | 5 | 5 |
| S2B1 | ae | guard | 5 | 5 | 5 | 2 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S2B1 | iforest | guard | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S3B3 | ae | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | finetune | 3 | 4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| S3B3 | ae | finetune_recal | 0 | 1 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S3B3 | ae | adabn | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | ae | adabn_recal | 0 | 2 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| S3B3 | ae | guard | 5 | 3 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | finetune | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | finetune_recal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| S3B3 | iforest | guard | 0 | 0 | 3 | 4 | 4 | 4 | 4 | 4 | 4 |

Notes on the probe:
- s=0 is the healthy-only stream. Its "missed" count shows whether a strategy alarms at all on healthy data, for example AE finetune on S1B3 never does.
- The guard with Isolation Forest misses the final window at every slope on S1B3, S1B4 and S2B1. Its trend test is reset after each alarm, and the 50-cycle final window rarely holds a new CUSUM + MK alarm.
- The ramps shift only the RMS channels. Real wear also changes kurtosis, skewness and crest factor (protocol section 4), so prediction 2 can underpredict detection.

## Prediction 2 (stress-test boundary mapped onto the real speed)

| bearing | detector | strategy | s*_probe slow | real s_slow | probe missed frac at s_slow | prediction 2 slow | s*_probe final | real s_final | probe missed frac at s_final | prediction 2 final |
|---|---|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | frozen | no miss on grid | 0.00242 | 0.00 | detected | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | ae | finetune | misses below 0.173 | 0.00242 | 1.00 | missed | missed at every slope | 0.487 | 1.00 | missed |
| S1B3 | ae | finetune_recal | no miss on grid | 0.00242 | 0.00 | detected | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | ae | adabn | no miss on grid | 0.00242 | 0.00 | detected | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | ae | adabn_recal | no miss on grid | 0.00242 | 0.00 | detected | misses above 0.173 | 0.487 | 0.60 | missed |
| S1B3 | ae | guard | misses below 0.017 | 0.00242 | 1.00 | missed | misses below 0.017 | 0.487 | 0.00 | detected |
| S1B3 | iforest | frozen | no miss on grid | 0.00242 | 0.00 | detected | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | iforest | finetune | misses below 0.055 | 0.00242 | 1.00 | missed | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | iforest | finetune_recal | no miss on grid | 0.00242 | 0.00 | detected | no miss on grid | 0.487 | 0.00 | detected |
| S1B3 | iforest | guard | missed at every slope | 0.00242 | 1.00 | missed | missed at every slope | 0.487 | 1.00 | missed |
| S1B4 | ae | frozen | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | ae | finetune | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | ae | finetune_recal | no miss on grid | 0.0072 | 0.00 | detected | misses above 0.00173 | 0.089 | 1.00 | missed |
| S1B4 | ae | adabn | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | ae | adabn_recal | no miss on grid | 0.0072 | 0.00 | detected | misses above 0.00548 | 0.089 | 1.00 | missed |
| S1B4 | ae | guard | misses below 0.00548 | 0.0072 | 0.16 | detected | misses below 0.00548 | 0.089 | 0.00 | detected |
| S1B4 | iforest | frozen | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | iforest | finetune | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | iforest | finetune_recal | no miss on grid | 0.0072 | 0.00 | detected | no miss on grid | 0.089 | 0.00 | detected |
| S1B4 | iforest | guard | misses below 0.00173 | 0.0072 | 0.00 | detected | missed at every slope | 0.089 | 1.00 | missed |
| S2B1 | ae | frozen | no miss on grid | 0.055 | 0.00 | detected | no miss on grid | 1.425 | 0.00 | detected |
| S2B1 | ae | finetune | no miss on grid | 0.055 | 0.00 | detected | missed at every slope | 1.425 | 0.60 | missed |
| S2B1 | ae | finetune_recal | misses below 0.017 | 0.055 | 0.00 | detected | missed at every slope | 1.425 | 1.00 | missed |
| S2B1 | ae | adabn | no miss on grid | 0.055 | 0.00 | detected | no miss on grid | 1.425 | 0.00 | detected |
| S2B1 | ae | adabn_recal | no miss on grid | 0.055 | 0.00 | detected | missed at every slope | 1.425 | 1.00 | missed |
| S2B1 | ae | guard | misses below 0.00548 | 0.055 | 0.00 | detected | misses below 0.00548 | 1.425 | 0.00 | detected |
| S2B1 | iforest | frozen | no miss on grid | 0.055 | 0.00 | detected | no miss on grid | 1.425 | 0.00 | detected |
| S2B1 | iforest | finetune | no miss on grid | 0.055 | 0.00 | detected | no miss on grid | 1.425 | 0.00 | detected |
| S2B1 | iforest | finetune_recal | no miss on grid | 0.055 | 0.00 | detected | no miss on grid | 1.425 | 0.00 | detected |
| S2B1 | iforest | guard | misses below 0.00173 | 0.055 | 0.00 | detected | missed at every slope | 1.425 | 1.00 | missed |
| S3B3 | ae | frozen | no miss on grid | 0.026 | 0.00 | detected | no miss on grid | 1.243 | 0.00 | detected |
| S3B3 | ae | finetune | no miss on grid | 0.026 | 0.00 | detected | missed at every slope | 1.243 | 0.60 | missed |
| S3B3 | ae | finetune_recal | no miss on grid | 0.026 | 0.00 | detected | misses above 0.00173 | 1.243 | 1.00 | missed |
| S3B3 | ae | adabn | no miss on grid | 0.026 | 0.00 | detected | no miss on grid | 1.243 | 0.00 | detected |
| S3B3 | ae | adabn_recal | no miss on grid | 0.026 | 0.00 | detected | misses above 0.00173 | 1.243 | 1.00 | missed |
| S3B3 | ae | guard | no miss on grid | 0.026 | 0.00 | detected | misses below 0.00173 | 1.243 | 0.00 | detected |
| S3B3 | iforest | frozen | no miss on grid | 0.026 | 0.00 | detected | no miss on grid | 1.243 | 0.00 | detected |
| S3B3 | iforest | finetune | no miss on grid | 0.026 | 0.00 | detected | no miss on grid | 1.243 | 0.00 | detected |
| S3B3 | iforest | finetune_recal | no miss on grid | 0.026 | 0.00 | detected | no miss on grid | 1.243 | 0.00 | detected |
| S3B3 | iforest | guard | no miss on grid | 0.026 | 0.00 | detected | misses above 0.00173 | 1.243 | 0.80 | missed |

**Sanity check (in sample, because frozen's real outcome was already known):** prediction 2 calls frozen "detected" in both phases on all bearings and detectors. Observed: 5/5 detected everywhere (frozen inputs table).

## Where the two predictions disagree (the interesting cases for Phase 3)

- **AE recal variants, final phase** (finetune_recal and adabn_recal on S1B4, S2B1, S3B3; adabn_recal on S1B3):
  - prediction 1 says detected;
  - prediction 2 says missed, because on the synthetic ramps the recalibrated threshold climbs with the drift.
- **AE finetune, final phase on S2B1 and S3B3, and both phases on S1B3:** prediction 2 says missed, prediction 1 says detected.
- **Isolation Forest, final phase:** prediction 1 says missed (5/5), prediction 2 says detected. This covers finetune_recal on every bearing and finetune on S1B3 and S2B1.
- **Guard with Isolation Forest, final phase:**
  - prediction 1 (exact replay) says detected;
  - prediction 2 says missed on all four bearings.
  - The replay should win; this tests how well a synthetic probe stands in for the real stream.
- **Masking sign:** prediction 1 predicts positive masking scores (adaptive score rise smaller than frozen's) for every adaptive AE and iforest strategy in both phases. Prediction 2 makes no masking-score call.

Phase 3 (adaptive strategies on the real streams) has **not** been run. It waits for the user's go.
