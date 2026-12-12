# Masking boundary: predicting when a self-updating detector misses slow wear

## Frozen prediction (written before any new slope was run)

**Prediction frozen: 2026-12-12 19:22 (+0530).** At that time no folder `results/csv/E2B_boundary` or `results/csv/E2BS_boundary` existed. The table was printed by `python scripts/masking_boundary.py --frozen-prediction`, which reads only the frozen E2/E2L runs, the zero-slope frozen runs and the strategy settings.

New runs (condition `notask`, seeds 0-4, slopes not in SLOPES):
- **E2B** = `results/csv/E2B_boundary`, long horizon (1200 cycles after onset, GPU, like E2L).
- **E2BS** = `results/csv/E2BS_boundary`, short horizon (212 cycles after onset, CPU, like E2). Added because with the long horizon the fixed-threshold strategies are predicted to never miss (see the model), so only the short horizon can test their boundary.

| new run | detector | strategy | predicted boundary s* | predicted missed (of 5) at s=0.0012, s=0.0018, s=0.0025, s=0.003, s=0.004, s=0.0055 |
|---|---|---|---|---|
| E2B (1200 cyc) | ae | finetune | no miss predicted | 0, 0, 0, 0, 0, 0 |
| E2B (1200 cyc) | ae | finetune_recal | 0.0023 | 5, 5, 0, 0, 0, 0 |
| E2B (1200 cyc) | ae | adabn | no miss predicted | 0, 0, 0, 0, 0, 0 |
| E2B (1200 cyc) | ae | adabn_recal | 0.0045 | 5, 5, 5, 5, 4, 0 |
| E2B (1200 cyc) | iforest | finetune | no miss predicted | 0, 0, 0, 0, 0, 0 |
| E2B (1200 cyc) | iforest | finetune_recal | no miss predicted | 0, 0, 0, 0, 0, 0 |
| E2BS (212 cyc) | ae | finetune | 0.0013 | 3, 0, 0, 0, 0, 0 |
| E2BS (212 cyc) | ae | finetune_recal | 0.0022 | 5, 5, 0, 0, 0, 0 |
| E2BS (212 cyc) | ae | adabn | 0.0027 | 5, 5, 5, 0, 0, 0 |
| E2BS (212 cyc) | ae | adabn_recal | 0.0043 | 5, 5, 5, 5, 4, 0 |

(The rest of this note was written after the runs.)

## Headline

- A plain model with no fitted knobs predicts when the self-updating detectors miss a slow ramp. Its inputs come from frozen runs and from the update settings in the code; no adaptive outcome is used.
- **In sample (E2 + E2L, `notask`, 300 adaptive runs):** the model agrees with the observed missed/detected outcome in 0.97 of runs (the "never missed" guess gets 0.82), and with the ≥ 3/5 call in 57/60 groups. Spearman between predicted and observed missed fraction is 0.96.
- **Out of sample (new slopes, prediction frozen first, 300 adaptive runs):** run agreement 0.96 (the "never missed" guess gets 0.70), 60/60 groups agree on the ≥ 3/5 call, and Spearman of the missed fraction is 0.93. Every boundary that was predicted was confirmed within one slope step.
- **Where it fails:** (1) with task changes, where the alarms come from the tasks, not the drift; (2) Isolation Forest masking scores, which the model underpredicts a lot; (3) the ME-AD post-hoc check: the model explains why finetune misses, but it cannot explain why finetune_recal still alarms.

## The model (plain version)

1. **Drift.** The ramp adds `D(t) = s · (t − onset)` training stds to the 18 torque/current channels.
2. **Memory.** A self-updating detector keeps re-centring on the data it recently updated on. Call the drift level it treats as normal `R(t)`. It is a weighted mean of the drift over its memory. So the detector only "sees" the drift that built up inside its memory:

   `e(t) = D(t) − R(t)`, which settles at about `s · L`,

   where `L` is the lag of the memory behind the present, in cycles. `L` follows from the update code alone (table T1).
3. **Gain.** The frozen detector's score is `score(t) = b(t) + G(d)`:
   - `b(t)` is the healthy score of cycle t;
   - `G(d)` is the extra score that a drift of d std adds.

   For the AE, theory says `G(d) ≈ 0.5 d²`, because the AE cannot reconstruct an offset, and 18 of 36 channels carry it. The frozen runs give `a = 0.489` (table T2).
4. **Alarm, fixed threshold** (finetune, adabn): alarm when `b(t) + G(e(t)) > thr0`.
5. **Alarm, recalibrated threshold** (finetune_recal, adabn_recal): the threshold is re-estimated on the held-out calibration cycles. For the updated model those cycles look shifted by `−R(t)`, so the threshold rises by about `G(R(t))`. Alarm when `b(t) + G(e(t)) > thr0 + G(R(t))`. Once `R` is larger than `e`, which happens after about two memory lengths, an alarm becomes almost impossible. This is why the recal variants miss **more** than the plain ones on long streams.
6. **Back-of-envelope boundary** (fixed threshold, long horizon). The detector misses when even its largest seen drift stays under the margin `m = thr0 − typical healthy score`:

   `G(s · L_max) < m`, so `s* ≈ d* / L_max` with `d* = G⁻¹(m)`.

   For the linear case this is `s* = m / (g · L)`.
7. **Full prediction.** Steps 4–5 are replayed cycle by cycle, on the real healthy score sequence `b(t)` of each seed and with the real update schedule. Predicted missed means no alarm at any cycle after the onset. The **boundary s\*** is the slope below which at least 3 of 5 seeds are predicted missed. It is found on a grid of 241 slopes from 0.0002 to 0.05.

The replay matters because of noise. A run counts as "detected" if any single cycle crosses the threshold. So a healthy cycle that sits close to the threshold can be pushed over it by a small seen drift. This is why the replayed s* is about half the back-of-envelope s0 (table T3). It also explains the long-horizon result: over 1200 cycles the healthy stream itself crosses thr0 at 6–10 cycles (table T2, last column). A fixed-threshold detector therefore always "detects" eventually, by luck and not because of the drift. The model predicts this.

## How each input was measured (never from an adaptive run's outcome)

- **L (memory lag): from the code** (`src/fmask/strategies/adaptive.py`, `src/fmask/detectors/ae.py`, `iforest.py`). The script reads the defaults with `inspect`, so no number is typed in by hand.
  - adabn recomputes the BN statistics on the last W cycles. Every N cycles, `R` becomes the window mean.
  - finetune (AE) trains in train mode, so the BN running means move with PyTorch's default momentum on every batch. Per update `R ← r·R + (1−r)·window mean`, with `r = 0.9^(epochs × batches)`. The weight changes from Adam at lr 1e-4 are ignored.
  - finetune (Isolation Forest) refits the forest on the window, so `R` = window mean.
  - Updates happen after each chunk of N cycles, so a cycle is scored with the model from the last chunk boundary. This gives the range `L_min – L_max`.
- **b(t) (healthy score per cycle): new frozen runs with slope 0** on exactly the same streams. They were made with `run_e2.py run --slopes 0 --strategies frozen`:
  - `results/csv/E2Z_zero` on CPU, like E2;
  - `results/csv/E2LZ_zero` on GPU, like E2L;
  - both conditions, both detectors, seeds 0-4.

  Their pre-onset scores equal the E2/E2L frozen scores exactly (max difference 0.0). These are frozen-only inputs; they were run before the prediction was frozen.
- **G(d) (gain per drift): frozen runs at all five slopes minus the slope-0 run, cycle by cycle.** I took the median gain in drift bins, made it monotone, and pooled over seeds. It is measured separately per experiment, condition and detector.
- **thr0 (calibration threshold) per seed: read off the frozen alarms.** I used the midpoint between the largest non-alarming score and the smallest alarming score. Frozen alarms when score > thr0, and the calibration scores themselves are not saved.
- **Out-of-sample prediction:** it uses only the E2L inputs (for E2B) or the E2 inputs (for E2BS).

### T1. Memory, from the update code

| strategy (detector) | update rule from the code | lag L of R(t) behind the drift, cycles |
|---|---|---|
| adabn | every 10 cycles, BN statistics recomputed on the last 50 cycles | 25.5 – 34.5 |
| finetune (ae) | every 20 cycles, 3 epochs on the last 100 cycles; BN running mean moves with momentum 0.1 per batch (batch 32) (12 batches, so 0.282 of the old mean is kept) | 58.4 – 77.4 |
| finetune (iforest) | every 20 cycles, forest refit on the last 100 cycles | 50.5 – 69.5 |

### T2. Frozen inputs

| exp | condition | detector | thr0 (median of 5 seeds) | median healthy score | margin m | drift d* = G^-1(m), std | AE fit a in G = a d^2 | slope-0 cycles above thr0 after onset (min–max over seeds) |
|---|---|---|---|---|---|---|---|---|
| E2 | notask | ae | 0.0492 | 0.0341 | 0.0152 | 0.176 | 0.489 | 0–0 |
| E2 | notask | iforest | 0.5392 | 0.4480 | 0.0928 | 0.288 | – | 1–2 |
| E2 | tasks | ae | 0.0492 | 0.1494 | -0.0997 | 0.000 | 0.460 | 132–132 |
| E2 | tasks | iforest | 0.5388 | 0.5693 | -0.0246 | 0.000 | – | 130–133 |
| E2L | notask | ae | 0.0496 | 0.0341 | 0.0153 | 0.177 | 0.489 | 6–10 |
| E2L | notask | iforest | 0.5392 | 0.4480 | 0.0928 | 0.285 | – | 11–14 |
| E2L | tasks | ae | 0.0495 | 0.1505 | -0.1007 | 0.000 | 0.444 | 802–803 |
| E2L | tasks | iforest | 0.5388 | 0.5693 | -0.0245 | 0.000 | – | 787–803 |

- With task changes the margin is negative: the typical healthy score is already above the threshold, because two of the three tasks alarm all the time.
- Isolation Forest's slope-0 stream crosses the threshold at 1-2 cycles after onset even in E2. One of these is stream cycle 139, the "chance alarm at delay 19" noted in `notes/e2_results.md`. That cycle makes every Isolation Forest run "detect".

### T3. Predicted boundaries (in-sample settings)

| exp (cycles after onset) | condition | detector | strategy | back-of-envelope s0 = d*/L_max | predicted boundary s* (>= 3/5 seeds missed below) |
|---|---|---|---|---|---|
| E2 (212) | notask | ae | finetune | 0.0023 | 0.0013 |
| E2 (212) | notask | ae | finetune_recal | (n/a, threshold moves) | 0.0022 |
| E2 (212) | notask | ae | adabn | 0.0051 | 0.0027 |
| E2 (212) | notask | ae | adabn_recal | (n/a, threshold moves) | 0.0043 |
| E2 (212) | notask | iforest | finetune | 0.0041 | no miss above 0.0002 |
| E2 (212) | notask | iforest | finetune_recal | (n/a, threshold moves) | no miss above 0.0002 |
| E2L (1200) | notask | ae | finetune | 0.0023 | no miss above 0.0002 |
| E2L (1200) | notask | ae | finetune_recal | (n/a, threshold moves) | 0.0023 |
| E2L (1200) | notask | ae | adabn | 0.0051 | no miss above 0.0002 |
| E2L (1200) | notask | ae | adabn_recal | (n/a, threshold moves) | 0.0045 |
| E2L (1200) | notask | iforest | finetune | 0.0041 | no miss above 0.0002 |
| E2L (1200) | notask | iforest | finetune_recal | (n/a, threshold moves) | no miss above 0.0002 |

**In words.**
- adabn has the shorter memory (L ≈ 30), so it sees less drift and masks up to faster ramps (s* ≈ 0.003-0.005) than finetune (L ≈ 70, s* ≈ 0.001-0.002).
- Recalibration moves the boundary to faster ramps: about 0.0022 instead of 0.0013 for finetune, and 0.0043 instead of 0.0027 for adabn, on the 212-cycle stream.
- On a long stream the fixed-threshold variants never miss, but only because of chance healthy alarms. Their masking score is still 0.99-1.00.

## Results on the existing runs (E2, E2L; in sample for the model form, but no outcome was used to set any input)

### T4. Sanity check: the replay applied to frozen itself (e = D)

| exp | condition | detector | frozen runs | missed pred / obs | median abs delay error, cycles | Spearman delay |
|---|---|---|---|---|---|---|
| E2 | notask | ae | 25 | 0 / 0 | 0.0 | 0.99 |
| E2 | notask | iforest | 25 | 0 / 0 | 0.0 | 0.87 |
| E2 | tasks | ae | 25 | 0 / 0 | 0.0 | 1.00 |
| E2 | tasks | iforest | 25 | 0 / 0 | 0.0 | 0.30 |
| E2B | notask | ae | 30 | 0 / 0 | 0.0 | 0.98 |
| E2B | notask | iforest | 30 | 0 / 0 | 0.0 | – |
| E2BS | notask | ae | 30 | 0 / 0 | 0.0 | 0.98 |
| E2L | notask | ae | 25 | 0 / 0 | 0.0 | 0.99 |
| E2L | notask | iforest | 25 | 0 / 0 | 0.0 | 0.87 |
| E2L | tasks | ae | 25 | 0 / 0 | 0.0 | 0.99 |
| E2L | tasks | iforest | 25 | 0 / 0 | 0.0 | 0.30 |

(This only checks the bookkeeping: G is measured on these same frozen runs. For E2B, every Isolation Forest delay is 19, so the Spearman is undefined.)

### T5. Agreement, adaptive strategies only

"Never missed" baseline = the share of runs that a trivial "it always detects" guess gets right.

| subset | runs | pred missed & obs missed | pred missed, obs detected | pred detected, obs missed | both detected | run agreement | 'never missed' baseline | groups (>=3/5) agree | Spearman missed frac (groups) | Spearman masking (runs) | Spearman delay (runs, both detect) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E2 + E2L, notask | 300 | 49 | 5 | 4 | 242 | 0.97 | 0.82 | 57/60 | 0.96 | 0.91 (n=300) | 0.96 (n=242) |
| E2 notask | 150 | 32 | 2 | 2 | 114 | 0.97 | 0.77 | 29/30 | 0.95 | 0.81 (n=150) | 0.95 (n=114) |
| E2L notask | 150 | 17 | 3 | 2 | 128 | 0.97 | 0.87 | 28/30 | 1.00 | 0.70 (n=150) | 0.97 (n=128) |
| E2 + E2L notask, ae | 200 | 49 | 5 | 4 | 142 | 0.95 | 0.73 | 37/40 | 0.97 | 0.83 (n=200) | 0.98 (n=142) |
| E2 + E2L notask, iforest | 100 | 0 | 0 | 0 | 100 | 1.00 | 1.00 | 20/20 | – | 0.86 (n=100) | 0.93 (n=100) |
| E2 + E2L, tasks | 300 | 0 | 0 | 0 | 300 | 1.00 | 1.00 | 60/60 | – | 0.26 (n=300) | 0.19 (n=300) |

The three groups that disagree are all recal variants right at the boundary:
- E2 adabn_recal at s=0.005: predicted 0, observed 2;
- E2L finetune_recal at s=0.002: predicted 4, observed 1;
- E2L adabn_recal at s=0.005: predicted 1, observed 3.

The model errs in both directions there, so it is not biased one way.

### T6–T8. Per slope, AE `notask` (cells: predicted / observed)

**Missed out of 5, E2 (212 cycles)**

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 5 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 2 | 5 / 5 |
| adabn | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 5 | 5 / 5 |
| adabn_recal | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 5 | 5 / 5 |

**Masking score (mean of 5), E2.** The recal variants have the same scores as the plain ones.

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.75 / 0.90 | 0.76 / 0.86 | 0.78 / 0.83 | 0.77 / 0.83 | 0.77 / 0.92 |
| adabn | 0.94 / 0.95 | 0.94 / 0.95 | 0.95 / 0.95 | 0.94 / 0.96 | 0.96 / 0.98 |

**Delay (mean over detected seeds), E2**

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 7 / 7 | 16 / 16 | 19 / 22 | 73 / 73 | 134 / 138 |
| finetune | 7 / 8 | 16 / 16 | 19 / 22 | 117 / 112 | – / – |
| finetune_recal | 7 / 8 | 16 / 16 | 19 / 19 | 74 / 56 | – / – |
| adabn | 7 / 8 | 16 / 16 | 19 / 19 | – / – | – / – |
| adabn_recal | 7 / 9 | 16 / 17 | 19 / 19 | – / – | – / – |

**Missed out of 5, E2L (1200 cycles)**

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 1 | 5 / 5 |
| adabn | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| adabn_recal | 0 / 0 | 0 / 0 | 1 / 3 | 5 / 5 | 5 / 5 |

**Masking score, E2L**

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.99 / 1.00 | 0.99 / 1.00 | 0.99 / 1.00 | 0.99 / 0.99 | 0.99 / 1.00 |
| adabn | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

**Delay, E2L.** The late finetune and adabn "detections" (261-287) are predicted from chance healthy alarms (stream cycle 388), not from the drift.

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 7 / 7 | 16 / 16 | 22 / 22 | 73 / 72 | 141 / 141 |
| finetune | 7 / 8 | 16 / 16 | 22 / 22 | 118 / 108 | 261 / 287 |
| finetune_recal | 7 / 8 | 16 / 16 | 22 / 19 | 74 / 74 | – / – |
| adabn | 7 / 8 | 16 / 16 | 25 / 25 | 268 / 261 | 268 / 268 |
| adabn_recal | 7 / 9 | 16 / 16 | 19 / 19 | – / – | – / – |

**Isolation Forest, `notask`.**
- Missed: predicted 0 and observed 0 in every cell, in both E2 and E2L (all runs "detect" through the cycle-139 chance alarm).
- Delays agree: for example 6 / 7, 14 / 14, then 19 / 19 at s ≤ 0.005.
- Masking score is badly underpredicted:

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| finetune | 0.01 / 0.48 | 0.08 / 0.55 | 0.29 / 0.63 | 0.37 / 0.79 | 0.36 / 0.94 |
| finetune | 0.01 / 0.57 | 0.10 / 0.63 | 0.37 / 0.70 | 0.63 / 0.82 | 0.72 / 0.93 |

(first row E2, second row E2L)

**Isolation Forest delays (E2 and E2L give the same rows)**

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 6 / 7 | 14 / 14 | 19 / 19 | 19 / 19 | 19 / 19 |
| finetune | 6 / 8 | 14 / 15 | 19 / 19 | 19 / 19 | 19 / 19 |
| finetune_recal | 6 / 9 | 14 / 13 | 19 / 19 | 19 / 19 | 19 / 19 |

**`tasks` condition.** Every strategy, detector and slope is predicted 0 missed and observed 0 missed (T5 last row). The table below is identical for AE in E2 and E2L; the Isolation Forest and `notask` Isolation Forest tables are the first three rows of it.

| strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 |
|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| adabn | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| adabn_recal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
 This agreement is empty: the healthy margin is negative (T2), so everything alarms on the task changes. The model has no task term. It gets the delays wrong (Spearman 0.19) and the masking scores wrong (0.26). **The model does not apply with task changes.**

## Out-of-sample test (new slopes, prediction frozen above)

Jobs:
- E2B: 240 jobs (AE: frozen + 4 adaptive; Isolation Forest: frozen + 2), GPU;
- E2BS: 150 jobs (AE), CPU, same settings as E2.

Both had 0 failures, slopes 0.0012 / 0.0018 / 0.0025 / 0.003 / 0.004 / 0.0055 and seeds 0-4. Metrics come from `run_e2.py metrics --out E2B_boundary` and `--out E2BS_boundary` (that is `compute_metrics.py --ref label0`, exactly as for E2), giving `results/metrics/E2B_boundary_per_run.csv` and `results/metrics/E2BS_boundary_per_run.csv`.

### T9. Agreement on the new runs

| subset | runs | pred missed & obs missed | pred missed, obs detected | pred detected, obs missed | both detected | run agreement | 'never missed' baseline | groups (>=3/5) agree | Spearman missed frac (groups) | Spearman masking (runs) | Spearman delay (runs, both detect) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E2B + E2BS | 300 | 82 | 4 | 7 | 207 | 0.96 | 0.70 | 60/60 | 0.93 | 0.92 (n=300) | 0.92 (n=207) |
| E2B (1200 cyc) | 180 | 33 | 1 | 2 | 144 | 0.98 | 0.81 | 36/36 | 0.94 | 0.81 (n=180) | 0.96 (n=144) |
| E2BS (212 cyc) | 120 | 49 | 3 | 5 | 63 | 0.93 | 0.55 | 24/24 | 0.90 | 0.70 (n=120) | 0.77 (n=63) |
| E2B + E2BS, AE only | 240 | 82 | 4 | 7 | 147 | 0.95 | 0.63 | 48/48 | 0.92 | 0.88 (n=240) | 0.91 (n=147) |

**Missed out of 5, E2B (1200 cycles), AE** (predicted / observed)

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 4 | 5 / 5 |
| adabn | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| adabn_recal | 0 / 1 | 4 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |

**Missed out of 5, E2BS (212 cycles), AE**

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 3 / 5 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 3 | 5 / 5 |
| adabn | 0 / 0 | 0 / 0 | 0 / 1 | 5 / 4 | 5 / 5 | 5 / 5 |
| adabn_recal | 0 / 0 | 4 / 5 | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 |

Each predicted boundary holds against the observed ≥ 3/5 line:
- **finetune_recal:** predicted 0.0023 (E2B) and 0.0022 (E2BS). Observed: missed at 0.0018, detected at 0.0025.
- **adabn_recal:** predicted 0.0045 (E2B) and 0.0043 (E2BS). Observed: missed at 0.004, detected at 0.0055.
- **adabn (E2BS):** predicted 0.0027. Observed: missed at 0.0025, detected at 0.003.
- **finetune (E2BS):** predicted 0.0013. Observed: missed at 0.0012, detected at 0.0018.
- **finetune and adabn (E2B):** "no miss" was predicted, and observed in 60/60 runs.
- **Isolation Forest (E2B):** "no miss" was predicted, and observed in 60/60 adaptive runs.

At run level the errors sit at the boundary slopes, for example finetune at s=0.0018 (E2BS: 0 / 1) and adabn_recal at s=0.0055 (E2B: 0 / 1). The model is slightly optimistic in E2BS: it has 5 runs predicted detected but observed missed, against 3 the other way.

**Masking score, AE** (predicted / observed; E2B, then E2BS)

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| finetune | 0.99 / 1.00 | 0.99 / 1.00 | 0.99 / 0.99 | 0.99 / 0.99 | 0.99 / 1.00 | 0.99 / 1.00 |
| adabn | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| finetune | 0.77 / 0.83 | 0.78 / 0.82 | 0.78 / 0.82 | 0.78 / 0.82 | 0.77 / 0.83 | 0.77 / 0.88 |
| adabn | 0.95 / 0.95 | 0.95 / 0.95 | 0.95 / 0.95 | 0.94 / 0.95 | 0.95 / 0.96 | 0.96 / 0.97 |

**Delay, AE** (E2B, then E2BS)

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| frozen | 19 / 22 | 31 / 34 | 50 / 52 | 63 / 64 | 77 / 76 | 121 / 113 |
| finetune | 19 / 22 | 34 / 41 | 67 / 67 | 73 / 85 | 147 / 160 | 234 / 268 |
| finetune_recal | 19 / 19 | 34 / 32 | 71 / 67 | 83 / 73 | – / 74 | – / – |
| adabn | 22 / 25 | 93 / 85 | 195 / 179 | 255 / 238 | 268 / 268 | 268 / 268 |
| adabn_recal | 25 / 19 | 19 / – | – / – | – / – | – / – | – / – |
| frozen | 19 / 19 | 28 / 34 | 47 / 51 | 63 / 62 | 77 / 73 | 121 / 108 |
| finetune | 19 / 19 | 31 / 38 | 67 / 59 | 73 / 73 | 159 / 164 | 201 / – |
| finetune_recal | 19 / 19 | 31 / 29 | 71 / 57 | 74 / 62 | – / 46 | – / – |
| adabn | 19 / 19 | 83 / 63 | 195 / 120 | – / 186 | – / – | – / – |
| adabn_recal | 19 / 19 | 19 / – | – / – | – / – | – / – | – / – |

**Isolation Forest, E2B.**
- Missed: 0 / 0 in every cell:

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| frozen | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| finetune_recal | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- Delays: 19 / 19 except at s=0.0055 (frozen 19 / 19, finetune 19 / 17, finetune_recal 19 / 18).
- Masking score is again underpredicted:

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| finetune | 0.32 / 0.69 | 0.47 / 0.73 | 0.56 / 0.77 | 0.59 / 0.79 | 0.65 / 0.84 | 0.70 / 0.90 |

| strategy | s=0.0055 | s=0.004 | s=0.003 | s=0.0025 | s=0.0018 | s=0.0012 |
|---|---|---|---|---|---|---|
| frozen | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 |
| finetune | 19 / 17 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 |
| finetune_recal | 19 / 18 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 | 19 / 19 |

**Figure:** `notes/masking_boundary.png` (AE, `notask`).
- Line: the predicted missed fraction against slope. Dotted line: s*.
- Dots: observed at the original slopes. Open squares: observed at the new slopes.
- Top row: 212-cycle stream (E2 / E2BS). Bottom row: 1200-cycle stream (E2L / E2B).
- The bottom recal panels show one prediction that was **not tested**. At very slow ramps (s < about 0.0005) the predicted missed fraction drops again, because a chance healthy alarm comes before R has grown enough to lift the threshold.

## ME-AD family 1: post-hoc consistency check (not a test)

This check is post hoc: the outcome (finetune 5/5 missed, finetune_recal 0/5) was known beforehand. Nothing was tuned. Only the frozen AE runs in `results/csv/E1f1_mid` and `labels.csv` (`time_key`, `op`) are used.

ME-AD has no known drift in std units, so I measured drift in frozen-score units:
- `k` is the least-squares slope of the frozen score (minus its op's median reference score) against stream order. It is taken in the slow phase (time_key ≥ 0.80, label ≠ 1) and in the final phase (label 1).
- `m` is thr0 minus the median reference (label-0) score.

If G is convex with G(0) = 0, which holds for the AE on voraus (G ≈ 0.49 d²), the updated model's gain is at most the frozen gain over its memory, `k · L_max`. So `k · L_max / m < 1` predicts masking. `L_max` = 77.4 stream cycles, because finetune's window counts stream cycles of the interleaved 8-op stream.

| seed | margin m | slow-phase rate k (score / stream cycle) | k L_max / m (slow) | final-phase rate k | k L_max / m (final) |
|---|---|---|---|---|---|
| 0 | 0.0146 | 1.25e-06 | 0.0066 | 3.85e-05 | 0.205 |
| 1 | 0.0172 | 1.31e-06 | 0.0059 | 3.65e-05 | 0.164 |
| 2 | 0.0159 | 1.25e-06 | 0.0061 | 3.12e-05 | 0.152 |
| 3 | 0.0138 | 1.27e-06 | 0.0071 | 3.29e-05 | 0.185 |
| 4 | 0.0202 | 1.18e-06 | 0.0045 | 3.21e-05 | 0.123 |

L_max (finetune, AE) = 77.4 stream cycles. Observed (E1f1_mid, AE): finetune missed 5/5, finetune_recal missed 0/5. Reference-window false alarms per 1000: frozen 77, finetune 0.4.

**Reading.**
- **Consistent for finetune.** Even the fast final phase builds up only 12-21 % of the margin inside finetune's memory, and the slow phase under 1 %. So the model predicts that finetune learns the wear away and misses, which it does (5/5).
- **Not consistent for finetune_recal.** In this model, recalibration can only raise the threshold, so finetune_recal should miss at least as often as finetune. It catches the fault in 5/5 runs.
- **Why it fails.** The model assumes the updated model's healthy scores look like frozen's. On ME-AD that is false: finetune's reference false-alarm rate falls to 0.4/1000, against 77/1000 for frozen (`E1f1_mid_per_run.csv`). The model has learned the stream's normal operation, so its scores drop below the original threshold. Recalibration resets the threshold to the new score scale, which explains its alarms. That is a score-scale effect, not a drift effect, and this drift-only model does not include it.

## Limits and failures (honest list)

1. **Task changes.** The model has no term for task switching. With tasks the margin is negative, everything alarms, and the model's delay and masking predictions are poor (Spearman 0.19 / 0.26).
2. **Isolation Forest masking is underpredicted** (for example 0.01 predicted against 0.48 observed at s = 0.02 in E2). A forest refit on 100 cycles has a different score scale and spread than the original forest on 474 cycles. Also, its gain G saturates at about 0.16. The model keeps frozen's scale. The missed/delay predictions still hold, but only because one chance alarm (cycle 139) decides every Isolation Forest run.
3. **The healthy level of the updated model is assumed equal to frozen's.** This is the main approximation; it breaks on ME-AD (above).
4. **Recal threshold uses a symmetric gain** (a calib offset of −R costs G(R)). This assumption was not checked. The recal groups next to the boundary are where the model errs, in both directions.
5. **finetune ignores the weight updates.** Only the BN running mean is modelled. The fact that finetune masks a bit more than predicted (E2 masking 0.83-0.92 against 0.75-0.78 predicted) suggests the weights absorb some drift too.
6. **"Missed" mixes two effects:** masking, and the chance of one healthy false alarm. On long streams the fixed-threshold strategies "detect" only by such chance alarms, while their masking score is 0.99-1.00. The boundary s* is therefore a boundary for *missing*, not for *masking*. Masking itself is near total at every tested speed.
7. **Scope.** One synthetic ramp shape on 18 channels, one voraus-AD variant, five seeds, library-default hyperparameters. The boundary formula uses no fitted constant, but G, thr0 and b(t) are specific to this detector and data.

## Reproduce

```
python scripts/run_e2.py run --out E2Z_zero --slopes 0 --strategies frozen          # FMASK_DEVICE=cpu
python scripts/run_e2.py run --out E2LZ_zero --horizon 1200 --slopes 0 --strategies frozen
python scripts/masking_boundary.py --frozen-prediction     # the frozen table at the top
python scripts/run_e2.py run --out E2B_boundary --horizon 1200 --conditions notask \
    --slopes 0.0012 0.0018 0.0025 0.003 0.004 0.0055 --strategies frozen finetune finetune_recal adabn adabn_recal
python scripts/run_e2.py run --out E2BS_boundary --conditions notask --detectors ae \
    --slopes 0.0012 0.0018 0.0025 0.003 0.004 0.0055 --strategies frozen finetune finetune_recal adabn adabn_recal   # FMASK_DEVICE=cpu
python scripts/run_e2.py metrics --out E2B_boundary ; python scripts/run_e2.py metrics --out E2BS_boundary
python scripts/masking_boundary.py --check   # prints every table, writes the figure and
                                              # results/metrics/masking_boundary_runs.csv, checks the note
```
(The Isolation Forest E2B jobs ran with `--detectors iforest --strategies frozen finetune finetune_recal`.)
