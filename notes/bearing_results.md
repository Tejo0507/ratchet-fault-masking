# Bearing results: does the masking model predict real wear? (NASA IMS)

Protocol: `notes/bearing_protocol.md`. Predictions: `notes/bearing_prediction.md`, committed in 2b791db before any adaptive run on real wear. That note and its two CSVs (`bearing_prediction1_runs.csv`, `bearing_prediction2.csv`) were not changed afterwards. Their SHA-256 hashes still match after scoring.

Every table here is printed by `python -I scripts/bearing_test.py score`. `... results-check` confirms that every table line in this note is reproduced. Scoring reads the saved prediction CSVs; it does not recompute them.

**What exactly was frozen.**
- Commit 2b791db (12 Dec 2026, 22:49 IST) contains `bearing_prediction.md`, with the group-level calls of both predictions, and the scripts.
- The two prediction CSVs live under `results/`, which git ignores (results are shared via Drive). Instead, their SHA-256 hashes were recorded right after that commit, outside the repo. Before scoring, the agent confirmed they match; after scoring, a separate re-check (sha256sum -c) confirmed it again.
- The hashes:
  - `bearing_prediction2.csv` 9a5e2494…77bf
  - `bearing_prediction1_runs.csv` e222f518…4036
  - `bearing_prediction.md` 3276b810…886d

## In plain English

- **Both predictions lost to the trivial guess.**
  - The trivial guess is "the adaptive detector never misses", which here is the same as "it does what frozen does".
  - That guess is right for 0.92 of the adaptive run-phases.
  - The model replay (prediction 1) gets 0.84; the stress test (prediction 2) gets 0.76.
  - So, on this data, neither prediction is useful for calling missed or detected. That is a failure of the out-of-sample test, and I say it plainly.
- **Masking itself is real on real wear, and its sign was predicted.**
  - Every adaptive AE and Isolation Forest strategy hides part of the wear in its scores. The median masking score is 0.90 in the slow phase and 0.56 in the final phase.
  - Prediction 1 said "positive" for all 240 non-guard run-phases. 220 were positive; the 20 exceptions are the S1B3 AE final phase. But that call was the same for every run, so it is not a sharp test.
  - The size of masking was badly predicted. The real AE masking is near total (0.92–0.99 on S2B1 and S3B3), against 0.13–0.78 predicted.
- **Real misses were rare.**
  - Only 16 of 160 adaptive final-phase runs missed, plus 9 slow-phase misses, all by the guard.
  - The missed final phases are S1B4 AE finetune_recal and adabn_recal (5/5 each), S1B3 Isolation Forest finetune (5/5) and one seed of S1B4 Isolation Forest finetune_recal.
  - Prediction 1 caught 6 of these 16; prediction 2 caught 10.
  - The two predictions found different misses. The stress test called the two S1B4 recal misses correctly, the replay called the S1B3 Isolation Forest miss correctly. Each also made many false "missed" calls.
- **Why detection survives masking.**
  - The real wear here ends with a very large, fast rise: RMS grows 30–115 training std in the last 50 files.
  - So even a detector that has absorbed most of the wear crosses its threshold somewhere in the final phase. In the slow phase, alarms come from noisy, heavy-tailed scores.
  - The stress test assumed that the healthy-data behaviour of the recal variants carries over. On most bearings it did not.
- **The guard replay was exact.** The guard's anchor never adapts on these single-task streams, so its outcome is a function of the frozen score. The replay matched all 40 guard run-phases (in the table below, prediction 1 disagrees nowhere on guard). The guard missed the S1B3 slow phase (AE 5/5, iforest 4/5), as predicted.

## Hit rates

"Unit = runs": each adaptive run (4 bearings × 8 detector-strategy pairs × 5 seeds = 160) counts once per phase. Confusion order: predicted missed & observed missed / predicted missed, observed detected / predicted detected, observed missed / both detected. Groups = (bearing, detector, strategy) with the ≥ 3/5 seed call.

| prediction | unit | slow: hits / n = rate | slow: pred missed & obs missed / pred missed, obs detected / pred detected, obs missed / both detected | final: hits / n = rate | final: confusion (same order) | both phases |
|---|---|---|---|---|---|---|
| 1 replay (primary) | runs, all adaptive | 143/160 = 0.89 | 9 / 17 / 0 / 134 | 126/160 = 0.79 | 6 / 24 / 10 / 120 | 269/320 = 0.84 |
| 1 replay | runs, without guard | 103/120 = 0.86 | 0 / 17 / 0 / 103 | 86/120 = 0.72 | 6 / 24 / 10 / 80 | 189/240 = 0.79 |
| 1a ratio rule | runs, without guard | 40/120 = 0.33 | 0 / 80 / 0 / 40 | 104/120 = 0.87 | 4 / 4 / 12 / 100 | 144/240 = 0.60 |
| 2 stress test | runs, all adaptive | 149/160 = 0.93 | 9 / 11 / 0 / 140 | 94/160 = 0.59 | 10 / 60 / 6 / 84 | 243/320 = 0.76 |
| baseline: copy frozen's outcome | runs, all adaptive | 151/160 = 0.94 | 0 / 0 / 9 / 151 | 144/160 = 0.90 | 0 / 0 / 16 / 144 | 295/320 = 0.92 |
| baseline: 'never missed' | runs, all adaptive | 151/160 = 0.94 | 0 / 0 / 9 / 151 | 144/160 = 0.90 | 0 / 0 / 16 / 144 | 295/320 = 0.92 |
| 1 replay | groups (≥3/5) | 29/32 = 0.91 | 2 / 3 / 0 / 27 | 25/32 = 0.78 | 1 / 5 / 2 / 24 | 54/64 = 0.84 |
| 2 stress test | groups (≥3/5) | 30/32 = 0.94 | 2 / 2 / 0 / 28 | 19/32 = 0.59 | 2 / 12 / 1 / 17 | 49/64 = 0.77 |
| baseline: 'never missed' | groups (≥3/5) | 30/32 = 0.94 | 0 / 0 / 2 / 30 | 29/32 = 0.91 | 0 / 0 / 3 / 29 | 59/64 = 0.92 |

**Reading.**
- **Two baselines, one result.** The plain-frozen baseline ("copy frozen's outcome") equals the "never missed" baseline, because frozen detected both phases in every run.
- **1a, ratio rule.** The ME-AD ratio rule is the worst predictor in the slow phase (0.33). On S1B3 and S1B4 the frozen score is so spiky that its least-squares slope is negative, so the rule says "missed". The detectors actually alarm on noise.
- **Prediction 1, without the guard.** It never predicted a real slow-phase miss, because there was none. Its errors are 17 false "missed" in the slow phase and 34 errors in the final phase. These come mostly from Isolation Forest, where the model predicted misses that did not happen, and from the S1B4 AE recal variants, which missed although the model said detected.
- **Prediction 2** is right in the slow phase (0.93) but wrong in 66 of 160 final-phase runs. 60 of those are false "missed" calls: the synthetic probe made finetune and the recal variants miss the final window much more often than the real wear did.

## Per bearing

| bearing | adaptive runs × 2 phases | 1 replay hits | 2 stress test hits | 'never missed' hits | observed missed (slow / final) |
|---|---|---|---|---|---|
| S1B3 | 80 | 65 (0.81) | 49 (0.61) | 66 (0.82) | 9/40 / 5/40 |
| S1B4 | 80 | 64 (0.80) | 74 (0.93) | 69 (0.86) | 0/40 / 11/40 |
| S2B1 | 80 | 65 (0.81) | 60 (0.75) | 80 (1.00) | 0/40 / 0/40 |
| S3B3 | 80 | 75 (0.94) | 60 (0.75) | 80 (1.00) | 0/40 / 0/40 |

The stress test beats the trivial baseline on one bearing only: S1B4 (0.93 against 0.86). The replay never beats it.

## Plain-frozen baseline (frozen on the real streams)

| bearing | detector | slow missed | final missed | final delay (median, cycles) | FA/1000 ref (mean) | alarm rate slow (mean) | AUROC ref vs final (mean) |
|---|---|---|---|---|---|---|---|
| S1B3 | ae | 0/5 | 0/5 | 6.0 | 153 | 0.87 | 0.89 |
| S1B3 | iforest | 0/5 | 0/5 | 1.0 | 167 | 0.97 | 0.92 |
| S1B4 | ae | 0/5 | 0/5 | 0.0 | 312 | 1.00 | 0.99 |
| S1B4 | iforest | 0/5 | 0/5 | 0.0 | 189 | 0.95 | 0.86 |
| S2B1 | ae | 0/5 | 0/5 | 0.0 | 31 | 0.98 | 1.00 |
| S2B1 | iforest | 0/5 | 0/5 | 0.0 | 13 | 0.73 | 1.00 |
| S3B3 | ae | 0/5 | 0/5 | 0.0 | 118 | 0.59 | 1.00 |
| S3B3 | iforest | 0/5 | 0/5 | 0.0 | 87 | 0.51 | 1.00 |

Frozen catches everything but pays with many false alarms in the healthy reference: 87–312 per 1000 cycles on S1B3, S1B4 and S3B3.

## Observed outcomes (all runs)

Masking scores come from `fmask.metrics` against frozen of the same detector and seed. They do not apply to the guard, whose scores are CUSUM values.

| bearing | detector | strategy | missed slow | missed final | final delay (median) | FA/1000 ref | alarm rate slow | AUROC | masking slow / final (median) |
|---|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | frozen | 0/5 | 0/5 | 6.0 | 153 | 0.87 | 0.89 | 0 / 0 |
| S1B3 | ae | finetune | 0/5 | 0/5 | 19.0 | 26 | 0.02 | 0.68 | 1.07 / -5.21 |
| S1B3 | ae | finetune_recal | 0/5 | 0/5 | 13.0 | 116 | 0.60 | 0.68 | 1.07 / -5.21 |
| S1B3 | ae | adabn | 0/5 | 0/5 | 13.0 | 69 | 0.31 | 0.85 | 0.68 / -31.14 |
| S1B3 | ae | adabn_recal | 0/5 | 0/5 | 13.0 | 73 | 0.12 | 0.85 | 0.68 / -31.14 |
| S1B3 | ae | guard | 5/5 | 0/5 | 30.0 | 3 | 0.00 | 0.93 | n/a |
| S1B3 | iforest | frozen | 0/5 | 0/5 | 1.0 | 167 | 0.97 | 0.92 | 0 / 0 |
| S1B3 | iforest | finetune | 0/5 | 5/5 | – | 23 | 0.04 | 0.87 | 0.60 / 0.19 |
| S1B3 | iforest | finetune_recal | 0/5 | 0/5 | 17.0 | 89 | 0.35 | 0.87 | 0.60 / 0.19 |
| S1B3 | iforest | guard | 4/5 | 0/5 | 32.0 | 4 | 0.00 | 0.95 | n/a |
| S1B4 | ae | frozen | 0/5 | 0/5 | 0.0 | 312 | 1.00 | 0.99 | 0 / 0 |
| S1B4 | ae | finetune | 0/5 | 0/5 | 0.0 | 603 | 0.29 | 0.67 | 1.11 / 1.13 |
| S1B4 | ae | finetune_recal | 0/5 | 5/5 | – | 39 | 0.22 | 0.67 | 1.11 / 1.13 |
| S1B4 | ae | adabn | 0/5 | 0/5 | 0.0 | 959 | 0.92 | 0.96 | 1.03 / 0.57 |
| S1B4 | ae | adabn_recal | 0/5 | 5/5 | – | 14 | 0.02 | 0.96 | 1.03 / 0.57 |
| S1B4 | ae | guard | 0/5 | 0/5 | 16.0 | 5 | 0.01 | 0.91 | n/a |
| S1B4 | iforest | frozen | 0/5 | 0/5 | 0.0 | 189 | 0.95 | 0.86 | 0 / 0 |
| S1B4 | iforest | finetune | 0/5 | 0/5 | 0.0 | 248 | 0.32 | 0.83 | 0.90 / 0.13 |
| S1B4 | iforest | finetune_recal | 0/5 | 1/5 | 23.0 | 61 | 0.13 | 0.83 | 0.90 / 0.13 |
| S1B4 | iforest | guard | 0/5 | 0/5 | 23.0 | 7 | 0.01 | 0.81 | n/a |
| S2B1 | ae | frozen | 0/5 | 0/5 | 0.0 | 31 | 0.98 | 1.00 | 0 / 0 |
| S2B1 | ae | finetune | 0/5 | 0/5 | 0.0 | 31 | 0.22 | 0.96 | 0.99 / 0.99 |
| S2B1 | ae | finetune_recal | 0/5 | 0/5 | 1.0 | 29 | 0.15 | 0.96 | 0.99 / 0.99 |
| S2B1 | ae | adabn | 0/5 | 0/5 | 0.0 | 67 | 0.64 | 1.00 | 0.97 / 0.99 |
| S2B1 | ae | adabn_recal | 0/5 | 0/5 | 1.0 | 29 | 0.06 | 1.00 | 0.97 / 0.99 |
| S2B1 | ae | guard | 0/5 | 0/5 | 21.0 | 0 | 0.02 | 1.00 | n/a |
| S2B1 | iforest | frozen | 0/5 | 0/5 | 0.0 | 13 | 0.73 | 1.00 | 0 / 0 |
| S2B1 | iforest | finetune | 0/5 | 0/5 | 1.0 | 40 | 0.33 | 0.93 | 0.64 / 0.56 |
| S2B1 | iforest | finetune_recal | 0/5 | 0/5 | 20.0 | 13 | 0.09 | 0.93 | 0.64 / 0.56 |
| S2B1 | iforest | guard | 0/5 | 0/5 | 39.0 | 0 | 0.02 | 1.00 | n/a |
| S3B3 | ae | frozen | 0/5 | 0/5 | 0.0 | 118 | 0.59 | 1.00 | 0 / 0 |
| S3B3 | ae | finetune | 0/5 | 0/5 | 0.0 | 5 | 0.10 | 1.00 | 0.92 / 0.98 |
| S3B3 | ae | finetune_recal | 0/5 | 0/5 | 4.0 | 17 | 0.09 | 1.00 | 0.92 / 0.98 |
| S3B3 | ae | adabn | 0/5 | 0/5 | 0.0 | 71 | 0.26 | 1.00 | 0.84 / 0.92 |
| S3B3 | ae | adabn_recal | 0/5 | 0/5 | 28.0 | 24 | 0.04 | 1.00 | 0.84 / 0.92 |
| S3B3 | ae | guard | 0/5 | 0/5 | 33.0 | 0 | 0.01 | 1.00 | n/a |
| S3B3 | iforest | frozen | 0/5 | 0/5 | 0.0 | 87 | 0.51 | 1.00 | 0 / 0 |
| S3B3 | iforest | finetune | 0/5 | 0/5 | 0.0 | 120 | 0.24 | 0.95 | 0.73 / 0.32 |
| S3B3 | iforest | finetune_recal | 0/5 | 0/5 | 1.0 | 23 | 0.09 | 0.95 | 0.73 / 0.32 |
| S3B3 | iforest | guard | 0/5 | 0/5 | 16.0 | 3 | 0.00 | 0.80 | n/a |

Things worth knowing:
- **Recal and plain share their scores.** Each recal variant has the same scores as its plain variant, hence the same masking. Only the threshold differs.
- **Masking scores above 1.** These mean the adaptive score went down while frozen's went up, as finetune did on ME-AD.
- **Negative final masking on S1B3 AE** (−5.2, −31.1). The adaptive scores rose more than frozen's, relative to their own reference spread. The adaptive reference is much quieter than frozen's, so z-standardisation inflates its final rise.
- **The S1B4 AE recal misses.** The recal variants cut false alarms (finetune_recal 39 against finetune 603 per 1000), and in exchange miss S1B4's final phase in 5/5 seeds. This is the recalibration trade-off the model was built to predict. The replay did not predict it here; the stress test did.

## Group calls (≥ 3/5) against observed

| bearing | detector | strategy | phase | observed missed | 1 replay missed | 1 ok? | 2 call | 2 ok? | masking obs / pred (median) |
|---|---|---|---|---|---|---|---|---|---|
| S1B3 | ae | finetune | slow | 0/5 | 0/5 | yes | missed | **no** | 1.07 / 0.24 |
| S1B3 | ae | finetune | final | 0/5 | 0/5 | yes | missed | **no** | -5.21 / 7.37 |
| S1B3 | ae | finetune_recal | slow | 0/5 | 0/5 | yes | detected | yes | 1.07 / 0.24 |
| S1B3 | ae | finetune_recal | final | 0/5 | 0/5 | yes | detected | yes | -5.21 / 7.37 |
| S1B3 | ae | adabn | slow | 0/5 | 0/5 | yes | detected | yes | 0.68 / 0.41 |
| S1B3 | ae | adabn | final | 0/5 | 0/5 | yes | detected | yes | -31.14 / 1.36 |
| S1B3 | ae | adabn_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.68 / 0.41 |
| S1B3 | ae | adabn_recal | final | 0/5 | 0/5 | yes | missed | **no** | -31.14 / 1.36 |
| S1B3 | ae | guard | slow | 5/5 | 5/5 | yes | missed | yes | n/a |
| S1B3 | ae | guard | final | 0/5 | 0/5 | yes | detected | yes | n/a |
| S1B3 | iforest | finetune | slow | 0/5 | 5/5 | **no** | missed | **no** | 0.60 / 0.90 |
| S1B3 | iforest | finetune | final | 5/5 | 5/5 | yes | detected | **no** | 0.19 / 1.08 |
| S1B3 | iforest | finetune_recal | slow | 0/5 | 5/5 | **no** | detected | yes | 0.60 / 0.90 |
| S1B3 | iforest | finetune_recal | final | 0/5 | 5/5 | **no** | detected | yes | 0.19 / 1.08 |
| S1B3 | iforest | guard | slow | 4/5 | 4/5 | yes | missed | yes | n/a |
| S1B3 | iforest | guard | final | 0/5 | 0/5 | yes | missed | **no** | n/a |
| S1B4 | ae | finetune | slow | 0/5 | 0/5 | yes | detected | yes | 1.11 / 0.75 |
| S1B4 | ae | finetune | final | 0/5 | 0/5 | yes | detected | yes | 1.13 / 0.69 |
| S1B4 | ae | finetune_recal | slow | 0/5 | 0/5 | yes | detected | yes | 1.11 / 0.75 |
| S1B4 | ae | finetune_recal | final | 5/5 | 0/5 | **no** | missed | yes | 1.13 / 0.69 |
| S1B4 | ae | adabn | slow | 0/5 | 0/5 | yes | detected | yes | 1.03 / 0.76 |
| S1B4 | ae | adabn | final | 0/5 | 0/5 | yes | detected | yes | 0.57 / 0.77 |
| S1B4 | ae | adabn_recal | slow | 0/5 | 0/5 | yes | detected | yes | 1.03 / 0.76 |
| S1B4 | ae | adabn_recal | final | 5/5 | 0/5 | **no** | missed | yes | 0.57 / 0.77 |
| S1B4 | ae | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S1B4 | ae | guard | final | 0/5 | 0/5 | yes | detected | yes | n/a |
| S1B4 | iforest | finetune | slow | 0/5 | 0/5 | yes | detected | yes | 0.90 / 1.19 |
| S1B4 | iforest | finetune | final | 0/5 | 0/5 | yes | detected | yes | 0.13 / 0.68 |
| S1B4 | iforest | finetune_recal | slow | 0/5 | 2/5 | yes | detected | yes | 0.90 / 1.19 |
| S1B4 | iforest | finetune_recal | final | 1/5 | 5/5 | **no** | detected | yes | 0.13 / 0.68 |
| S1B4 | iforest | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S1B4 | iforest | guard | final | 0/5 | 0/5 | yes | missed | **no** | n/a |
| S2B1 | ae | finetune | slow | 0/5 | 0/5 | yes | detected | yes | 0.99 / 0.60 |
| S2B1 | ae | finetune | final | 0/5 | 0/5 | yes | missed | **no** | 0.99 / 0.13 |
| S2B1 | ae | finetune_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.99 / 0.60 |
| S2B1 | ae | finetune_recal | final | 0/5 | 0/5 | yes | missed | **no** | 0.99 / 0.13 |
| S2B1 | ae | adabn | slow | 0/5 | 0/5 | yes | detected | yes | 0.97 / 0.78 |
| S2B1 | ae | adabn | final | 0/5 | 0/5 | yes | detected | yes | 0.99 / 0.22 |
| S2B1 | ae | adabn_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.97 / 0.78 |
| S2B1 | ae | adabn_recal | final | 0/5 | 0/5 | yes | missed | **no** | 0.99 / 0.22 |
| S2B1 | ae | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S2B1 | ae | guard | final | 0/5 | 0/5 | yes | detected | yes | n/a |
| S2B1 | iforest | finetune | slow | 0/5 | 1/5 | yes | detected | yes | 0.64 / 0.83 |
| S2B1 | iforest | finetune | final | 0/5 | 5/5 | **no** | detected | yes | 0.56 / 1.05 |
| S2B1 | iforest | finetune_recal | slow | 0/5 | 4/5 | **no** | detected | yes | 0.64 / 0.83 |
| S2B1 | iforest | finetune_recal | final | 0/5 | 5/5 | **no** | detected | yes | 0.56 / 1.05 |
| S2B1 | iforest | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S2B1 | iforest | guard | final | 0/5 | 0/5 | yes | missed | **no** | n/a |
| S3B3 | ae | finetune | slow | 0/5 | 0/5 | yes | detected | yes | 0.92 / 0.24 |
| S3B3 | ae | finetune | final | 0/5 | 0/5 | yes | missed | **no** | 0.98 / 0.17 |
| S3B3 | ae | finetune_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.92 / 0.24 |
| S3B3 | ae | finetune_recal | final | 0/5 | 0/5 | yes | missed | **no** | 0.98 / 0.17 |
| S3B3 | ae | adabn | slow | 0/5 | 0/5 | yes | detected | yes | 0.84 / 0.46 |
| S3B3 | ae | adabn | final | 0/5 | 0/5 | yes | detected | yes | 0.92 / 0.33 |
| S3B3 | ae | adabn_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.84 / 0.46 |
| S3B3 | ae | adabn_recal | final | 0/5 | 0/5 | yes | missed | **no** | 0.92 / 0.33 |
| S3B3 | ae | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S3B3 | ae | guard | final | 0/5 | 0/5 | yes | detected | yes | n/a |
| S3B3 | iforest | finetune | slow | 0/5 | 0/5 | yes | detected | yes | 0.73 / 0.84 |
| S3B3 | iforest | finetune | final | 0/5 | 0/5 | yes | detected | yes | 0.32 / 0.76 |
| S3B3 | iforest | finetune_recal | slow | 0/5 | 0/5 | yes | detected | yes | 0.73 / 0.84 |
| S3B3 | iforest | finetune_recal | final | 0/5 | 5/5 | **no** | detected | yes | 0.32 / 0.76 |
| S3B3 | iforest | guard | slow | 0/5 | 0/5 | yes | detected | yes | n/a |
| S3B3 | iforest | guard | final | 0/5 | 0/5 | yes | missed | **no** | n/a |

## Every disagreement (run level)

This table lists every (bearing, detector, strategy, phase) where at least one seed disagrees with a prediction. "missed→detected" means predicted missed, observed detected.

| bearing | detector | strategy | phase | seeds where 1 disagrees (pred→obs) | seeds where 2 disagrees (pred→obs) |
|---|---|---|---|---|---|
| S1B3 | ae | finetune | slow | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S1B3 | ae | finetune | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S1B3 | ae | adabn_recal | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S1B3 | iforest | finetune | slow | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S1B3 | iforest | finetune | final | – | s0 detected→missed, s1 detected→missed, s2 detected→missed, s3 detected→missed, s4 detected→missed |
| S1B3 | iforest | finetune_recal | slow | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S1B3 | iforest | finetune_recal | final | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S1B3 | iforest | guard | slow | – | s4 missed→detected |
| S1B3 | iforest | guard | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S1B4 | ae | finetune_recal | final | s0 detected→missed, s1 detected→missed, s2 detected→missed, s3 detected→missed, s4 detected→missed | – |
| S1B4 | ae | adabn_recal | final | s0 detected→missed, s1 detected→missed, s2 detected→missed, s3 detected→missed, s4 detected→missed | – |
| S1B4 | iforest | finetune_recal | slow | s0 missed→detected, s2 missed→detected | – |
| S1B4 | iforest | finetune_recal | final | s0 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | s1 detected→missed |
| S1B4 | iforest | guard | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S2B1 | ae | finetune | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S2B1 | ae | finetune_recal | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S2B1 | ae | adabn_recal | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S2B1 | iforest | finetune | slow | s3 missed→detected | – |
| S2B1 | iforest | finetune | final | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S2B1 | iforest | finetune_recal | slow | s0 missed→detected, s1 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S2B1 | iforest | finetune_recal | final | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S2B1 | iforest | guard | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S3B3 | ae | finetune | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S3B3 | ae | finetune_recal | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S3B3 | ae | adabn_recal | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |
| S3B3 | iforest | finetune_recal | final | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected | – |
| S3B3 | iforest | guard | final | – | s0 missed→detected, s1 missed→detected, s2 missed→detected, s3 missed→detected, s4 missed→detected |

In total there are 128 run-phase disagreements: 51 for prediction 1 and 77 for prediction 2 (from the confusion tables: 17 + 34 and 11 + 66).

**Patterns in the failures.**
- **Prediction 1 on Isolation Forest (41 of its 51 errors: 17 slow, 24 final).**
  - The replay predicted that the refit forest would stop alarming. In reality the refit forest's own healthy level and spread differ from the original forest's, so it keeps alarming on noise.
  - This is the same limitation already noted on voraus ("Isolation Forest masking is underpredicted"; "the healthy level of the updated model is assumed equal to frozen's").
  - On real data it flips the missed/detected call, not just the masking size.
- **Prediction 1 on the S1B4 AE recal misses (10 errors).**
  - The replay works in score units and assumes the threshold rises by the absorbed score. Those trends were spiky.
  - On S1B4 the real recalibrated thresholds rose enough to silence the whole final phase, which the replay did not foresee.
- **Prediction 2 in the final phase (66 errors).**
  - On the synthetic probe, finetune and the recal variants missed the 50-cycle final window, because the RMS ramp is the *only* change and the updated model absorbs it.
  - Real end-of-life vibration changes kurtosis, skewness and crest factor too, and very fast. The adaptive models do not absorb that within 50 cycles.
  - The probe also used resampled healthy cycles, which removes the real healthy non-stationarity.
- **Guard with Isolation Forest (prediction 2: 21 errors, 20 of them in the final phase).**
  - The probe said the guard misses the final window on all four bearings. The real streams gave it a trend from the slow phase onward, and it alarmed.
  - Its exact replay (prediction 1) was right in all of these runs.

## Masking sign

| subset | phase | runs with observed masking defined | observed masking > 0 (prediction 1: > 0 in all) | median observed | median predicted |
|---|---|---|---|---|---|
| ae | slow | 80 | 80 (pred > 0: 80) | 0.97 | 0.55 |
| ae | final | 80 | 60 (pred > 0: 80) | 0.96 | 0.42 |
| iforest | slow | 40 | 40 (pred > 0: 40) | 0.69 | 0.87 |
| iforest | final | 40 | 40 (pred > 0: 40) | 0.27 | 0.90 |
| all | slow | 120 | 120 (pred > 0: 120) | 0.90 | 0.74 |
| all | final | 120 | 100 (pred > 0: 120) | 0.56 | 0.74 |

- **Sign.** The sign of masking was right in 220 of 240 non-guard run-phases. The 20 misses are the S1B3 AE final phase, where z-standardisation makes the masking score negative (see above).
- **Size.** AE masking was underpredicted (0.97 against 0.55 in the slow phase), and Isolation Forest masking overpredicted (0.27 against 0.90 in the final phase).
- **Caveat.** Because the predicted sign was the same everywhere, this agreement says little beyond "self-updating detectors do mask real wear". That finding is confirmed, though.

## Figure

`notes/bearing_results.png` (300 dpi) has three panels:
- (a) the observed missed count per group and phase, marking where each prediction's group call was wrong;
- (b) the run-level hit rate of each prediction and of the copy-frozen baseline;
- (c) the scores of S2B1, AE, seed 0. The adaptive scores stay near the healthy level through the slow phase, while frozen's rise by two orders of magnitude; this is masking. The finetune line is hidden under finetune_recal (identical scores).

## Limits

- **Four streams from one rig.** S3B3 is the least reliable: the archive holds 6,324 files, but the readme says 4,448.
- **"Detected" counts any single alarm.** The frozen detector and several adaptive ones alarm on many healthy-reference cycles (up to 959 per 1000 for S1B4 AE adabn). So "detected" often means "alarmed by noise". A stricter definition was not part of the protocol fixed before the runs and is not used here.
- **The data cannot test what masking predicts most.** The final 50 files of each bearing are an extreme rise, so the result it predicts, "learned away, alarm missed", rarely shows up as a missed final phase.
- **No VAE.** It was optional and was not run.

## Reproduce

```
python -I scripts/bearing_data.py parse ; python -I scripts/bearing_data.py labels
python -I scripts/bearing_test.py frozen
python -I scripts/bearing_test.py probe --dets ae ;  FMASK_DEVICE=cpu python -I scripts/bearing_test.py probe --dets iforest
python -I scripts/bearing_test.py check            # recomputes both predictions, compares with the committed CSVs
python -I scripts/bearing_test.py adaptive --go --dets ae ; FMASK_DEVICE=cpu python -I scripts/bearing_test.py adaptive --go --dets iforest
python -I scripts/bearing_test.py score            # every table here + notes/bearing_results.png
python -I scripts/bearing_test.py results-check    # every table line of this note must be reproduced
```
