# E1 protocol: fault masking on ME-AD (full runs)

This is the protocol for the full E1 runs. It was fixed after the pilot (`notes/pilot.md`) and before any full-run results were seen. Do not change it after looking at the results. If you must deviate, write down the change and the reason here first.

## Data and stream
- **Dataset.** ME-AD, all 16 operations (`me_ad.OPS`: 1050-1053, 1100-1103, 2000, 2100-2500, 3000, 3100), `order="counter"` (physical time order, so the ops are interleaved round-robin).
- **Split per op** (library defaults):
  - train = files j < 20;
  - calib = files 20-44;
  - stream = j ≥ 45, with `n_stream_healthy = 25` (the same stream as the pilot).
- **Load with** `me_ad.load_split(labels="dataset_mid", ops=OPS, n_stream_healthy=25)`.
- **Write `time_key` into `labels.csv`.** Add a `time_key` column taken from `cycle.meta["time_key"]` next to `labels_frame(data.stream)`. The slow-phase metrics need it.

## Labels (primary: `dataset_mid`)
These labels were fixed from the time axis and the joint-3 torque evidence in `notes/me_ad_data.md` (the torque is flat until about the last 3-4% of the counter range). They were not fixed from any detector output.

| label | stream cycles | role |
|---|---|---|
| 0 | time key in [0.50, 0.80) | healthy reference window (flat torque; adaptive models have settled) |
| 1 | the final 50 files of each op (time key ≥ 0.966-0.976) | faulty |
| -1 | everything else: the healthy head, time key < 0.50, and 0.80 ≤ time key < final-50 | ignored for AUROC |

- **Sensitivity scheme.** Also run `dataset`, where the healthy head (25 files per op) is label 0. Scores do not depend on the labels: reuse the same score CSVs in a second experiment folder that has its own `labels.csv`.
- **Why the head is not the reference.** Adaptive models (finetune above all) have not adapted yet at the stream head. Their head scores are therefore inflated, and standardising against the head exaggerates both masking and AUROC. See the pilot correction in `notes/pilot.md`.

## Phases (fixed a priori)
| phase | definition |
|---|---|
| reference | time key [0.50, 0.80), the label-0 window |
| slow | time key ≥ 0.80, label ≠ 1, i.e. from 0.80 up to the start of the final-50 files |
| final | label 1 (the last 50 files of each op) |

## Detectors, strategies, seeds
- **Detectors:**
  - AE is the main detector.
  - Isolation Forest is the cheap check; it has no AdaBN, so skip `adabn` for it.
- **Strategies:**
  - frozen, finetune, adabn, conformal, conformal_adaptive, guard;
  - guard ablations: guard_nocusum, guard_nomk, guard_noreset, guard_noupdate, guard_gap.
- **Methods from `methods/`.** Add them when they are ready (for example m2n2). Each writes its own CSVs; the masking reference for each is frozen of the same method, otherwise core frozen.
- **Guard version.** Use the library `guard`. It now keeps all of its state per task (anchor, baseline, CUSUM, MK window) and adapts once per task on that task's first K cycles, so it works on interleaved ops. Do **not** use the pilot's `guard_demux`.
- **Hyperparameters.** Library defaults throughout; nothing is tuned (finetune W = 100, adabn W = 50, guard K = 10, Kb = 20, h = 10).
- **Seeds:** 0, 1, 2, 3, 4.

## Metrics
Compute with `fmask.metrics.compute_experiment(exp_dir, ref="label0", slow=("time_key", 0.80, None))`.

`scripts/compute_metrics.py` does not expose `ref`/`slow` yet. Either call the function directly or add the two flags.

Report the mean and 95% t-interval over the 5 seeds (`metrics.aggregate`) for each of these:
- **detection delay and missed.** Onset = the first label-1 cycle.
- **false_alarms_per_1000_ref.** Alarms per 1000 cycles in the reference window. This is the healthy-period alarm rate; the pilot only counted alarms on the 200-cycle head.
- **AUROC / AUPRC.** Label 0 (reference window) vs label 1 (final-50).
- **masking_score.** Final phase: 1 − rise(strategy) / rise(frozen), where:
  - scores are z-standardised on the reference window;
  - rise = mean z over the final-50 cycles − mean z over the reference window.
- **masking_score_slow.** The same ratio over the slow phase. This is the main evidence that slow wear is being learned away, because every method may catch the final sharp phase.
  - Always report `rise_slow_frozen` and `rise_slow_adaptive` next to it. On family 1 the pilot's frozen slow rise was only 0.23 z, which makes the ratio unstable (finetune came out at 2.1). Read masking_score_slow only where the frozen slow rise is clearly above 0.
- **alarm_rate_slow.** The share of slow-phase cycles that alarm. It shows alarm-level masking, e.g. for conformal_adaptive, whose scores equal frozen.
- **Guard scores.** These are CUSUM statistics, so masking scores do not apply to guard. Report its delay, missed, FA/1000 ref and AUROC only.
- **How to report.** Report families separately as well as pooled: campaign A (1050-1103) and campaign B (2000-3100). Ops 2100-2500 show little or negative drift (`notes/me_ad_data.md`).

## Outputs
- **Score CSVs:**
  - `results/csv/e1_mid/` (`labels.csv` = dataset_mid with `time_key`);
  - `results/csv/e1_dataset/` (same CSVs, `dataset` labels).
- **Tables:** `results/metrics/e1_*`.
- **Runtime estimate.** About 80 min for AE with all strategies over 5 seeds; finetune takes about 55 min of that. The fixed guard costs about the same as the pilot's guard_demux.
