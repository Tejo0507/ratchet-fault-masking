# ME-AD fault-masking pilot (go/no-go)

Run with `scripts/pilot_me_ad.py`. This is a pilot: 2 seeds and one op family, so read the numbers as direction and size, not as final results.

## Question
A gearbox in the robot slowly loses its grease and wears. Some anomaly detectors keep updating themselves on the data they are monitoring. Do they gradually learn the wear as "normal" and then miss or delay the fault, compared with the same detector kept frozen?

## What was run
- **Data.** ME-AD, family 1 (8 operations, 1050-1103). The operations run in turn, so the task changes almost every cycle. Train = files 0-19 of each op (160 cycles), calib = files 20-44 (200), stream = 15,423 cycles. The stream starts with 25 healthy files per op (200 cycles, label 0). Op 2000 was run alone as a second, single-task check (1,559 stream cycles).
- **Labels.** Primary scheme `dataset`, n_stream_healthy = 25: label 1 = last 50 files of each op, label 0 = the healthy head, -1 = everything in between. The -1 cycles stay in the stream but are not used for AUROC. The `changepoint` scheme was the sensitivity check, using the same score CSVs with a different labels.csv. Scores never depend on labels.
- **Detectors.** AE (main) and Isolation Forest (cheap check; it has no AdaBN).
- **Strategies.** frozen, finetune, adabn, conformal, conformal_adaptive, guard. Library defaults throughout; nothing was tuned. Seeds 0 and 1.
  - The windows were left as they are: W = 100 for finetune and 50 for adabn. Both are much larger than the 8 tasks, so every window contains every task.
- **Guard problem (please read).** The library `guard` needs task segments longer than its K = 10 adaptation cycles. Here every segment is 1 cycle long. So U never adapts, no per-task baseline ever forms, and it **never alarms** (missed, AUROC 0.5).
  - I added `guard_demux` in the pilot script only. It runs the unchanged guard algorithm separately on each task's own sub-stream, with the same parameters. The table reports this version.
  - Recommendation: the core agent should move this into `guard.py`.
- **Phases.** These were defined from the time axis and file numbers before looking at any scores:
  - quiet = time key < 0.80, after the head;
  - slow = time key ≥ 0.80 but before the final 50 files;
  - final = the last 50 files.
- **Library edits.** None. `stream.py` and `run_stream.py` already supported ME-AD.

## Results (family 1, AE, mean of 2 seeds; `dataset` labels unless marked cp)
Column definitions:
- "Mask final" and "Mask slow" are masking scores computed per op:
  - Mask final = 1 − rise(strategy) / rise(frozen). Each op's score is standardised against its own 25 healthy head cycles.
  - Mask slow = the same ratio, but the rise is the slow-phase mean minus the quiet-phase mean.
  - 0 = no masking, ≥1 = fully masked (the score did not rise at all, or fell).
- "Alarms slow / final" = the share of cycles in that phase that raised an alarm.

| strategy | delay | missed | FA/1000 (head) | AUROC (cp) | masking (metrics.py) | Mask final | Mask slow | alarms slow / final |
|---|---|---|---|---|---|---|---|---|
| frozen | 0 | 0/2 | 5 | 0.89 (0.87) | 0 | 0 | 0 | 16% / 58% |
| finetune | - | **2/2** | 70 | **0.01** (0.68) | **2.0** | **1.25** | **1.41** | **0% / 0%** |
| adabn | 0.5 | 0/2 | **218** | 0.75 (0.83) | 0.68 | 0.97 | 0.96 | 20% / 56% |
| conformal (fixed) | 0 | 0/2 | 2.5 | 0.89 (0.87) | 0 | 0 | 0 | 15% / 57% |
| conformal_adaptive | 2 | 0/2 | 10 | 0.89 (0.87) | 0 (same scores) | 0 | 0 | **1% / 2%** |
| guard (library) | - | 2/2 | 0 | 0.50 | n/a | n/a | n/a | 0 / 0 |
| guard_demux | 40 (13, 67) | 0/2 | 0 | 1.00 (0.84) | n/a | n/a | n/a | 0% / 3% (event alarms) |

Isolation Forest, family 1:
- finetune: AUROC 0.53 vs 0.99 frozen, masking 1.0, delay 76 vs 0 frozen.
- conformal_adaptive: delay 90.
- guard_demux: delay 134.

Op 2000 (single task, AE):
- In the slow phase, frozen alarms on **75%** of cycles and finetune on **0%** (Mask slow 1.25).
- finetune: delay 16 vs 0 frozen, masking 0.70.
- adabn: masking 0.79.
- conformal (fixed): never alarms here. With only 25 calibration cycles, the conformal quantile at α = 0.01 is +∞; this is a library limitation.

The two seeds agree closely on every number above, except guard_demux delay. Full tables: `results/csv/pilot/table_*.csv` and `results/metrics/pilot_*`.

Figure `notes/pilot_scores.png`:
- Frozen climbs to z ≈ 25-30 per op at the end.
- finetune sits at about −10 for the whole stream (it keeps getting better at reconstructing the stream) and barely moves at the end.
- adabn stays near 0, so its rise is compressed by about 97%.

## Verdict: (A) masking clearly present
- The fully self-updating detector (finetune) learns the wear away. This holds with both detectors, both label schemes, and both op sets. Its score falls rather than rises in the slow phase, and on family 1 it never alarms.
- Adapting only the threshold (conformal_adaptive) masks at the alarm level: the scores are the same as frozen, but the alarm share at the end falls from 58% to 2%.
- AdaBN compresses the rise strongly, but it is so noisy here (218 false alarms per 1000 healthy cycles) that its alarms say little. Call it mixed.

## Caveats
- **Slow-phase evidence is weak for family 1.** Frozen itself only goes from 7% to 16% alarms between the quiet and slow phases. Most of the rise starts at time key ≈ 0.96, just before the final 50 files. Op 2000 shows the slow phase much more clearly.
- **False alarms are counted on only 200 head cycles.** Frozen also alarms on 5-7% of the physically healthy quiet cycles. So "delay 0" is cheap. I suggest that full runs also report quiet-phase alarm rates.
- **metrics.py masking score.** The value for finetune (2.0) mixes its general score decrease with the wear. The per-op, slow-vs-quiet version above is cleaner. Guard scores are CUSUM values, so masking scores do not apply to them.

## Runtime (seconds per 1000 stream cycles; GPU shared with other jobs)
- **AE:** frozen 1.2, conformal 1.0, conformal_adaptive 1.1, adabn 6.1, finetune 23.4, guard (library) 15.1, guard_demux 1.5.
- **IF:** frozen 0.3, finetune 9.0, guard_demux 1.2.
- **Full-run estimate.** All 16 ops (27.7k cycles) × 5 seeds with AE and all strategies takes about 80 min, of which finetune is about 55 min.
