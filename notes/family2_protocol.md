# E13: RATCHET and RATCHET-P on ME-AD family 2, a second independent real stream (protocol)

Fixed and committed on 14 Dec 2026 before any RATCHET run on family 2. No physics-indicator result on family 2 existed when this was written.

## Why

Every ME-AD RATCHET result so far uses one stream (family 1). Its 5 seeds vary the bootstrap, not the data. Family 2 is campaign B, ops 2000-3100: 8 different operations with the same robot and the same joint-3 gearbox. It was used before only as a held-out test of the two-level detector. It is a second, independent real stream.

What is already known about family 2 (two_level_results.md):
- The frozen AE barely sees its wear: slow rise −0.37 z, AUROC 0.50.
- The frozen AE raises 181 false alarms per 1000 reference cycles.
- The final phase (label 1, 400 cycles) is the only clear fault signal.

## Data and settings

- `me_ad.load_split(labels="dataset_mid", ops=F2, n_stream_healthy=25, order="counter")`, the same stream as `results/csv/E1f2_mid` (12,506 cycles).
- Physics indicators, sign orientation and monitor settings are the same as for family 1 (`run_owa.py --dataset me_ad_f2`).
- Modes: `oneway` (RATCHET), `frozen`, `symmetric`, and `oneway` with `--peer` (RATCHET-P). Seeds 0-4.

## Metrics (`scripts/e13_eval.py`)

The same as for family 1: false alarms per 1000 label-0 cycles, detection (any alarm on a label-1 cycle), delay from the first label-1 cycle, and the slow-phase alarm rate (time_key 0.80-1.01, label ≠ 1).

## Hypotheses

- **F1.** RATCHET detects the family-2 final phase in 5/5 seeds.
- **F2.** RATCHET raises at most 10 false alarms per 1000 label-0 cycles (mean over seeds).
- **F3.** RATCHET-P detects the final phase in 5/5 seeds.
- **F4.** RATCHET raises fewer false alarms than the frozen AE's own threshold on the same stream (181 per 1000, two_level_results.md).
- Reported without prediction: frozen and symmetric references, delays, and slow-phase alarm rates.

Every result is reported, including the hypotheses that fail.
