# Protocol E2LFR / E7R: ramps and dips on independent healthy streams (fixed 14 Dec 2026, before the runs)

## Why

In E2LF, E2LFZ and E7, all 10 "seeds" share **one** long healthy voraus stream: the first 332
cycles in original order plus a resampled extension with the fixed seed 2026. The seed changes
only the bootstrap threshold, so spread across seeds understates the real uncertainty. A reviewer
would rightly call this one stream, not 10 replications.

## Design

- **Streams.** Run k (k = 0..9) uses an independent healthy stream: a moving-block bootstrap of the
  voraus healthy stream in time order, with blocks of 50 cycles and stream seed k
  (`run_owa_voraus.py --stream-seed k`, `fmask.data.voraus.block_resample_stream`). Run k also uses
  bootstrap seed k.
- **Unchanged.** Calibration data, ramp, dip, task conditions and horizon (1200 cycles after
  onset 120) are as before.
- **Outputs.** `results/csv/<EXP>/seed<k>/<cond>_s<slope>/`.

| exp | content | modes |
|---|---|---|
| E2LFR | ramps, slopes 0.002, 0.0005, 0.0002, 0.0001, notask/tasks | oneway, oneway_slow, oneway_db, frozen, symmetric, cusum, coxstuart_w200 |
| E2LFRZ | slope 0, notask/tasks | same |
| E7R_dip1, E7R_dip2 | dip of 1 or 2 SD at cycle 20, slopes 0.0005 and 0.0002 | oneway, oneway_slow, oneway_db, frozen, symmetric |
| E7R_dip2_recover | dip of 2 SD, undone at cycle 600, no wear | same |

## Predictions

- **Q1:** RATCHET (oneway) detects >= 78/80 replicated ramps. >= 76/80 runs have no pre-onset alarm.
  >= 18/20 slope-0 streams have no alarm.
- **Q2:** The symmetric reference misses the ramp in >= 8/10 streams at each of the two slowest
  no-task slopes (0.0002, 0.0001).
- **Q3:** E7R no-task cells (2 dips x 2 slopes): RATCHET's median delay < frozen's in all 4 cells.
  The one-sided Wilcoxon signed-rank test of paired per-stream delays (frozen minus RATCHET), pooled
  over these 40 pairs, gives p < 0.05.
- **Q4:** The RATCHET-D predictions P4 and P5 (`notes/ratchet_d_protocol.md`) also hold on the
  replicated streams.
- **Reported without prediction:** Cox-Stuart (window 200) on slope-0 and slow ramps, the task-change
  cells, the harmless-return control, and 95% bootstrap CIs (over streams) of every median delay.

## Decision, fixed now

For the paper, the replicated runs (E2LFR, E2LFRZ, E7R) are the primary results for ramps and dips.
The single-stream runs go to the supplement as a sensitivity check.
