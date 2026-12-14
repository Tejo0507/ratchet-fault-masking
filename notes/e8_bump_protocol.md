# Protocol E8: a harmless temporary excursion, then wear (fixed 14 Dec 2026, before the runs)

## Why (from the E6S diagnosis, 05:40)

- **Same first false alarm.** On the ME-AD scores every monitor raises its first false alarm at the
  same genuine healthy excursion (about cycle 7630), in all runs. On that measure the frozen
  reference is no better.
- **What differs is re-arming.** After an alarm, the frozen reference resets its baseline to the
  alarm level and keeps it. It then behaves like a reference that adapts upward at every alarm,
  which should hide later wear. RATCHET resets to the alarm level too, but then follows the healthy
  signal back down: more repeat alarms, but full sensitivity to later wear.
- **The ME-AD scores already hint at this.** On the real wear, RATCHET's median delay was 73 vs 277
  cycles for MOMENT and 27 vs 147 for W1-ACAS (E6S), but 53 vs 3 for iforest.

E8 tests the mechanism in a controlled setting.

**Disclosure.** One smoke run (stream seed 0, bump 6, notask, slope 0.0005, frozen and oneway) was
made at 05:50 to check the code. It showed frozen 878 vs RATCHET 498 for the first post-onset alarm.
That run is not part of the results.

## Design

- **Streams.** Independent block-bootstrap healthy streams k = 0..9 (as E2LFR), bootstrap seed k,
  horizon 1200 cycles after the onset.
- **Bump.** Every friction indicator rises by X calibration SDs of its task for 50 cycles (cycles
  150-199), then returns. This is a harmless transient: label 0.
- **Wear.** The friction ramp starts at cycle 400.
- **Cells.** X in {3, 6}, slope in {0.0005, 0.0002}, conditions notask and tasks.
- **Modes.** oneway, oneway_slow, oneway_db, frozen, symmetric.
- **Command.** `run_owa_voraus.py --out E8_bump{X}/seed{k} --seeds k --stream-seed k --horizon 1200
  --onset 400 --bump X --bump-at 150 --bump-len 50 --slopes 0.0005 0.0002 --modes ...`

## Predictions

- **B1 (sanity):** every monitor alarms during or right after the bump (cycles 150-249) in >= 9/10
  streams of every cell.
- **B2:** no-task cells: RATCHET's median delay (from cycle 400) < frozen's in all 4 cells. The
  one-sided Wilcoxon signed-rank test of paired per-stream delays (frozen minus RATCHET), pooled
  over those 40 pairs, gives p < 0.05.
- **B3:** frozen's median delay is larger at X = 6 than at X = 3 in both no-task slopes. RATCHET's
  median delays at X = 3 and X = 6 differ by <= 10%.
- **B4:** symmetric misses >= 8/10 at notask slope 0.0002.
- **Reported without prediction:** task-change cells, RATCHET-S and RATCHET-D, total alarm counts
  (the cost), and 95% bootstrap CIs of the median delays.

## Use in the paper, fixed now

If B2 and B3 hold, the paper reports the re-arming mechanism as a reason for RATCHET's higher alarm
count. It also reports, beside alarm-cycle rates, the time to the first false alarm, which is the
quantity the threshold is calibrated for. That second metric was introduced after the E6S results,
and the paper will say so.
