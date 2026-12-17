# Results: RATCHET-D (one-way reference with a calibrated deadband)

Protocol: `notes/ratchet_d_protocol.md`, commit ab5f989 (14 Dec 2026, 04:53), before the runs.
Evaluation: `python scripts/score_owa_eval.py && python scripts/ratchet_d_eval.py`.
Single-stream ramp and dip runs (see the replicated runs for the primary version).

## Outcomes

| | prediction | outcome |
|---|---|---|
| P1 | ME-AD scores: FA <= 1.5x frozen for >= 7/9, 0 missed | **does not hold**: 0/9 (0 missed) |
| P2 | ME-AD scores: FA < RATCHET for >= 8/9 | **does not hold**: 7/9 |
| P3 | KUKA AE, iforest and physics: 5/5 with FA <= RATCHET | **does not hold**: the scores pass, but physics FA is 2.77 vs 1.93 |
| P4 | ramps: 80/80, <= 4 pre-onset, >= 18/20 slope-0 clean, delay <= 1.25x RATCHET | holds (80/80, 0, 20/20, 1.09) |
| P5 | E7 no-task cells: 10/10 and shorter delay than frozen | holds |
| P6 | ME-AD friction: FA < RATCHET's 6.94, 0 missed | **does not hold**: 8.31 (0 missed, median delay 46 vs 67) |

**Decision rule:** P1 fails, so the original RATCHET stays the method and RATCHET-D is an ablation.

**Deadbands.** The calibrated values were, for example, 0.38-0.49 z on the ME-AD AE log scores and
1.04-1.06 z on the KUKA physics indicators.

## Why the deadband did not close the gap: diagnosis (after the results)

ME-AD scores, all 9 detectors x 5 seeds:

1. **All monitors share the same first false alarm.** Each raises its first false alarm at the same
   genuine healthy excursion of the score stream (median cycle 7623-7685 for AE, VAE, CANDI, M2N2
   and MVT-Flow), and every monitor has a false alarm before the wear in 5/5 runs.
   - On the quantity the threshold is calibrated for (any false alarm over the horizon), the frozen
     reference is not better.
   - Frozen's first false alarm comes later only for iforest, MOMENT and W1-ACAS (by about 200-800
     cycles).
2. **The extra alarms come after the first one.**
   - 55-70% of RATCHET's false-alarm cycles fall within 30 cycles of a previous alarm. Counted as
     episodes (alarms more than 25 cycles apart), the RATCHET/frozen ratio falls from 3.2x to 2.4x
     for AE.
   - The remaining gap is due to re-arming. Frozen resets its baseline to the alarm level and keeps
     it; RATCHET resets too but then follows the signal back down.
3. **That is also why RATCHET finds the real wear sooner on some detectors:** 73 vs 277 cycles
   (MOMENT) and 27 vs 147 (W1-ACAS). Frozen's baseline was left high by earlier false alarms.

E8 (`notes/e8_bump_protocol.md`) tests this mechanism with a controlled harmless excursion followed
by wear.

## Two observations to keep (descriptive)

- **RATCHET-D** stays as fast as RATCHET after a harmless dip in the no-task cells (146-147 vs
  263.5-186 for frozen at slope 0.0005). It has the shortest delay of all variants on the ME-AD
  W1-ACAS and MVT-Flow scores (1-2 cycles).
- **RATCHET-S** remains the best single variant on the KUKA physics indicators (2.5 h at the same
  false-alarm rate).
