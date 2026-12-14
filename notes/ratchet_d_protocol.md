# Protocol RATCHET-D: one-way reference with a calibrated deadband (fixed 14 Dec 2026, before its runs)

## Motivation (from the E6S, RATCHET-S and E7 results)

- **On stationary streams** a frozen reference has 2-4x fewer false alarms than RATCHET. RATCHET's
  reference keeps sinking with healthy noise, so its threshold must cover those healthy drawups.
- **After a harmless dip** (E7), a frozen reference loses up to 2.2x in delay, and a symmetric one
  masks the wear.

A good reference should act like the frozen one when nothing harmless has happened, and like
RATCHET when it has.

## Method (code: mode `oneway_db`)

- **Slow signal.** As in RATCHET-S: s_t = EWMA_100 of the smoothed signal m_t, with the existing
  constant.
- **Deadband.** delta = the (1 - beta) quantile, over the B = 200 healthy bootstrap streams already
  used for the threshold, of the deepest excursion of s_t below its baseline over the horizon.
  beta = 0.05, the same as for the threshold.
  - It is estimated from calibration data only, with no free parameter and no tuning on any test
    stream.
- **Reference.** r_t = min(r_t', s_t + delta), starting at 0.
  - On a healthy stream like the bootstrap streams, r stays at 0 with probability >= 1 - beta, so
    the monitor equals the frozen reference.
  - A harmless drop of size D > delta is absorbed down to -(D - delta).
- **Threshold.** Then computed by the usual bootstrap with this reference.
- **Special cases.** delta = 0 gives RATCHET-S; delta = infinity gives the frozen reference.
- **Theory.** Prop. 1 and Cor. 1 still hold. The reference is a running minimum of a causal linear
  smoothing plus a constant that is fixed before the stream starts, so wear can never raise it.

This is the third reference variant, designed after seeing E6S, RATCHET-S and E7 on these data. The
paper will say so and report all three.

## Runs (CPU, same commands as for RATCHET-S, with `--modes oneway_db`)

| id | what |
|---|---|
| R1 | `run_score_owa.py --modes oneway_db`: E6S scores, 9 ME-AD detectors and KUKA AE/iforest, 5 seeds |
| R2 | ramps `E2LF_ramp`, 8 cells x 10 seeds |
| R3 | slope-0 control `E2LFZ_owa`, 20 streams |
| R4 | KUKA E4 physics (filtered), 5 seeds |
| R5 | ME-AD family-1 friction indicators `E1f1_owa_repro`, 5 seeds |
| R6 | E7 dip then wear (`E7_dip1`, `E7_dip2`) and harmless return (`E7_dip2_recover`), 10 seeds |

## Predictions

- **P1:** ME-AD scores: RATCHET-D false alarms <= 1.5x the frozen reference's for >= 7/9 detectors,
  with 0 missed seeds.
- **P2:** ME-AD scores: RATCHET-D false alarms < RATCHET's for >= 8/9 detectors.
- **P3:** KUKA (AE scores, iforest scores, physics): 5/5 detected, with false alarms <= RATCHET's.
- **P4:** Ramps: 80/80 detected, <= 4 runs with pre-onset alarms, >= 18/20 slope-0 streams clean,
  and median delay <= 1.25x RATCHET's in every cell.
- **P5:** E7, no task changes (4 cells): 10/10 detected and a median delay shorter than the frozen
  reference's in every cell.
- **P6:** ME-AD friction indicators: false alarms < RATCHET's (6.94 per 1000), with 0 missed seeds.
- **Reported, no prediction:** the E7 task-change cells, the E7 harmless-return control, the deadband
  values, and the delays.

## Decision rule, fixed now

If P1, P4 and P5 all hold, RATCHET-D becomes the RATCHET of the paper: the reference is defined with
the calibrated deadband. The paper then reports the plain running minimum and RATCHET-S as
ablations, together with the order in which the three were developed. Otherwise the original
RATCHET stays, and RATCHET-D is an ablation. Every outcome is reported.
