# Protocol E7 / RATCHET-S (fixed 14 Dec 2026, before any of these runs)

## Why

E6S showed that on detector scores a **frozen** reference inside the same monitor gave fewer false
alarms than RATCHET (for example AE 6.0 vs 19.2 per 1000), with no loss of detection. Two reasons:

1. **Noise in the running minimum.** RATCHET's reference is the running minimum of the 25-cycle
   EWMA. Healthy noise keeps pulling that minimum down, so the threshold must cover large healthy
   drawups.
2. **No harmless downward changes in those streams.** The one-way reference can only beat a frozen
   one when the signal moves in the healthy direction (Prop. 4 of the theory). The score streams
   contain no such moves, so these runs never tested what one-way adds.

This protocol answers both points:
- **RATCHET-S** fixes point 1 by design, not by tuning.
- **E7** tests point 2 directly.

This variant and E7 were introduced **after** the E6S results. The paper will say so.

## RATCHET-S (code: mode `oneway_slow`)

The reference is the running minimum of a slower EWMA of the smoothed signal:
`r_t = min(r_t', EWMA_100(m)_t)`.

- **Constant.** The slow span is the existing symmetric-reference span (100). It is chosen without
  tuning, and no other value will be tried.
- **Same as RATCHET.** Statistic, bootstrap threshold, re-arming and all other settings are
  unchanged.
- **Theory.** Prop. 1 and Cor. 1 hold unchanged: the worn slow EWMA is never below the healthy one,
  so the reference still cannot rise with wear.
- **Expected effect.** The EWMA_100 has about half the noise SD (0.10 vs 0.20 of a z unit), so the
  bootstrap threshold should fall.
- **Price.** A harmless downward step is absorbed with a lag of about 50 cycles instead of 12.

## Runs (CPU, MOMENT keeps the GPU)

| id | what | command |
|---|---|---|
| R1 | E6S scores, RATCHET-S only (55 jobs) | `run_score_owa.py --modes oneway_slow` |
| R2 | voraus ramps | `run_owa_voraus.py --out E2LF_ramp --horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001 --seeds 0..9 --modes oneway_slow` |
| R3 | slope-0 control | `... --out E2LFZ_owa --slopes 0 --modes oneway_slow` |
| R4 | KUKA E4 physics (filtered) | `run_owa.py --dataset kuka --modes oneway_slow --seeds 0..4 --out E4_kuka_owa` |
| R5 | ME-AD f1 physics, 5 seeds | `run_owa.py --dataset me_ad_f1 --modes oneway_slow --seeds 0..4 --out E1f1_owa_repro` |
| E7a/b | harmless dip, then wear | `run_owa_voraus.py --out E7_dip{1,2} --dip {1,2} --dip-at 20 --horizon 1200 --slopes 0.0005 0.0002 --seeds 0..9 --modes oneway oneway_slow frozen symmetric` |
| E7c | dip, then harmless return (control) | `run_owa_voraus.py --out E7_dip2_recover --dip 2 --dip-at 20 --recover-at 600 --horizon 1200 --slopes 0 --seeds 0..9 --modes oneway oneway_slow frozen symmetric` |

**E7 design.**
- **Dip:** at stream cycle 20, every friction indicator drops by D calibration SDs of its task. This
  is a harmless improvement, for example after relubrication or a lighter payload. It persists.
- **Wear:** the friction ramp starts at cycle 120, as in E2LF.
- **Conditions:** `notask` and `tasks`.

## Hypotheses

Metrics and code are the same as in E5CS/E6S: `e5cs_eval.py` and `score_owa_eval.py`, plus a
small E7 evaluation with the same rules. Delay is counted from onset; pre-onset alarms are those
before cycle 120.

**Scores (R1, against E6S RATCHET and frozen-reference runs):**
- **S1:** RATCHET-S false alarms per 1000 < RATCHET's for >= 8/9 ME-AD detectors, and it misses
  no seed for any detector.
- **S2:** RATCHET-S false alarms <= 2x the frozen reference's for >= 7/9 ME-AD detectors.
- **S3:** KUKA (R1, R4): RATCHET-S detects the leak in 5/5 seeds for AE scores, iforest scores and
  physics, with false alarms <= RATCHET's in each.

**Ramps (R2, R3):**
- **S4:** RATCHET-S detects 80/80 ramps. No pre-onset alarm in >= 76/80. No alarm in >= 18/20
  slope-0 streams. Median delay <= 1.25x RATCHET's in every cell.

**Dip then wear (E7a/b, 2 dips x 2 conditions x 2 slopes = 8 cells, 10 runs each):**
- **D1:** in every cell, both RATCHET variants detect at least as many runs as the frozen
  reference, with a shorter median delay.
- **D2:** in every cell, the symmetric reference detects no more runs than RATCHET.

**Dip then harmless return (E7c), the expected price (Prop. 4):**
- **D3:** in each condition, both RATCHET variants alarm after the return in >= 8/10 runs, and the
  frozen and symmetric references in <= 2/10. This is reported as a cost, not a success.

## Decision rule, fixed now

If S1 and S4 both hold, RATCHET-S becomes the default RATCHET in the paper, with the original as
an ablation. Otherwise the original stays the default and RATCHET-S is reported as an ablation.
Every outcome is reported, including failures.
