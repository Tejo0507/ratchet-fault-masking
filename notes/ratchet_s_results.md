# Results: RATCHET-S and E7 (harmless dip, then wear)

Protocol: `notes/ratchet_s_protocol.md`, commit e46334c (14 Dec 2026 04:14), before every run here.
Evaluation: `python scripts/score_owa_eval.py && python scripts/ratchet_s_eval.py`, which writes
`results/metrics/E7_per_run.csv`. All runs on CPU; no errors.

## Outcomes

| | prediction | outcome |
|---|---|---|
| S1 | RATCHET-S FA < RATCHET FA for >= 8/9 score detectors, 0 missed seeds | **does not hold**: 6/9 (0 missed) |
| S2 | RATCHET-S FA <= 2x frozen-reference FA for >= 7/9 | **does not hold**: 2/9 |
| S3 | KUKA: 5/5 with FA <= RATCHET (AE, iforest, physics) | holds |
| S4 | ramps: 80/80, <= 4 pre-onset, >= 18/20 slope-0 clean, delay <= 1.25x RATCHET | holds (80/80, 0, 20/20, max ratio 1.03) |
| D1 | dip then wear: both RATCHET variants beat frozen in all 8 cells | **does not hold**: they beat it in all 4 no-task cells, but not in the task-change cells |
| D2 | dip then wear: symmetric detects <= RATCHET in all 8 cells | holds |
| D3 | harmless return: RATCHET alarms >= 8/10, frozen and symmetric <= 2/10 | **does not hold**: the prediction about the other monitors was wrong (below) |

**Decision rule** (fixed before the runs): S1 failed, so the original RATCHET stays the default.
RATCHET-S is reported as an ablation.

## 1. Scores: the weakness is real and is not removed

ME-AD false alarms per 1000 cycles (mean of 5 seeds); no system missed any seed:

| detector | RATCHET | RATCHET-S | frozen reference | detector's own threshold (E6S) |
|---|---|---|---|---|
| AE | 19.2 | 12.3 | 6.0 | 76.9 |
| VAE | 16.3 | 12.1 | 5.9 | 79.5 |
| Isolation Forest | 3.8 | 3.0 | 1.0 | 55.4 |
| MVT-Flow | 22.6 | 12.7 | 7.2 | 92.5 |
| M2N2 | 17.7 | 9.8 | 4.7 | 144.9 |
| CANDI | 12.1 | 9.1 | 5.4 | 624.1 |
| W1-ACAS | 5.6 | 5.6 | 0.2 | 0.0 (misses 5/5) |
| MOMENT | 4.6 | 4.8 | 0.2 | 21.2 (misses 5/5) |
| MOMENT no RevIN | 4.6 | 4.8 | 0.4 | 20.6 (misses 5/5) |

- **RATCHET-S narrows the gap** (up to 45% fewer false alarms than RATCHET) but does not close it.
- **On stationary score streams a frozen reference is better.** Both one-way variants pay a false-alarm
  cost for following the healthy minimum, typically 2-4x (RATCHET) and up to about 25x when the frozen
  reference's rate is near zero.
- **Every reference variant is still far better than the detectors' own thresholds:** 4-51x fewer
  false alarms, and 3 rescued detectors.

## 2. Where the one-way reference pays off: harmless dip, then wear (E7)

Median delay in cycles after wear onset; 10 runs per cell; no pre-onset alarm in any run:

| dip | condition | slope | frozen | RATCHET | RATCHET-S | symmetric |
|---|---|---|---|---|---|---|
| 1 SD | no task changes | 0.0002 | 447 | 284 | 277 | missed 10/10 |
| 1 SD | no task changes | 0.0005 | 186 | 145 | 139 | 488 |
| 2 SD | no task changes | 0.0002 | **625** | **284** | **279** | missed 10/10 |
| 2 SD | no task changes | 0.0005 | 263.5 | 145 | 144 | 488 |
| 1 SD | task changes | 0.0002 | 284 | 279 | 284 | 529 |
| 1 SD | task changes | 0.0005 | 169 | 145 | 156.5 | 149 |
| 2 SD | task changes | 0.0002 | 284 | 354 | 284 | 529 |
| 2 SD | task changes | 0.0005 | 169 | 145 | 169 | 171 |

- **No task changes.** A frozen reference must wait for the wear to climb back over the dip, so its delay
  grows with the dip, from 284 to 447 to 625 cycles. RATCHET's delay does not change (284), as Prop. 1
  says: 2.2x faster at a 2-SD dip. The symmetric reference misses the slow ramp entirely.
- **Task changes.** The monitor re-learns the baseline of every task not seen in calibration (burn-in).
  That gives the frozen reference a fresh baseline after the dip too, so its advantage disappears. In
  one cell RATCHET is slower (354 vs 284). The one-way advantage applies when the harmless change
  happens within a known operating regime.

## 3. The price: a harmless return (E7c, dip of 2 SD at cycle 20, undone at cycle 600, no wear)

Runs with an alarm after the return, of 10:

| condition | frozen | RATCHET | RATCHET-S | symmetric |
|---|---|---|---|---|
| no task changes | 0 | 10 | 10 | **10** |
| task changes | **10** | 10 | 10 | 10 |

No monitor alarmed before the return. The prediction was wrong about the other monitors, not about
RATCHET:
- **Symmetric:** a sudden 2-SD rise is faster than its 50-cycle memory, so it alarms too.
- **Frozen:** with task changes, it had re-learned the dipped level during burn-in, so it alarms too.

Only the frozen reference without task changes avoids this alarm. The cost predicted by Prop. 4 is
therefore not specific to RATCHET: every adaptive monitor pays it.

## 4. RATCHET-S elsewhere (descriptive, beyond S3/S4)

- **KUKA physics:** the same false alarms as RATCHET (1.93 per 1000), with a mean delay of **2.5 h**,
  vs 11.8 h for RATCHET and 9.9 h for frozen.
- **Ramps without task changes:** faster than RATCHET at the slow slopes (161 vs 284 cycles at 0.0002;
  529 vs 659 at 0.0001).
- **Scores:** KUKA AE/iforest delays are longer (88 h and 182 h vs 55 h and 154 h).

By the rule fixed beforehand, this stays an ablation result. It is a candidate for future work, not a
claim of this paper.

## What the paper should say

1. **No masking anywhere.** Every RATCHET variant detects every wear case in every experiment.
   Self-updating detectors do not: 3 detectors miss 5/5 with their own thresholds, and the symmetric
   reference misses slow ramps.
2. **The monitoring layer turns any frozen detector into a low-false-alarm monitor** (4-51x fewer
   false alarms).
3. **Choose the reference by the deployment.** With no harmless downward changes expected, a frozen
   reference has the fewest false alarms. When harmless improvements happen (relubrication, lighter
   payloads), a frozen reference loses up to 2.2x in delay and a symmetric one masks the wear.
   RATCHET is the only one of the three that stays fast and never masks. Its false-alarm cost on
   stationary streams is 2-4x a frozen reference's (more where that rate is near zero), still far
   below a detector's own threshold.
4. **Limits.** Under task changes the burn-in already re-baselines, so a one-way reference adds little.
   A harmless return after a dip triggers an alarm in every adaptive monitor (Prop. 4), and a
   measured covariate is the remedy.
