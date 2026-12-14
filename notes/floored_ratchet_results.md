# E26 results: floored ratchet reference (RATCHET-2XF, c = 2)

Protocol: `notes/floored_ratchet_protocol.md`, committed before the runs, with the F6 addendum also committed before any stage-2 result. Stage 1 (synthetic) selected c = 2. Evaluation: `scripts/e26_eval.py`. No tracebacks.

| benchmark | RATCHET-2X | RATCHET-2XF | frozen |
|---|---|---|---|
| global ramps (80): det / median delay | 80/80 / 190 | 80/80 / **176** | 80/80 / 175 |
| excursion then ramp, E8_bump6 (40) | 40/40 / **173.5** | 40/40 / 211 | 40/40 / 394.5 |
| local wear (60) | 60/60 / 149.5 | 60/60 / **125** | - |
| persistent dip then wear, E7R_dip2 (40) | 40/40 / 196 | 40/40 / **181.5** | 40/40 / 259 |
| slope 0: streams with any alarm | 2/20 | **0/20** | - |
| harmless dip and return: streams with any alarm | 10/10 | **0/10** | - |
| ME-AD f1: det / delay / FA per 1000 | 5 / 18 / 31.4 | 5 / 26 / 10.1 | 5 / 69 / **3.99** |
| ME-AD f2: det / delay / FA per 1000 | 5 / 70 / 5.99 | 5 / 184 / 4.16 | 5 / 224 / **1.09** |

| hypothesis | verdict |
|---|---|
| F1 no masking | **holds** |
| F2 faster on ramps (176 < 190) | **holds** |
| F3 bump and local within 1.05× | **does not hold**: bump 211 vs 173.5 (local is faster, 125 vs 149.5) |
| F4 slope-0 ≤ 2/20 | **holds** (0/20) |
| F6 predicted cost under a persistent dip | **did not occur**: 181.5 vs 196, faster |

## Decision (by the fixed rule)

F3 failed, so **RATCHET-2XF is reported as an ablation and RATCHET-2X stays the main detector.** Making RATCHET-2XF the main detector now would change the decision rule after seeing the results. If that is done, it must be stated in the paper as a post-hoc choice.

## Reading

- **What the floor gains:**
  - no harmless-return alarms (0/10 against 10/10), the weakness Prop. 4 made unavoidable for RATCHET-2X's own statistic;
  - no slope-0 alarms;
  - ME-AD f1 false alarms cut from 31.4 to 10.1 per 1000 (frozen: 3.99, so still about 2.5x frozen), while detecting in 26 cycles against frozen's 69;
  - faster ramps (matching frozen) and faster local wear.
- **What it costs:**
  - **excursion then ramp:** 22% slower than RATCHET-2X, still about 2× faster than frozen;
  - **ME-AD f2:** a later detection (184 vs 70 cycles) at fewer false alarms. Whether that is a real loss needs a comparison at matched false alarms (not run here).
- **The F6 prediction was wrong.** Proposition 9 bounds how much a recovery can add; it does not imply a slower detection of wear after a persistent dip. On E7R_dip2 the lower thresholds of the floored monitor outweighed the higher starting point. The theory text claims a cost that the data do not show, so that sentence must be softened to "can be slower" (done in the theory file).
