# RATCHET scorecard: every experiment, honest summary (state at 14 Dec 2026, afternoon)

RATCHET = one-way reference (running minimum), the method of the paper. RATCHET-S (slow reference)
and RATCHET-D (calibrated deadband) are ablations by the rules fixed before their runs. Each row
links to its results note, whose protocol was committed before the runs.

## Where RATCHET clearly wins

| evidence | result | note |
|---|---|---|
| **No masking, anywhere** | every RATCHET variant detects every wear case in every experiment (ME-AD real wear 45/45 detector-seed runs on scores, KUKA leak 5/5, 80/80 replicated ramps, all dip and excursion cells) | score_owa, replicated, e7/e8 |
| Symmetric (self-updating) reference masks | misses 10/10 slow ramps on independent streams (no tasks, 0.0002 and 0.0001) | replicated_results |
| Harmless dip, then wear | 1.9x faster than frozen (325 vs 613 cycles, 2-SD dip, CIs disjoint, Wilcoxon p = 9e-13) | replicated_results |
| A false alarm, then wear | 3.6x faster than frozen (305 vs 1107 cycles, 6-SD excursion), unaffected by the excursion size, and fewer alarms during it | e8_results |
| Same mechanism on real data | after a real healthy excursion in the ME-AD scores, real wear found sooner than frozen: MOMENT 73 vs 277, W1-ACAS 27 vs 147 cycles | ratchet_d_results |
| RATCHET as a layer on any frozen detector | 4-51x fewer false alarms than the detectors' own thresholds; 3 detectors that missed wear 5/5 now detect 5/5 | score_owa_results |
| Real lubricant leak (KUKA) | 5/5, 1.93 FA/1000, 11.8 h; CATS trend test 44.9 h | coxstuart_results |
| Temperature covariate (explain-or-ratchet) | 24% fewer false alarms on KUKA without the data filter, leak still 5/5 | kuka_temp_results |
| Robust to the smoothing span | no masking, masking by symmetric, and the excursion advantage (about 3x) all hold at spans 10, 25 and 50 | e9_span_results |
| Robust to the false-alarm level | the same three conclusions hold at beta 0.01, 0.05 and 0.20 | e10_beta_results |
| Reproducibility | 20/20 ME-AD CSVs byte-identical on a second machine | repro_check |
| Equal false alarms, gradual scores (E11) | 2.2-5.4x faster than frozen at matched false-alarm rate (MOMENT 116 vs 277, W1-ACAS 27 vs 147); no frozen threshold reaches RATCHET's speed there | matched_fa_results |
| RATCHET-P, harmless return (E12) | peer-referenced variant alarms in 0/10 streams (RATCHET 10/10), no covariate needed | ratchet_p_results |
| RATCHET-P, local wear (E12) | faster than RATCHET on simulated single-joint wear (198 vs 221 cycles, 60/60) and on the real ME-AD joint-3 wear (37 vs 67 cycles, 5/5); a common-mode dip costs it nothing (frozen loses 200 cycles) | ratchet_p_results |

## Where RATCHET loses or ties (all disclosed)

| evidence | result | what to say |
|---|---|---|
| Stationary detector scores, alarm-cycle FA | 2-4x the frozen reference (more where frozen is near 0) | Mostly repeat alarms after the same healthy excursion. The first false alarm comes at the same cycle for all monitors. The frozen reference's lower count comes from re-arming upward, which is what desensitises it (E8). |
| Plain ramps, no harmless change | frozen equal or slightly faster (for example 284 vs 316 cycles) | the price of a higher threshold; RATCHET-S closes it but is an ablation |
| Task-change conditions | no advantage over frozen; occasionally slower | burn-in re-baselines unseen tasks for every monitor |
| Harmless return after a dip | alarms in 10/10 streams | shared by symmetric (10/10) and by frozen under task changes (10/10); Prop. 4 says no single-signal monitor avoids it; remedies: a measured covariate, or RATCHET-P when the change is common to all joints (0/10, E12) |
| Equal false alarms, abrupt scores (E11) | slower than frozen at matched false-alarm rate for iforest, M2N2, MVT-Flow, VAE (by 9-40 cycles); KUKA iforest 18% slower | when the score jumps, every monitor catches it within a few cycles and RATCHET's higher threshold costs a little |
| RATCHET-P costs (E12) | more real ME-AD false alarms than RATCHET (11.3 vs 6.9 per 1000); slower on wear spread over all joints (216 vs 148 cycles) | a local-wear variant that complements RATCHET; neither dominates |
| iforest on ME-AD scores | slower than frozen (53 vs 3 cycles) | report as is |
| CUSUM on the slowest no-task ramp | faster (432 vs 578) | but 17.8 FA/1000 on the real KUKA data and 2x slower with task changes |

## Predictions tonight (all protocols committed before their runs)

- **Held:** S3, S4, D2 (RATCHET-S); P4, P5 (RATCHET-D); Q1-Q4 (replicated); B1-B4 (E8);
  CS2, CS3 (Cox-Stuart); H1, H2, H4 (scores); T1-T3 at spans 10 and 50 (E9); U1-U3 at beta 0.01 and 0.20 (E10).
  Added 14 Dec afternoon: M1, M3, M5 (E11); P1-P6 and P8 of RATCHET-P (E12; P8 uninformative, 0 vs 0).
- **Did not hold:** S1, S2, D1, D3; P1, P2, P3, P6 (RATCHET-D); CS1, CS4; H3; V2, V3.
  Added 14 Dec afternoon: M2, M4 (E11); P7 and the predicted limitation L1 of RATCHET-P (E12).
  The RATCHET-D labels P1-P6 and the RATCHET-P labels P1-P8 are different hypotheses with the same letters.
  - V2 and V3 come from E8S (an excursion injected into the real scores). The frozen reference had
    already been desensitised by a real excursion, and most detectors see the real wear as an
    abrupt jump. V1 held: 0 misses.

Every one is reported in its note. The failures are mostly about false-alarm counts on stationary
streams and about the task-change cells.

## 14 Dec night: RATCHET-2 and RATCHET-2X (E13-E17)

Each protocol was committed before its runs.

| exp | what | outcome |
|---|---|---|
| E13 | RATCHET and RATCHET-P on ME-AD family 2 (second real stream) | F1-F4 all hold; RATCHET-P 9 vs 210 cycles; 54x fewer FA than the frozen AE |
| E14 | RATCHET-2: three time scales, one one-way reference, joint familywise thresholds | becomes main (R1, R6, R2, R3, R7, R8 hold; R4, R5 fail); matched FA: R9 holds (6/9 vs v1 4/9), R10 fails (KUKA AE) |
| E15 | RATCHET-2E: estimation-aware sieve calibration (chosen on synthetic data in 2 disclosed rounds) | Q1 fails (ME-AD f1 physics 0/5: too conservative); score FA at frozen level 9/9; reported as an ablation |
| E16 | RATCHET-2X: joint signals plus peer contrasts in one RATCHET-2 | **becomes the main detector** (X1-X6 hold, X7 FA fails); local 149.5 vs 185.5, ME-AD f1 18 vs 64 |
| E17 | RATCHET-2X at frozen's FA on real ME-AD physics | S1, S2 hold: f1 65 vs 69, f2 194 vs 224 (modest, never slower) |
| E18 | pooled-dynamics calibration (synthetic stage) | stop rule fired (best worst-case FA 0.725); calibration line concluded |
| E19 | fault localisation by RATCHET-2X's alarm attribution | L1-L4 hold: worn joint named 60/60; real joint-3 gearbox fault named 10/10 (base rate 4%) |
| E20 | wear on 2-3 joints | W1-W3 hold: 50/50 detected, worn joint named 50/50, 138 vs RATCHET-2's 152 |

| E21 | span sensitivity (0.6x, 2x) | T1-T4 hold; benchmark delays within 0.96-1.12x; on real data the spans set the delay vs FA balance |
| E22 | two-tier alarms | K1-K4 hold: Tier 1 silent on the harmless whole-robot change (0/10), catches 60/60 local and 10/10 real-fault seeds |
| E23 | wear-rate estimate at the alarm | G1-G3 hold (ρ 0.93/0.97 within condition); absolute first-alarm rate biased low after a long healthy prefix, so reported as a severity ranking |
| E24 | RATCHET-2X on NIST UR5 (harmless changes) | 0 false alarms in 5/5 seeds; max score 0.5 of threshold |
| - | runtime | 50 µs per cycle (one core, pure Python), 56 s one-off calibration |
| E25 | onset-robust rate estimator | stop rule fired (worst-case 0.786 > log 1.5); rate stays a ranking |
| E26 | floored reference (RATCHET-2XF, c = 2) | F3 fails (bump 211 vs 173.5), so it is an ablation; return 0/10, slope-0 0/20, ME-AD f1 FA 31.4 → 10.1; F6 predicted cost did not occur |
| E27 | floor at matched FA, ME-AD | f1 52 vs frozen 69 (holds); f2 240 vs 224 (fails). RATCHET-2X is the only monitor never slower than frozen at matched FA on either family |
| E28 | floor on detector scores at matched FA | Q1, Q2 fail: KUKA AE unchanged (69 vs frozen 19.7 h); ME-AD 5/9 vs unfloored 6/9; unfloored reference recommended for scores |
| E29 | full re-arm (all smoothers acknowledge an alarm) | **adopted** (A0, A1, A2, A4 hold): first alarm identical in 260/260 runs, every delay identical, ME-AD f1 FA 31.4 → 20.7; A3 fails (f2 6.09 vs 5.99, no repeats there to remove); A7 fails (KUKA AE 49.3 vs frozen 19.7 h; ME-AD scores 4/9) |
| E31 | matched FA at every operating point, scores | O1 fails (ME-AD: ≥ 50% of points on 1/9 detectors; abrupt scores lose by 1 cycle, gradual scores cannot reach frozen's 0.2-0.4 FA); KUKA AE (descriptive) no slower at 10/13 points, R10's point A is an exception but stays failed |
| E30 | plain ramps, 20 fresh streams | C1, C2, C4 hold: no-task slow wear faster than frozen (324.5 vs 393.5, p = 2e-8), advantage grows as wear slows; C3 fails: with tasks 1-2% slower per paired run, 13% in median at the slowest slope |
| E32 | 3-sigma reference floor (with full re-arm) | **ablation**: D0 fails (floor bound in 9/250 voraus runs, all small changes); D1, D2, D4, D5 hold: f1 FA 20.7 → 14.1, f1 at frozen's FA 28 vs frozen 69, f2 unchanged (floor never binds); costs speed on gradual detector scores (MOMENT 149 vs 65) |

**New capability (E19, E20).** RATCHET-2X names the worn joint in 110/110 synthetic-wear runs and in 10/10 real-fault seeds, and labels the wear local or robot-wide. Detection is unchanged by this.

**Method lineage for the paper.** RATCHET v1 → RATCHET-2 (multi-scale) → **RATCHET-2X** (multi-scale, joint signals plus peer contrasts). The theory (`paper/ratchet_method_theory.tex`) covers each step:

- Propositions 1-5: v1.
- Proposition 6: the peer contrast.
- Proposition 7: RATCHET-2, with no absorption on every channel and delay equal to the best channel's.
- Corollary: RATCHET-2X.

**Calibration finding (E14/E15).** With 45 calibration cycles per task, the block bootstrap sets thresholds too low (5.2 against a correct 7.4 in a synthetic check). The sieve bootstrap sets them too high on physics indicators. This affects every monitor, frozen included, so the paper reports observed and matched false-alarm rates.

## Open weaknesses a reviewer may raise

1. ~~One ME-AD stream.~~ **Answered (E13): family 2 is a second independent real stream, and every
   prediction held.** The score and friction "seeds" still vary the bootstrap, not the data.
2. **The dips and excursions are injected** (semi-synthetic, on real voraus streams). The real-data
   counterpart is the ME-AD excursion and the KUKA temperature effect.
3. **Three reference variants were tried.** All are reported, with the order in which they were
   developed.
