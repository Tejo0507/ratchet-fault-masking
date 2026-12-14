# RATCHET scorecard: every experiment, honest summary (state at 14 Dec 2026, 06:30)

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

## Where RATCHET loses or ties (all disclosed)

| evidence | result | what to say |
|---|---|---|
| Stationary detector scores, alarm-cycle FA | 2-4x the frozen reference (more where frozen is near 0) | Mostly repeat alarms after the same healthy excursion. The first false alarm comes at the same cycle for all monitors. The frozen reference's lower count comes from re-arming upward, which is what desensitises it (E8). |
| Plain ramps, no harmless change | frozen equal or slightly faster (for example 284 vs 316 cycles) | the price of a higher threshold; RATCHET-S closes it but is an ablation |
| Task-change conditions | no advantage over frozen; occasionally slower | burn-in re-baselines unseen tasks for every monitor |
| Harmless return after a dip | alarms in 10/10 streams | shared by symmetric (10/10) and by frozen under task changes (10/10); Prop. 4 says no signal-only monitor avoids it; a measured covariate is the remedy |
| iforest on ME-AD scores | slower than frozen (53 vs 3 cycles) | report as is |
| CUSUM on the slowest no-task ramp | faster (432 vs 578) | but 17.8 FA/1000 on the real KUKA data and 2x slower with task changes |

## Predictions tonight (all protocols committed before their runs)

- **Held:** S3, S4, D2 (RATCHET-S); P4, P5 (RATCHET-D); Q1-Q4 (replicated); B1-B4 (E8);
  CS2, CS3 (Cox-Stuart); H1, H2, H4 (scores); T1-T3 at spans 10 and 50 (E9); U1-U3 at beta 0.01 and 0.20 (E10).
- **Did not hold:** S1, S2, D1, D3; P1, P2, P3, P6; CS1, CS4; H3; V2, V3.
  - V2 and V3 come from E8S (an excursion injected into the real scores). The frozen reference had
    already been desensitised by a real excursion, and most detectors see the real wear as an
    abrupt jump. V1 held: 0 misses.

Every one is reported in its note. The failures are mostly about false-alarm counts on stationary
streams and about the task-change cells.

## Open weaknesses a reviewer may raise

1. **One ME-AD stream.** The ME-AD score and friction "seeds" vary the bootstrap (and the training
   of stochastic detectors), not the data.
2. **The dips and excursions are injected** (semi-synthetic, on real voraus streams). The real-data
   counterpart is the ME-AD excursion and the KUKA temperature effect.
3. **Three reference variants were tried.** All are reported, with the order in which they were
   developed.
