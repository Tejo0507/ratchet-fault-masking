# Results: ramps and dips on 10 independent healthy streams (E2LFR, E2LFRZ, E7R)

Protocol: `notes/replicated_streams_protocol.md`, commit d18bab3 (14 Dec 2026, 04:56), before the
runs. Evaluation: `python scripts/replicated_eval.py`, which writes
`results/metrics/{E2LFR,E7R}_per_run.csv`. 50 jobs, no errors.

- **Streams.** Each run uses its own block-bootstrap realisation of the voraus healthy stream
  (blocks of 50 cycles).
- **CIs.** 95% percentile bootstrap over the 10 streams. A missed run counts as an infinite delay.

**By the decision fixed beforehand, these are the primary ramp and dip results for the paper.** The
single-stream runs (E2LF, E7) go to the supplement.

## Outcomes: all four predictions hold

| | prediction | outcome |
|---|---|---|
| Q1 | RATCHET >= 78/80 ramps, <= 4 runs with pre-onset alarm, >= 18/20 slope-0 clean | **holds**: 80/80, 0, 20/20 |
| Q2 | symmetric misses >= 8/10 at each slowest no-task slope | **holds**: 10/10 and 10/10 |
| Q3 | dip then wear, no tasks: RATCHET faster than frozen in all 4 cells; Wilcoxon p < 0.05 | **holds**: 4/4, one-sided p = 9.1e-13 (40 pairs) |
| Q4 | RATCHET-D's P4 and P5 hold on replicated streams | **holds** |

## Ramps (median delay in cycles after onset [95% CI]; 10/10 detected unless stated)

| condition | slope | frozen | RATCHET | RATCHET-S | RATCHET-D | symmetric | CUSUM | Cox-Stuart w200 |
|---|---|---|---|---|---|---|---|---|
| no tasks | 0.002 | 44 [42, 46] | 49 [47, 52] | 42 [40, 45] | 44 [42, 46] | 42 [38, 46] | 48 [46, 49] | 67 [59, 74] |
| | 0.0005 | 125 [114, 140] | 148 [137, 159] | 116 [110, 132] | 125 [114, 140] | 322 [215, 474] | 122 [116, 126] | 113 [102, 125] |
| | 0.0002 | 284 [271, 304] | 316 [276, 346] | 264 [219, 280] | 282 [271, 303] | **missed 10/10** | 251 [238, 262] | 266, 9/10 detected |
| | 0.0001 | 570 [550, 581] | 578 [511, 612] | 488 [417, 557] | 562 [505, 579] | **missed 10/10** | 432 [422, 440] | 688, 6/10 detected |
| tasks | 0.002 | 52 [52, 54] | 56 [54, 58] | 54 [52, 54] | 52 [52, 54] | 48 [44, 50] | 114 [112, 132] | 131 [128, 135] |
| | 0.0005 | 165 [138, 172] | 156 [148, 173] | 153 [134, 159] | 165 [138, 172] | 145 [109, 156] | 298 [264, 305] | 170 [157, 192] |
| | 0.0002 | 306 [239, 328] | 318 [305, 370] | 296 [261, 329] | 306 [239, 328] | 394 [350, 496] | 492 [436, 534] | 269 [242, 318] |
| | 0.0001 | 537 [502, 594] | 596 [562, 626] | 540 [485, 567] | 537 [504, 594] | **missed 10/10** | 701 [630, 763] | 390 [325, 443] |

**Slope-0 control (20 streams):** no alarm for any monitor, except Cox-Stuart w200 with 1/20.

**Reading:**
- **Masking replicates on independent streams.** The symmetric reference misses every slow ramp
  without task changes and the slowest with task changes. Every RATCHET variant detects 80/80.
- **On plain ramps with no harmless change, a frozen reference is as fast as RATCHET or slightly
  faster** (RATCHET pays its higher threshold: for example 316 vs 284 cycles). RATCHET-S is the
  fastest of the reference-based monitors without task changes.
- **CUSUM** is fastest on the slowest no-task ramps but about 2x slower with task changes, and it
  has many false alarms on real data (E4: 17.8 per 1000).
- **Cox-Stuart.** The single-stream finding "Cox-Stuart is faster on very slow ramps" (E5CS) does
  **not** replicate without task changes: 688 cycles with 6/10 detected vs RATCHET's 578 with 10/10.
  With task changes it is faster (390 vs 596). That earlier speed came from a slow trend in the one
  fixed stream.

## Harmless dip, then wear (E7R)

| dip | condition | slope | frozen | RATCHET | RATCHET-S | RATCHET-D | symmetric |
|---|---|---|---|---|---|---|---|
| 1 SD | no tasks | 0.0002 | 449 [426, 456] | 316 [276, 346] | 278 [243, 299] | 344 [309, 353] | missed 10/10 |
| 1 SD | no tasks | 0.0005 | 186 [179, 202] | 150 [137, 159] | 122 [114, 138] | 155 [146, 162] | 322 [215, 474] |
| 2 SD | no tasks | 0.0002 | **613 [593, 627]** | **325 [291, 354]** | **290 [268, 310]** | 350 [317, 364] | missed 10/10 |
| 2 SD | no tasks | 0.0005 | 250 [242, 264] | 150 [137, 161] | 144 [128, 150] | 155 [148, 164] | 322 [215, 474] |
| 1 SD | tasks | 0.0002 | 306 [239, 328] | 342 [310, 372] | 306 [264, 328] | 306 [239, 326] | 416 [352, 508] |
| 1 SD | tasks | 0.0005 | 170 [142, 172] | 158 [149, 173] | 168 [141, 171] | 170 [142, 172] | 164 [109, 169] |
| 2 SD | tasks | 0.0002 | 306 [239, 328] | 342 [310, 376] | 306 [264, 329] | 306 [239, 326] | 432 [355, 509] |
| 2 SD | tasks | 0.0005 | 170 [142, 172] | 166 [154, 174] | 170 [142, 171] | 170 [142, 172] | 164 [109, 169] |

- **No task changes.** After a harmless 2-SD dip, frozen takes 613 cycles and RATCHET 325 (1.9x
  faster, CIs disjoint). Frozen's delay grows with the dip; RATCHET's does not (Prop. 1). The
  symmetric reference misses at the slow slope.
- **Task changes.** Burn-in re-baselines unseen tasks for every monitor, so the advantage
  disappears; RATCHET is somewhat slower at the slow slope.
- **Harmless return (E7R control).** The same as the single-stream result: RATCHET, RATCHET-S,
  RATCHET-D and symmetric alarm after the return in 10/10 streams. Frozen does in 0/10 without
  tasks and 10/10 with tasks. No monitor alarmed before the return.

## Consequence for the method choice (reported, not a new decision)

On these replicated streams RATCHET-S beats RATCHET in almost every no-task cell. The rule fixed in
`ratchet_s_protocol.md` keeps RATCHET-S as an ablation, because it failed S1 on detector scores.
That rule stands.
