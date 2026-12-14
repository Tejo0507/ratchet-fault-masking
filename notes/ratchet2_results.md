# E14 results: RATCHET-2 (multi-scale one-way reference, joint familywise thresholds)

Protocol: `notes/ratchet2_protocol.md` (3ab19fb; matched-false-alarm addendum e6bef64), fixed before the runs. Runner: `tools/run_e14.sh` (logs in `D:\Robot_Anomaly_Detection\logs_e14`, no tracebacks). Evaluation: `scripts/e14_eval.py`.

## Decision (rule fixed before the runs)

R1 holds, R6 holds, and 4 of the 6 secondary hypotheses hold (R2, R3, R7, R8), so **RATCHET-2 becomes the paper's main RATCHET**. v1 is kept as the single-scale special case. R4 and R5 fail and are reported.

**Evaluation-script correction, stated openly.** The first evaluation printed "R7 DOES NOT HOLD" while also printing "v2 faster than frozen in 6/6 cells". The protocol text says "both E8_bump6 cells", but E8_bump6 has four cells (no-task and tasks, each at two slopes), and the script required exactly 4 cells in total, so it failed on the count. v2 is faster than frozen in **every** cell (table below). R7 therefore holds under any reading of the protocol text, including the strictest one, which needs all 6 cells. The check now requires every cell found. Without this correction the decision would have been "variant".

## Hypotheses

| | hypothesis | result | verdict |
|---|---|---|---|
| R1 | no masking anywhere | ramps 80/80, dip 40/40, bump 40/40, KUKA physics 5/5, KUKA scores 10/10, ME-AD physics 5/5, ME-AD scores 45/45 | **holds** |
| R2 | no-task ramps: v2 at least as fast as v1 | median 170 vs 190 cycles, Wilcoxon p = 1.8e-8 | **holds** |
| R3 | ME-AD scores: v2 ≤ frozen delay for ≥ 7/9 detectors | 8/9 (v1: 5/9) | **holds** |
| R4 | ME-AD scores: v2 FA ≤ v1 FA for ≥ 6/9 | 0/9 | fails |
| R5 | KUKA physics 5/5, FA ≤ 2.5, delay ≤ v1's 11.8 h | 5/5, delay **7.4 h**, FA 2.57 (frozen's is also 2.57) | fails, narrowly on FA |
| R6 | ≤ 2/20 slope-0 streams alarm | 0/20 | **holds** |
| R7 | faster than frozen after a harmless dip or excursion | 6/6 cells | **holds** |
| R8 | ME-AD family 2 detected 5/5 | 5/5 | **holds** |

## Main numbers

Delays after a harmless change, then wear (median, stream cycles):

| cell | frozen | RATCHET v1 | RATCHET-2 |
|---|---|---|---|
| dip, no-task, slope 0.0002 | 613 | 325 | **258.5** |
| dip, no-task, slope 0.0005 | 250 | 150.5 | **139.5** |
| excursion, no-task, 0.0002 | 1107 | 305 | **248** |
| excursion, no-task, 0.0005 | 460 | 137 | **125.5** |
| excursion, tasks, 0.0002 | 304 | 305 | **301** |
| excursion, tasks, 0.0005 | 171.5 | 156 | 167 |

The real streams:

| stream | metric | frozen | v1 | **v2** |
|---|---|---|---|---|
| KUKA physics | delay (h) / FA | 9.86 / 2.57 | 11.84 / 1.93 | **7.40** / 2.57 |
| KUKA iForest score | delay (h) / FA | 85.2 / 5.27 | 153.8 / 5.70 | **62.2** / 6.84 |
| KUKA AE score | delay (h) / FA | 29.6 / 4.70 | 55.4 / 5.41 | 38.5 / 9.12 |
| ME-AD f1 physics | delay / FA | 69 / 3.99 | 67 / 6.94 | 64 / 15.95 |
| ME-AD f2 physics | delay / FA | 224 / 1.09 | 210 / 3.33 | **70** / 4.16 |

Peer version (RATCHET-2P), on local wear (60 runs) and harmless return (10 streams):

- Local wear: detected 60/60, median delay **147.5**, against 198.5 for RATCHET-P, 221 for v1 and 218.5 for frozen.
- Harmless return: 2/10 streams alarm. RATCHET-P had 0/10, v1 10/10.
- ME-AD f1: delay 16 against RATCHET-P's 37, with FA 28.4 against 11.3.

## Reading

- **RATCHET-2 removes v1's main weakness, speed.** On KUKA the iForest score delay is now faster than frozen (62 vs 85 h, against v1's 154 h). Physics is faster than frozen (7.4 vs 9.9 h). On family 2 it is 3x faster (70 vs 210-224 cycles). Every masking case is still caught, and no slope-0 stream alarms.
- **The cost is false alarms on real streams.** v2 has more false alarms than v1 on every ME-AD detector score, and on ME-AD f1 physics (16.0 vs 6.9 per 1000). The thresholds are familywise-exact for bootstrap-like healthy streams. The fast channel (span 5) reacts to short real-data bursts that the 10-cycle bootstrap blocks under-represent. This is the "Remark on false alarms" case in the theory. The matched-false-alarm sweep (R9, R10) tests whether v2 is faster *at equal* false alarms; that is the fair comparison.
## Matched false-alarm test (addendum R9, R10; `scripts/e14_sweep_eval.py` → `results/metrics/E14_matched.csv`)

Point A: frozen at its own threshold (c = 1) against RATCHET-2 at its smallest threshold scale c whose false-alarm rate is at most frozen's. This is E11's rule, unchanged.

| detector | frozen FA | v2 FA at match | c | seeds matched | frozen delay | **v2 delay** | v1 delay (E11) |
|---|---|---|---|---|---|---|---|
| ae | 5.98 | 5.28 | 3.0 | 5/5 | 1 | 2 | 2 |
| candi | 5.36 | 5.48 | 3.0 | 3/5 | 2 | 2 | 2 |
| iforest | 1.04 | 0.75 | 2.5 | 5/5 | 3 | 25 | 43 |
| m2n2 | 4.74 | 4.03 | 2.5 | 5/5 | 1 | **1** | 19 |
| moment | 0.21 | 0.96 | 3.0 | 0/5 | 277 | **65** | 116 |
| moment_norevin | 0.42 | 0.83 | 3.0 | 0/5 | 261 | **65** | 116 |
| mvtflow | 7.23 | 7.77 | 3.0 | 2/5 | 16 | 27 | 25 |
| vae | 5.90 | 5.28 | 2.5 | 5/5 | 1 | **1** | 26 |
| w1acas | 0.21 | 0.37 | 3.0 | 1/5 | 147 | **0** | 27 |
| KUKA ae (h) | 4.70 | 3.70 | 1.5 | 5/5 | 19.7 | 69.0 | 19.7 |
| KUKA iforest (h) | 5.27 | 4.56 | 1.15 | 5/5 | 108.9 | **24.7** | 128.8 |

- **R9 holds.** RATCHET-2 is no slower than frozen on 6/9 ME-AD detectors, where v1 managed 4/9. This was v1's E11 weakness (M2), and it is fixed.
- **R10 does not hold.** The KUKA AE score is slower (69 h against 19.7 h). The KUKA iForest score is 4.4x faster than frozen (24.7 h against 108.9 h; v1 128.8 h).
- **Not fully matched.** For moment, moment_norevin, w1acas, mvtflow and candi, RATCHET-2 did not reach frozen's FA in every seed even at c = 3, so those rows compare at a somewhat higher FA, following the protocol's fallback. The gradual detectors (moment, w1acas) are where RATCHET-2's speed matters most, and their frozen FA targets (0.21-0.42 per 1000) are very low.

## Why real-data false alarms exceed the nominal level (synthetic diagnosis, 14 Dec night)

The synthetic check used white noise with known truth, a 1000-cycle stream and single-scale RATCHET (`scratchpad e_diag.py`, reproduced in E15).

| | 95% threshold |
|---|---|
| oracle, parameters known | 6.64 |
| oracle, mean and sd estimated from 45 cycles (the ME-AD situation) | **7.43** |
| bootstrap, block 10, pool 45 / 200 / 2000 | **5.22** / 5.94 / 6.50 |
| bootstrap, block 1, pool 45 / 200 / 2000 | 6.59 / 6.58 / 6.63 |

With a 45-cycle calibration pool, the moving-block bootstrap gives a threshold that is far too low, for two reasons:

- The moving-block bootstrap underestimates the long-run variance of a short pool.
- It ignores the error in estimating the baseline mean and sd.

Both reasons push the threshold down. Every monitor is affected, frozen included. On white noise with a 45-cycle pool, 12-16 of 20 healthy streams raise a false alarm, against 1/20 with a 2000-cycle pool. This explains most of the excess false alarms on ME-AD (45 cycles per task) and why KUKA (326 per task) is close to nominal. It is a calibration problem shared by all monitors, not a defect of the one-way reference.

- **Dead end checked (14 Dec, night): data-driven bootstrap block length.** Politis-White automatic block lengths, with the Patton-Politis-White 2009 correction, computed on the calibration data only. The estimator was checked on AR(1) series and matches theory. The results: ME-AD f1 max 10.8 (so 11), f2 9.6 (so 10), KUKA 65.8. ME-AD's calibration pools have only 45 cycles per task, so the block cannot grow there, and block length is not what drives the ME-AD excess. No detection run was made with it, and the code was reverted.
- **Next target:** keep v2's speed and recover v1's false-alarm level, for example with a calibration that respects the real data's short-range dependence. Any such change gets its own protocol before the runs.
