# E16 results: RATCHET-2X (joint signals and peer contrasts in one RATCHET-2)

Protocol: `notes/ratchet2x_protocol.md` (70f0779), fixed before the runs. Runner: `runners/run_e16.sh` (no tracebacks). Evaluation: `scripts/e16_eval.py`.

## Decision

X1 and X6 hold, and 4 of 5 secondary hypotheses hold, so **RATCHET-2X becomes the paper's main RATCHET detector**. X7 (false alarms) fails.

| | hypothesis | result | verdict |
|---|---|---|---|
| X1 | no masking | global ramps 80/80, dip 40/40, excursion 40/40, local 60/60, ME-AD f1 5/5, f2 5/5 | **holds** |
| X2 | local wear ≤ 1.1 × RATCHET-2P and < RATCHET-2 | 149.5 vs 147.5 (2P) and 185.5 (R2) | **holds** |
| X3 | global no-task ramps ≤ 1.1 × RATCHET-2 | 172.5 vs 169.5 | **holds** |
| X4 | ME-AD f1 5/5, delay ≤ RATCHET-2 | **18** vs 64 (frozen 69) | **holds** |
| X5 | ME-AD f2 5/5, delay ≤ RATCHET-2 | 70 vs 70 (frozen 224) | **holds** |
| X6 | ≤ 2/20 slope-0 alarms | 2/20 | holds, at the limit |
| X7 | ME-AD f1 FA ≤ RATCHET-2P | 31.4 vs 28.4 per 1000 | fails |

## All benchmarks (median delay in stream cycles; detected / runs)

| benchmark | frozen | v1 | RATCHET-2 | RATCHET-2P | **RATCHET-2X** |
|---|---|---|---|---|---|
| global ramps, no-task (40) | 205 | 190.5 | 169.5 | - | 172.5 |
| global ramps, all (80) | 175 | 195.5 | 186 | - | 190 |
| dip then wear (40) | 259 | 220.5 | 192.5 | - | 196 |
| excursion then wear (40) | 394.5 | 228 | 174.5 | - | 173.5 |
| local wear, one joint (60) | 218.5 | 221 | 185.5 | 147.5 | **149.5** |
| ME-AD f1 physics: delay / FA | 69 / 3.99 | 67 / 6.94 | 64 / 15.95 | 16 / 28.4 | **18** / 31.4 |
| ME-AD f2 physics: delay / FA | 224 / 1.09 | 210 / 3.33 | 70 / 4.16 | 146 / 4.69 | **70** / 5.99 |
| slope 0, streams with an alarm (/20) | 0 | 0 | 0 | - | 2 |
| harmless return, streams with an alarm (/10) | 0 | 10 | 10 | 2 | 10 |

Everything is detected (all runs, every monitor in this table).

## Reading

- **One detector, the best of both.** On local wear RATCHET-2X matches the peer-only monitor; on global wear it matches RATCHET-2; it beats both on ME-AD f1 except RATCHET-2P's 16. It keeps no-absorption on every column (Proposition 7 applied per column).
- **The cost:**
  - More false alarms on ME-AD f1 (31.4 per 1000). This is the small-calibration-pool problem diagnosed in E14/E15, now spread over 2J columns.
  - 2/20 slope-0 streams alarm, which is exactly the limit.
  - It is not invariant to harmless whole-robot changes: 10/10 harmless returns alarm, against RATCHET-2P's 2/10. Invariance needs the peer-only monitor.
- **Family 2 caution.** v1's peer monitor (RATCHET-P, E13) detected family 2 in 9 cycles; RATCHET-2P takes 146 and RATCHET-2X 70. The multi-scale joint thresholds spend part of the budget on the fast channel, which does not help this fault. This is reported as a limitation, and no setting was changed after seeing it.
  - **Diagnostic (seed 0; nothing tuned).** v1's peer monitor crossed its threshold only marginally at +9 cycles: score 10.59 against threshold 10.31, with its last pre-fault false alarm at −484. RATCHET-2P raised a false alarm at −264, and its re-arm reset the reference to that elevated level. Its score in the first 20 fault cycles peaked at 0.84 of threshold, and it alarmed once the wear had grown (+146).
  - So the gap comes from one late false alarm plus a marginal v1 crossing, not from a systematic speed deficit. This is the re-arming cost described by Proposition 5: a false alarm shortly before the fault delays detection by the time the reference needs to come back down.
- **Operating point.** The matched-false-alarm view (E11/E14) matters for the paper. RATCHET-2X's speed comes partly with a higher false-alarm rate on ME-AD, so the paper should report it alongside the false-alarm rate. Choosing between thresholds is the operator's call, and the operating curves show the trade-off.
