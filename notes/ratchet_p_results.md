# E12 results: RATCHET-P (peer-referenced one-way monitor)

Protocol: `notes/ratchet_p_protocol.md`, committed (d11fd05) before any run. Code and tests committed in 0dfa037 before the runs. Runner: `runners/run_e12.sh` (outside the repo). Evaluation: `scripts/e12_eval.py` → `results/metrics/E12_per_run.csv`.

**Fix during the runs.** The NIST run failed the first time: one NIST joint indicator is always missing, and others miss 5-17% of cycles, which the first version of `PeerContrast` did not handle. The fix keeps the monitor's own column rule (columns more than half finite in calibration) and uses a NaN-aware median. With no missing values (voraus, ME-AD) the output is mathematically identical, so only NIST was re-run.

## Voraus, 10 independent healthy streams (notask, onset 120, horizon 1200, slope 0.0005)

P = RATCHET-P, R = RATCHET, F = frozen. Median delay in cycles after onset [95% bootstrap CI over runs].

| condition | F | R | P |
|---|---|---|---|
| wear in one joint (60 runs: 6 joints × 10) | 218 [209, 235], 60/60 | 221 [210, 245], 60/60 | **198 [152, 229], 60/60** |
| 2-SD common-mode dip, then wear in one joint (60 runs) | 420 [400, 471] | 226 [210, 256] | **198 [149, 228]** |
| wear in all 6 joints (10 runs) | 125 [114, 140] | 148 [137, 159] | 216 [191, 260] |

Streams with any alarm (of 10):

| condition | F | R | P |
|---|---|---|---|
| no wear | 0 | 0 | 0 |
| harmless common-mode dip, then return | 0 | **10** | **0** |
| the same with per-joint dip factors from U[0.5, 1.5] | 0 | 10 | 3 |

No run of any monitor had a pre-onset alarm.

Median delay by worn joint (one-joint wear):

| joint | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| F | 175 | 125 | 227 | 218 | 340 | 254 |
| R | 174 | 152 | 237 | 217 | 316 | 289 |
| P | 123 | 113 | 226 | 142 | 254 | 253 |

P's delays with the dip are **identical, joint by joint,** to its delays without the dip. This is the common-mode invariance working exactly as stated.

## Real data, 5 seeds

| | F | R | P |
|---|---|---|---|
| ME-AD family 1: false alarms per 1000 label-0 cycles | 3.99 | 6.94 | 11.34 |
| ME-AD family 1: real joint-3 wear detected | 5/5 | 5/5 | 5/5 |
| ME-AD family 1: median delay (cycles) | 69 | 67 | **37** |
| NIST UR5, harmless changes only: false alarms per 1000 | 0 | 0 | 0 |

On ME-AD, P's extra false alarms fall in the same mid-campaign stretch (time key 0.4-0.8) as R's and F's, so they come from the same real healthy excursion with more repeat alarms, not from new places. NIST cannot separate the monitors, because none of them alarms there.

## Hypotheses

- **P1 (local wear): HOLDS.** P detects 60/60. Pooled median delay ratio P/R = 0.90, so P is faster, not merely within the 1.3 limit.
- **P2 (harmless return): HOLDS.** P alarms in 0/10 streams, against 10/10 for R.
- **P3 (non-uniform return): HOLDS.** P alarms in 3/10, R in 10/10.
- **P4 (dip then local wear): HOLDS.** Median delay 198 vs 226. One-sided Wilcoxon over 60 pairs: p = 9.9e-12.
- **P5 (no wear): HOLDS.** 0/10.
- **L1 (predicted limitation, all-joint wear missed in ≥ 8/10): DOES NOT HOLD.** P detected all 10 runs, but later than R (216 vs 148). The likely reason is that the simulated wear is equal in raw motor-torque units, not in each joint's standardised indicator units. The contrast therefore keeps part of it. Wear that is identical in standardised units would still be invisible (exact invariance, tested in `tests/test_oneway.py`).
- **P6 (real local wear): HOLDS.** 5/5 seeds, and faster than R (37 vs 67 cycles).
- **P7 (fewer real false alarms than R on ME-AD): DOES NOT HOLD.** 11.34 vs 6.94 per 1000.
- **P8 (NIST false alarms no higher than R): HOLDS, but uninformative** (0 vs 0).

## Correction to the protocol text

The protocol says that R and F alarm in 10/10 harmless-return streams in E7R. For the notask condition used here, that holds for R only: F alarms in 0/10. Frozen's 10/10 in E7R was under task changes. The comparison that matters, P against R, is unaffected.

## Reading for the paper

- RATCHET-P removes RATCHET's most visible failure, the harmless return (10/10 → 0/10), without a temperature sensor or any other covariate. It escapes Proposition 4 for common-mode changes, which is the case that proposition was about.
- It makes a harmless common-mode dip irrelevant: frozen loses 200 cycles to it (218 → 420), RATCHET loses 5 (221 → 226), and RATCHET-P loses none.
- It is faster on local wear, both simulated (0.90x R's delay) and real (ME-AD joint-3 gearbox, 37 vs 67 cycles). The likely reason is that the contrast also cancels shared healthy noise.
- The cost: more real false alarms on ME-AD (11.3 vs 6.9 per 1000) and slower detection of wear spread over all joints. Report both.
- Suggested framing: RATCHET-P is a local-wear variant that complements RATCHET. Neither dominates the other.
