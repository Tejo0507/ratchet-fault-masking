# E16 protocol: RATCHET-2X, one detector for global and local wear

Fixed on 14 Dec 2026 at about 23:20, before any RATCHET-2X run. Commit this file first.

## Why

- RATCHET-2 watches each joint's signal. It is the best detector of wear that raises all joints (E14 global ramps: 170 cycles median), but it treats local wear like any other change.
- The peer contrast d_j = z_j − med_{k≠j} z_k (RATCHET-P) is invariant to changes common to all joints and passes local wear through unchanged (Proposition 6). It was 1.8-23x faster on the two real ME-AD gearbox faults, but it cannot see wear that is identical on all joints.
- RATCHET-2X monitors **both** in one RATCHET-2: the columns are [z_1..z_J, d_1..d_J], and the joint per-channel thresholds share one familywise false-alarm budget across all 2J columns.
- The bootstrap resamples whole rows, so the exact relation between z and d within a cycle is kept.
- No monitor code changes: the runners stack the columns (`--augment`, strategy suffix `_aug`).
- Proposition 7 applies to every column, so no-absorption holds for both global and local wear.

## Runs (mode `ratchet2`, `--augment`; comparators as listed)

- **Replicated voraus, 10 streams:** E2LFR, E2LFRZ, E7R_dip2, E8_bump6, E12_local_j1-j6, E12_return (same settings as E14 and E12).
- **Comparator not run before:** RATCHET-2 without peer columns on E12_local_j1-j6 and E12_return.
- **ME-AD f1 physics:** `--augment --out E1f1_owa_repro`.
- **ME-AD f2 physics:** `--augment`. Comparator: `--peer --modes ratchet2 --out E13_meadf2_peer`.
- **Not run:** KUKA (its indicators are not per-joint) and detector scores (a single column).

## Hypotheses

- **X1 (no masking):** every wear run is detected: E2LFR 80/80, E7R_dip2 40/40, E8_bump6 40/40, E12_local 60/60, ME-AD f1 and f2 physics 5/5.
- **X2 (local wear, 60 runs):** X's median delay ≤ 1.1 × RATCHET-2P's (147.5) **and** below RATCHET-2's.
- **X3 (global no-task ramps, 40 runs):** X's median delay ≤ 1.1 × RATCHET-2's (170).
- **X4 (ME-AD f1 physics):** 5/5 with median delay ≤ RATCHET-2's 64.
- **X5 (ME-AD f2 physics):** 5/5 with median delay ≤ RATCHET-2's 70.
- **X6 (healthy):** ≤ 2/20 slope-0 streams alarm.
- **X7 (false alarms):** ME-AD f1 physics FA ≤ RATCHET-2P's 28.4 per 1000.

The harmless return (E12_return) is reported without a hypothesis. X keeps the z columns, so it should alarm there like RATCHET-2.

## Decision rule

RATCHET-2X becomes the paper's main RATCHET detector if X1 and X6 hold and at least 4 of X2, X3, X4, X5, X7 hold. Otherwise RATCHET-2 stays the main method, and X is reported. Every result is reported.
