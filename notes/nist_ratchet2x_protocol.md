# E24 protocol: RATCHET-2X on NIST UR5 (harmless condition changes, no fault)

Fixed on 15 Dec 2026 at about 00:55, before any E24 run.

## Why

NIST UR5 (E3) is the false-alarm benchmark: payload, speed and cold-start changes, no fault, 1098 stream windows. All earlier physics monitors (frozen, v1, symmetric, CUSUM, and the peer versions) raise 0 alarms there. RATCHET-2X has twice as many columns and joint thresholds, so it must be checked on NIST too.

## Runs

`run_owa.py --dataset nist --modes ratchet2 --augment --out E24_nist` (5 seeds, same loader and indicators as E3_owa_nist). Plain RATCHET-2 (`--modes ratchet2`) → `E24_nist_plain` for reference.

## Hypotheses (5 seeds; rate = alarms per 1000 windows)

- **N1.** RATCHET-2X's mean false-alarm rate is ≤ 10/1000, the nominal α = 0.01 rate used in E3.
- **N2.** RATCHET-2X's Tier-1 (peer-column) false-alarm rate is ≤ its Tier-2 rate. Harmless condition changes act on all joints together.

All results are reported, with the per-condition breakdown.
