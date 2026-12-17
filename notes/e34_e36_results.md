# E34-E36 results

Protocols: `notes/e34_cusum_variants_protocol.md`, `notes/e35_ratchet_p_matched_protocol.md`, `notes/e36_long_horizon_protocol.md`, committed before any run (commit 6334c8c). Evaluation scripts committed before any result was read (118789d). Evaluation: `scripts/e34_eval.py`, `scripts/e35_eval.py`, `scripts/e36_eval.py`. All runs on CPU.

## Deviations

- E34: the two 12-column variants could not run on KUKA. Its fingerprints move one joint at a time, so there are no per-joint peer columns (the runner stops with "--augment needs per-joint indicators"). RATCHET-2X was never run on KUKA for the same reason; the KUKA reference is RATCHET-2 on the raw indicators.
- E34: `e34_eval.py` was corrected after the first run for a duplicate column name, a wrong stored strategy name for the E29 reference (`ratchet2_aug_c1`, which is the full re-arm sweep) and the KUKA reference label. No hypothesis rule was changed.

## E34: stronger CUSUM baselines

Synthetic streams 10-29 (paired with RATCHET-2X full re-arm, `E30_Xra`), median delay in cycles:

| variant | no tasks 0.0001 / 0.0002 / 0.0005 / 0.002 | tasks 0.0001 / 0.0002 / 0.0005 / 0.002 | C1 | C2 (p) | C3 (ratio) |
|---|---|---|---|---|---|
| CUSUM-12 (k 0.5) | 394.5 / 246 / 128 / 48 | 704 / 474.5 / 303 / 116 | 160/160 | holds (3.9e-15) | holds (0.985) |
| CUSUM-k0.25 (raw) | 391 / 237.5 / 130 / 53 | 769.5 / 542 / 313.5 / 152 | 160/160 | holds (3.9e-15) | holds (0.989) |
| CUSUM-12-k0.25 | 304 / 238 / 132.5 / 55 | 785.5 / 549 / 318.5 / 154.5 | 160/160 | holds (3.9e-15) | holds (0.992) |
| RATCHET-2X | 426 / 250.5 / 125 / 44 | 527.5 / 311.5 / 155 / 53 | | | |

- With task changes RATCHET-2X was faster than every variant at every slope (paired ratios 0.34 to 0.71).
- Without task changes the median paired ratio was 0.985 to 0.992, so the variants and RATCHET-2X were equal overall. At the slowest slope every variant had the lower median (394.5, 391 and 304 against 426 cycles; median paired ratios 1.04, 1.07 and 1.34).
- No variant and no RATCHET-2X run alarmed in the 120 healthy cycles before onset.

Real data (C4, reported; false alarms per 1000 healthy cycles, detected, median delay in cycles, KUKA in hours):

| monitor | ME-AD f1 | ME-AD f2 | KUKA | NIST FA |
|---|---|---|---|---|
| CUSUM k 0.5, raw (stored E1/E4) | 10.68, 5/5, 242 | not run | 17.82, 5/5, 0.0 h | 0.00 |
| CUSUM-12 | 61.99, 5/5, 19 | 26.29, 5/5, 50 | not applicable | 0.00 |
| CUSUM-k0.25 | 6.65, 5/5, 342 | 12.60, 5/5, 204 | 10.68, 5/5, 4.9 h | 0.00 |
| CUSUM-12-k0.25 | 32.32, 5/5, 39 | 13.85, 5/5, 60 | not applicable | 0.00 |
| RATCHET-2X (KUKA: RATCHET-2) | 20.73, 5/5, 18 | 6.09, 5/5, 70 | 2.57, 5/5, 7.4 h | 0.00 |

CUSUM-12 matched RATCHET-2X on family 1 (19 against 18 cycles) and both 12-column variants were faster on family 2 (50 and 60 against 70), with 1.6 to 4.3 times its false alarms; CUSUM-12-k0.25 took 39 cycles on family 1. The raw k 0.25 variant was quieter on family 1 (6.65 against 20.73) and 19 times slower (342 against 18 cycles). On KUKA every CUSUM raised 4 to 7 times the false alarms of RATCHET-2. These real-data comparisons are at nominal thresholds, not at matched false-alarm rates.

## E35: RATCHET-P at matched false alarms

| family | RATCHET-P nominal (FA, delay) | point A: RATCHET-P | frozen | RATCHET-2X (E29) | Q |
|---|---|---|---|---|---|
| f1 | 11.34, 37 | 28 (c 1.75, 5/5 matched) | 69 | 65 | Q1 holds |
| f2 | 2.86, 9 | 210 (c 1.3-1.75, 5/5 matched) | 224 | 194 | Q2 holds |

RATCHET-P was no later than the frozen reference at its false-alarm rate on both families. Against RATCHET-2X at the same point it was faster on family 1 (28 against 65 cycles) and slower on family 2 (210 against 194). Its nominal family-2 speed (9 cycles) came with its false-alarm rate. RATCHET-2X stays the main detector: it is not slower on both families, and RATCHET-P cannot see wear that shifts all joints (Proposition 3).

## E36: false alarms beyond the calibrated horizon

40 healthy streams (seeds 30-49, both conditions) of 6600 cycles, thresholds calibrated for 1320. Alarms per 1000 cycles and share of streams with any alarm, per window of 1320 cycles:

| monitor | w1 | w2 | w3 | w4 | w5 | any alarm by 6600 |
|---|---|---|---|---|---|---|
| frozen | 0 (0.00) | 0 | 0 | 0 | 0 | 0.00 |
| RATCHET-2X | 0.038 (0.05) | 0.189 (0.25) | 0.246 (0.30) | 0.076 (0.10) | 0.189 (0.25) | 0.55 |
| RATCHET-2X floored (c 2) | 0.057 (0.075) | 0 | 0.019 (0.025) | 0.019 (0.025) | 0 | 0.125 |

- L1 holds: 0.05 of streams alarmed within the calibrated horizon (limit 0.10).
- L2 does not hold: 10 alarms in window 5 against 2 alarms in window 1 (limit 9). Beyond its horizon RATCHET-2X raised about five times as many false alarms, almost all on streams without task changes (34 of 37 alarms in windows 2-5), and 55% of streams alarmed at least once by five times the horizon.
- L3 holds: the floored reference raised no alarm in window 5 and alarmed on 12.5% of streams by cycle 6600.

As the protocol fixed, the paper states the measured growth, that the threshold must be recalibrated within its horizon, and names the floored reference as the remedy for long horizons with these numbers.
