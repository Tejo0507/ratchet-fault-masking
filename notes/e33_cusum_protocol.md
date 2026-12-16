# E33 protocol: CUSUM against RATCHET-2X on the fresh E30 streams

Fixed on 17 Dec 2026, before any E33 run. This file is committed first. E33 is run after the results freeze (tag `results-freeze-2026-12-15`) and is reported as a post-freeze experiment.

## Why

The paper compares the one-sided CUSUM only with single-scale RATCHET (E2LFR, replicated streams 0-9): CUSUM was faster on the three slowest ramps without task changes and slower at every slope with task changes. CUSUM has never been run against RATCHET-2X, the detector the paper proposes. On different streams RATCHET-2X took 426 cycles at the slowest slope without task changes (E30, full re-arm) and CUSUM 432 (E2LFR), which cannot be compared directly. E33 runs CUSUM on the same 20 fresh streams as E30, so every comparison is paired.

## Runs

- **Streams.** `scripts/run_owa_voraus.py` with the E30 settings: `--horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001`, both conditions, stream seeds 10-29, `--seeds k --stream-seed k`.
- **Monitor.** `--modes cusum` (one-sided CUSUM per indicator on the standardised signal, k = 0.5, threshold from the same moving-block bootstrap at the same family-wise level beta = 0.05 as every other monitor). Output `E33_cusum/seed<k>`.
- **Comparison.** RATCHET-2X with full re-arm (`E30_Xra`, the adopted main detector), paired by (stream seed, condition, slope). A missed run counts as an infinite delay. The frozen reference (`E30_frozen`) is listed for context.
- **Evaluation.** `scripts/e33_eval.py`. No setting is tuned after the runs.

## Hypotheses

- **K1 (no masking).** CUSUM detects all 160 wear runs. Reported, not a test of RATCHET-2X.
- **K2 (with task changes).** Over the 80 paired runs with task changes, RATCHET-2X's delay is below CUSUM's: paired one-sided Wilcoxon p < 0.05, and its median delay is lower at each of the four slopes.
- **K3 (no task changes, slow wear).** At slopes 0.0002 and 0.0001 without task changes (40 paired runs), RATCHET-2X's median delay is at most 1.1 times CUSUM's.
- **K4 (no task changes, all slopes).** The median paired ratio RATCHET-2X/CUSUM over the 80 runs without task changes is at most 1.1.

## How the result is used

- Every outcome is reported in the Supplementary Material with the per-cell table, and the CUSUM sentence of the Results is updated to the RATCHET-2X comparison whatever the outcome.
- If K3 or K4 fails, the paper states that CUSUM is faster than RATCHET-2X on stable slow ramps, with the measured size.
- If K2 fails, the paper drops the claim that RATCHET is faster than CUSUM with task changes for RATCHET-2X and keeps it only for single-scale RATCHET.
- The false-alarm comparison on KUKA (E4: CUSUM 17.8, RATCHET 1.93 per 1000) is unchanged by E33.
