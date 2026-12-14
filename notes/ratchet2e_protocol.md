# E15 protocol: RATCHET-2E, calibration that accounts for estimating the healthy baseline

Fixed on 14 Dec 2026 (night), before any RATCHET-2E run. Commit this file first.

## Why

RATCHET standardises each task with a mean and spread estimated from that task's calibration cycles. On ME-AD there are only 45 per task. The standard error of the estimated mean is about 1/√45 ≈ 0.15 standard deviations, larger than RATCHET-2's slow-channel noise floor (σ_s ≈ 0.10). The block bootstrap resamples the same 45 cycles, so every bootstrap stream has exactly the estimated mean and spread. The thresholds therefore ignore the estimation error, which in statistical process control is the Phase I estimation effect (for example Jensen et al. 2006, J. Quality Technology).

This is a first-principles explanation of the excess false alarms seen in E14 (R4). It was not found by searching over settings on the evaluation streams. No RATCHET-2E number has been computed.

## Method (no new parameter)

Mode `ratchet2e` is RATCHET-2 with one change in calibration. For each bootstrap stream and each task k:

1. Draw a moving-block resample of task k's standardised calibration pool, of the pool's own length (same blocks of 10).
2. Compute its mean m* and standard deviation s*.
3. Standardise that task's bootstrap cycles as (z − m*)/s*.

This is exactly what the real stream undergoes, standardisation with parameters estimated from a finite sample, now reproduced inside the bootstrap.

- **Unchanged:** the channels, the reference, re-arming, β = 0.05, B = 200 and the joint thresholds.
- **Guarantee kept:** Propositions 1 and 7 (no absorption) hold for any threshold.

## Addendum (same night, before any real-data RATCHET-2E run): choose the calibration on synthetic data

A synthetic check showed that the estimation-aware step alone is not enough. On white noise with a 45-cycle pool, it reduced healthy streams with a false alarm from 16/20 to 12/20, against a nominal 1/20. The 10-cycle moving block also biases the threshold low for short pools (notes/ratchet2_results.md). The calibration used by `ratchet2e` is therefore **selected on synthetic data with known truth only**, by this rule, before any real-data run.

**Candidates.** All use RATCHET-2's channels, reference and joint thresholds. All except C0 also apply the estimation-aware step above.

- C0: moving-block bootstrap, block 10. This is current RATCHET-2.
- C1: C0 plus the estimation-aware step (the method above).
- C2: estimation-aware, moving-block bootstrap with a data-driven block length. The Politis-White automatic length, with the 2009 correction, is computed per indicator column on the pool. Use the median over columns, rounded up, clipped to [1, n/3].
- C3: estimation-aware, stationary bootstrap (Politis and Romano 1994). Circular, with geometric block lengths whose mean is C2's block length.

**Synthetic grid.**

- Healthy AR(1) streams with unit variance, φ ∈ {0, 0.5, 0.9}.
- Calibration pool n ∈ {45, 326, 2000} (ME-AD, KUKA and a large pool).
- Horizon 1000, 40 seeds per cell, β = 0.05, B = 100.
- Each seed draws a pool and an independent healthy stream from the same process, standardised with the pool's estimated mean and sd as in the real pipeline.

**Selection rule.** For each candidate, take the healthy any-alarm rate in each of the 9 cells, and pick the candidate with the smallest worst-case excess over β. Ties within 0.025 go to the lower mean slow-channel threshold, because that one is faster. φ = 0.9 with n = 45 has only about 2 effective samples, so no method can be calibrated there. That cell is reported but excluded from the worst case.

The chosen candidate becomes `ratchet2e` for the real runs and hypotheses below, which are unchanged.

**Round 1 result (synthetic only; `results/metrics/E15_calib_select.csv`).**

- The rule selected C2, with a worst-case excess of 0.55.
- No block candidate is acceptable. With φ = 0.5, even a 2000-cycle pool gives 25-32% healthy streams with an alarm, against 2.5% for white noise. Block resampling breaks the dependence at block joins and biases the long-run variance low, by an amount of order 1/b.

**Round 2 (added before any real-data run, disclosed here).**

- **C4:** estimation-aware sieve bootstrap (Bühlmann 1997). Per indicator column, an AR(p) is fitted by least squares, with p chosen by AIC up to min(10, n/6) and constrained to be stationary. Residual rows are resampled jointly, which keeps the correlation between joints. Each bootstrap simulates a pool of the calibration length followed by the stream, and the stream is standardised with the simulated pool's mean and sd.
- **Selection:** the same grid and the same selection rule, applied to C0-C4.
- **Synthetic sanity check:** on an AR(1) with φ = 0.7 and n = 3000, the fit gives order 1, φ̂ = 0.698, and a simulated lag-1 correlation of 0.71.

**Round 2 result (`results/metrics/E15_calib_select_round2.csv`).** The rule selects **C4 (sieve)**, with a worst-case excess of 0.275. The other candidates' worst-case excesses were 0.55-0.825.

Healthy any-alarm rate (40 seeds per cell):

| φ, n | C0 | C2 | **C4** |
|---|---|---|---|
| 0, 45 | 0.725 | 0.275 | 0.275 |
| 0, 326 | 0.375 | 0.100 | 0.075 |
| 0, 2000 | 0.025 | 0.025 | 0.025 |
| 0.5, 45 | 0.875 | 0.600 | 0.325 |
| 0.5, 326 | 0.550 | 0.500 | 0.125 |
| 0.5, 2000 | 0.325 | 0.250 | 0.175 |
| 0.9, 326 | 0.875 | 0.550 | 0.125 |
| 0.9, 2000 | 0.475 | 0.050 | 0.050 |
| 0.9, 45 (excluded) | 1.000 | 0.750 | 0.450 |

**Diagnostic, which does not change the selection.** The cell is φ = 0.5, with B = 100 and B = 400 (40 seeds).

- Single-scale RATCHET with the sieve calibration is close to nominal: 0.025-0.125 at n = 2000, and 0.075 at n = 326.
- RATCHET-2's joint thresholds stay above nominal: 0.125-0.175. The remaining excess comes from the joint three-channel threshold step, not from the resampling. This is a known residual.

`RATCHET2E_CALIB = "est_sieve"` was set before the real runs were launched.

## Runs

- **Real data:** every real stream on which E14 ran, with the same commands as E14 using `--modes ratchet2e`: KUKA physics and both KUKA detector scores, ME-AD f1 physics and all 9 detector scores, and ME-AD f2 physics.
- **Replicated voraus streams:** E2LFR ramps, E2LFRZ slope 0, E7R_dip2 and E8_bump6.

## Hypotheses (RATCHET-2E against E14's RATCHET-2 and v1)

- **Q1 (no masking).** Every wear case in E14's R1 is detected (same counts).
- **Q2 (ME-AD f1 physics).** 5/5 detected with FA ≤ v1's 6.94 per 1000.
- **Q3 (ME-AD scores).** FA ≤ RATCHET-2's for ≥ 8/9 detectors, and ≤ v1's for ≥ 5/9.
- **Q4 (speed kept on ME-AD scores).** Median delay ≤ frozen's for ≥ 7/9 detectors (E14's R3).
- **Q5 (KUKA physics).** 5/5, mean delay ≤ v1's 11.8 h.
- **Q6 (healthy).** ≤ 2/20 slope-0 streams alarm.
- **Q7 (family 2).** 5/5, median delay < v1's 210 cycles.

## Decision rule

RATCHET-2E replaces RATCHET-2 as the main RATCHET if Q1 and Q6 hold and at least 4 of Q2, Q3, Q4, Q5, Q7 hold. Otherwise RATCHET-2 stays the main method, and RATCHET-2E is reported as the calibration ablation. Every result is reported.
