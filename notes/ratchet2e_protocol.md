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
