# E14: RATCHET-2, a multi-resolution one-way detector (protocol)

Fixed and committed on 14 Dec 2026, before the code exists and before any run. All settings below are chosen now, from the design argument, and are not tuned on any result.

## Why: version 1's measured weaknesses

1. **High threshold, slow on abrupt changes.** v1's reference is the running minimum of a noisy 25-cycle EWMA. That minimum drifts below the true baseline, so the healthy statistic is biased upward and the bootstrap threshold is high (about 11-12 smoothed SDs). On detector scores that jump at the wear, v1 is slower than frozen at equal false alarms: E11 M2 failed, for example VAE 26 vs 1 cycles, iForest 43 vs 3.
2. **One time scale.** A 25-cycle EWMA is too slow for jumps and noisier than needed for very slow creep.
3. **The variants were separate.** RATCHET-S (slow reference) was faster on ramps (264 vs 316) and on the KUKA leak (2.5 h vs 11.8 h), but it was a separate monitor.

## Design (`mode="ratchet2"`)

For each task and indicator column, with z standardised as in v1:

- **Three smoothers:** EWMAs with spans 5 (fast), 25 (mid, the v1 span) and 100 (slow): m_f, m_m, m_s.
- **One reference:** r = running minimum of m_s. The slow smoother's minimum has much less downward bias than v1's.
- **Three channel statistics:** S_c = max_j (m_c − r) / σ_c, where σ_c is the white-noise SD of an EWMA with span c.
- **Joint calibration.** Healthy block-bootstrap streams (the same generator as v1, B = 200, blocks of 10, real task schedule, horizon = stream length) give each channel's maximum over the horizon. Per-channel thresholds h_c are the (1 − γ) quantiles of those maxima, with γ the largest value for which P(any channel exceeds its threshold) ≤ β = 0.05 on the bootstrap. Score = max_c S_c / h_c; alarm when the score exceeds 1.
- **Re-arm** after an alarm: r ← m_m and m_s ← m_m. This is the same idea as v1 (r ← m) and stops the lagging slow smoother from re-triggering at once.
- **Unseen tasks:** the same burn-in as v1 (25 cycles; all smoothers start from the burn-in level).
- **No absorption (Proposition 1 carries over).** r is a running minimum of a linear smoother, so wear raises each m_c but never r, except through a re-arm. Every channel gains the full smoothed wear.

Peer variant: `ratchet2` on RATCHET-P peer contrasts (`--peer`), called RATCHET-2P.

The v1 code path is untouched. A test checks that v1 outputs are unchanged.

## Runs (all comparisons against existing v1, frozen and symmetric outputs on the same streams)

- **Replicated voraus (10 streams):** E2LFR (ramps; notask and tasks; slopes 0.002, 0.0005, 0.0002, 0.0001), E2LFRZ (slope 0), E7R_dip2 (dip then wear), E7R_dip2_recover, E8_bump6 (excursion then wear). `--modes ratchet2`, added to the same folders.
- **Detector scores (E6S):** ME-AD family 1 (9 detectors) and KUKA (AE, iForest), 5 seeds, `run_score_owa.py --modes ratchet2`.
- **Physics, real:** KUKA E4, ME-AD family 1 (`E1f1_owa_repro`), ME-AD family 2 (E13 folder), 5 seeds.
- **RATCHET-2P:** E12_return, E12_local_j1..6, ME-AD family 1, with `--peer`.

## Hypotheses (v2 = RATCHET-2, v1 = RATCHET)

- **R1 (no masking).** v2 detects every wear case: 80/80 replicated ramps, all E7R_dip2 and E8_bump6 runs, KUKA 5/5 (physics and both score detectors), ME-AD family 1 5/5 (physics) and 45/45 detector-seed score runs.
- **R2 (slow ramps).** Pooled over the 40 no-task ramp runs, v2's median delay ≤ v1's, and the one-sided Wilcoxon test on paired delays (v1 − v2) gives p < 0.05.
- **R3 (abrupt scores).** On ME-AD scores, v2's median delay ≤ frozen's for at least 7 of the 9 detectors (v1: 5/9).
- **R4 (false alarms on scores).** v2's ME-AD false alarms per 1000 label-0 cycles ≤ v1's for at least 6 of the 9 detectors.
- **R5 (KUKA physics).** v2 detects the leak 5/5 at ≤ 2.5 false alarms per 1000 healthy cycles, with mean delay ≤ v1's 11.8 h.
- **R6 (no wear).** At most 2 of the 20 replicated slope-0 streams have any v2 alarm.
- **R7 (harmless change, then wear).** v2's median delay is below frozen's in both E7R_dip2 no-task cells and in both E8_bump6 cells.
- **R8 (family 2).** v2 detects the family-2 final phase 5/5.

## Decision rule, fixed now

v2 becomes the paper's main RATCHET if **R1 and R6 hold** and **at least 4 of R2, R3, R4, R5, R7, R8 hold**. Otherwise v2 is reported as a variant, and v1 stays the main method. Every result is reported, including the hypotheses that fail.

## Addendum (14 Dec 2026, evening), committed before the run: matched false-alarm test

This is the E11 sweep and matching rule (`notes/matched_fa_protocol.md`) with `ratchet2` in place of `oneway`. All channel thresholds are scaled by the same c. Command: `run_matched_fa.py --modes ratchet2 --out E14_sweep.csv`; frozen comes from `E11_sweep.csv`.

- **R9 (point A, ME-AD).** At frozen's false-alarm rate, v2's median delay is ≤ frozen's for at least 6 of the 9 detectors. This is the hypothesis that v1 failed (E11 M2: 4/9).
- **R10 (point A, KUKA).** At frozen's false-alarm rate, v2's median delay is at most 10% above frozen's for both KUKA detectors. This is v1's E11 M4.

R9 and R10 are reported alongside R1-R8. They do not change the decision rule above.
