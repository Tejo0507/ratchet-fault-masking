# E15 results: RATCHET-2E (estimation-aware sieve-bootstrap calibration)

Protocol: `notes/ratchet2e_protocol.md`. The calibration was chosen on synthetic data in two disclosed rounds; the sieve (C4) was selected and fixed (3df9259) before these runs. Runner: `runners/run_e15.sh` (no tracebacks). Evaluation: `scripts/e15_eval.py`.

## Decision

Q1 (no masking) **fails**, Q6 holds, and 1 of 5 secondary hypotheses holds. **RATCHET-2 stays the main method.** RATCHET-2E is reported as a calibration ablation.

| | hypothesis | result | verdict |
|---|---|---|---|
| Q1 | every wear case detected | **ME-AD f1 physics 0/5 detected** | fails |
| Q2 | ME-AD f1 physics 5/5 at FA ≤ 6.94 | 0/5, FA 0 | fails |
| Q3 | ME-AD scores FA ≤ RATCHET-2 (≥ 8/9) and ≤ v1 (≥ 5/9) | 9/9 and 9/9 | **holds** |
| Q4 | ME-AD scores delay ≤ frozen for ≥ 7/9 | 4/9 | fails |
| Q5 | KUKA physics 5/5, delay ≤ 11.8 h | 5/5, **436.6 h** | fails |
| Q6 | ≤ 2/20 slope-0 alarms | 0/20 | **holds** |
| Q7 | family 2 5/5, delay < 210 | 5/5, delay 355 | fails |

## What happened

- **Detector scores: the calibration works as intended.** FA falls to frozen's level or below on every ME-AD detector, for example:
  - ae: 6.40 against frozen 5.98 and RATCHET-2 45.5.
  - MOMENT: 0.17 against frozen 0.21.

  At those false-alarm levels RATCHET-2E still beats frozen on the gradual detectors: MOMENT 125 vs 277 cycles, MOMENT without RevIN 125 vs 261, W1-ACAS 1 vs 147. These are effectively matched-false-alarm results with no threshold sweep, and every score run is detected (45/45).
- **Physics indicators: the calibration is far too conservative.** Thresholds become so high that ME-AD f1 wear is never flagged (0/5), and KUKA takes 437 h. The sieve fits an autoregression to only 45 cycles per task (ME-AD). A slowly wandering physics indicator then looks near-unit-root. Simulated over a 15,580-cycle horizon, that model wanders far more than the real healthy stream does, which inflates the thresholds.
- **Lesson.** With small calibration pools, the long-range behaviour of the healthy signal is not identifiable.
  - The block bootstrap extrapolates it too optimistically (E14: false alarms above nominal).
  - The sieve extrapolates it too pessimistically (E15: missed wear).
  - So nominal familywise control from 45 cycles per task is not achievable by resampling alone. This is why the paper reports observed false-alarm rates and matched-false-alarm comparisons (E11, E14 R9) rather than relying on the nominal β.
  - Masking here is caused by the threshold being set too high; the reference adapted nothing. Proposition 7 still holds (the statistic keeps all the wear), but a threshold far above the healthy range delays detection without bound when the worn level saturates below it. This is a calibration failure, not absorption.

## What this means for RATCHET

- RATCHET-2, with the E14 calibration, stays the main method.
- The sieve calibration is useful where the calibration pool is long, or for detector scores whose healthy dependence is short. A per-signal choice could come from the synthetic grid (n ≥ 326, φ ≤ 0.9: FA ≤ 0.175). That would be a new protocol, and it was not tried here.
