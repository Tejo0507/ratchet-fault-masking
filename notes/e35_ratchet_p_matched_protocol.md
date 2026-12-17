# E35 protocol: RATCHET-P against the frozen reference at matched false alarms (real ME-AD)

Fixed on 17 Dec 2026, before any E35 run. This file is committed first.

## Why

At its nominal threshold RATCHET-P (single-scale RATCHET on the six peer contrasts, E12) was faster and quieter than RATCHET-2X on ME-AD family 2 (9 cycles and 2.86 false alarms per 1000, against 70 and 6.09). The paper prefers RATCHET-2X for its coverage of wear on all joints, but RATCHET-P has never been compared at matched false-alarm rates. E35 applies the matched rule of E17 and E29 to RATCHET-P.

## Runs

- **Command.** `run_owa.py --dataset me_ad_f1` and `--dataset me_ad_f2`, `--peer --modes oneway --seeds 0 1 2 3 4`, `--scales 0.5 0.6 0.7 0.8 0.9 1.0 1.15 1.3 1.5 1.75 2.0 2.5 3.0 4.0 5.0` (the E17 grid), outputs `E35_meadf1_sweep` and `E35_meadf2_sweep`.
- **Point A (E17 rule).** The frozen reference at c = 1, from the stored E17 sweep, against RATCHET-P at its smallest c whose false-alarm rate per 1000 healthy cycles is at most the frozen rate, per seed. If no c matches, RATCHET-P is taken at c = 5 and the seed is marked unmatched.
- **Comparison.** RATCHET-2X with full re-arm at point A, from the stored E29 evaluation (`E29_matched_phys.csv`).
- **Evaluation.** `scripts/e35_eval.py`. No setting is tuned after the runs.

## Hypotheses

- **Q1 (family 1).** At point A, RATCHET-P detects the fault in 5/5 seeds with median delay at most the frozen reference's.
- **Q2 (family 2).** The same on family 2.
- **Q3 (reported).** RATCHET-P's median delay at point A against RATCHET-2X's (65 and 194 cycles at point A in E29).

## How the result is used

- The result goes into the Supplementary Material and one sentence in the ablation paragraph of the Results.
- If Q1 or Q2 fails, the paper states that RATCHET-P's speed on that family comes with its false-alarm rate.
- If RATCHET-P is faster than RATCHET-2X at point A on both families, the paper says so and keeps RATCHET-2X as the main detector only on the ground of its coverage of wear that shifts all joints, which RATCHET-P cannot see by construction (Proposition 3).
