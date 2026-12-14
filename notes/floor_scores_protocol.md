# E28 protocol: floored RATCHET-2 on detector scores at matched false alarms

Fixed on 15 Dec 2026 at about 01:30, before any E28 run.

## Why

RATCHET-2 failed R10 (E14): on the KUKA AE score it was much slower than frozen at frozen's false-alarm rate (69 h vs 19.7 h). The floor (E26, Prop. 9) stops the reference sinking, which lowers the thresholds. That is the plausible cause of a slow response at matched false alarms on a long stationary score stream. E28 tests the floor on scores, unchanged from E26 (c = 2, selected on synthetic data only).

## Method

- **Sweep.** E11's sweep and matching rule (`run_matched_fa.py`), mode `ratchet2_floor2` (RATCHET-2 with `r2_floor = 2`), → `E28_sweep.csv`. Frozen and v1 come from `E11_sweep.csv`, RATCHET-2 from `E14_sweep.csv`.
- **Scope.** The 9 ME-AD detector scores and the 2 KUKA detector scores, as in R9 and R10.

## Hypotheses

- **Q1 (KUKA, R10 again).** At point A, the floored monitor's median delay is ≤ 1.10 × frozen's for both KUKA detectors.
- **Q2 (ME-AD, R9 again).** At point A, the floored monitor's median delay is ≤ frozen's for ≥ 6 of 9 detectors.
- **Reported, no threshold:** delays against RATCHET-2's.

Both outcomes are reported. E28 does not change E26's decision about the physics detector. It decides only which reference the paper recommends for single-score monitoring.
