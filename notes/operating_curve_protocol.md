# E31 protocol: matched false alarms at every operating point (detector scores)

Fixed on 15 Dec 2026, before the analysis was run. No new detector runs: E31 re-reads the existing threshold sweeps (E11 frozen, E29 RATCHET-2 with full re-arm), which so far were evaluated only at frozen's own threshold (c = 1, "point A").

## Why

R10 (KUKA AE at point A) has failed in E14, E28 and E29. While diagnosing it (15 Dec), the KUKA sweeps (frozen, RATCHET-2, full re-arm, every c) were printed and read. They show two things:

- KUKA is sampled every 4.93 h, so every delay is a whole number of samples.
- Frozen's own delay is not monotone in its threshold (c = 1: 19.7 h; c = 1.5: 49.3 h; c = 2: 24.7 h), because the leak appears in the AE score as one spike.

Point A therefore compares the two operating curves at a single point of a curve that is itself erratic. The full view compares the monitors at each of frozen's operating points.

**Disclosure.** The KUKA curves were seen before this protocol, so KUKA results are descriptive (K) and carry no hypothesis. The ME-AD detector sweeps have not been looked at in this view, so the ME-AD test (O1) is the hypothesis.

## Method

- **Pairs.** For each frozen scale c_f in E11's grid (0.5 … 3.0), per detector and seed, the target is frozen's FA at c_f. RATCHET-2 with full re-arm (mode `ratchet2_ra`, E29) is taken at its smallest c whose FA ≤ that target. This is E11's rule, applied at every c_f.
- **No match.** If no c matches, that operating point is marked unmatched and counts as RATCHET slower.
- **Delays.** A missed detection counts as an infinite delay.
- **Win.** At each c_f, a win is RATCHET's median delay over seeds ≤ frozen's median delay at c_f.
- **Share.** For each detector, the share of the 13 operating points that are wins.
- **Script.** `scripts/e31_eval.py`, output `results/metrics/E31_curve.csv`.

## Hypothesis and reported items

- **O1 (ME-AD, 9 detector scores).** RATCHET-2 with full re-arm wins at ≥ 50% of frozen's operating points on at least 6 of the 9 detectors.
- **K (KUKA AE and iForest, descriptive).** The win share and the per-point table are reported. No verdict is drawn.
- **Also reported.** The same shares for E14's RATCHET-2 (default re-arm).

## How the result is used

- R10 stays reported as failed at point A, whatever E31 shows.
- E31 adds the full-curve view for every score detector, so a reader can see whether point A is typical of the curve.
- If O1 fails, the paper states that on abrupt detector scores RATCHET-2 is usually slower than frozen at equal false alarms.
