# E31 results: matched false alarms at every operating point (detector scores)

Protocol: `notes/operating_curve_protocol.md` (8dd4dfa), committed before the analysis. Script: `scripts/e31_eval.py` → `results/metrics/E31_curve.csv`. A point counts as a loss if any seed is unmatched, which is the strict reading of the protocol.

## Verdict

**O1 does not hold.** On ME-AD, RATCHET-2 with full re-arm is no slower than frozen at ≥ 50% of frozen's 13 operating points on only 1 of 9 detector scores.

Share of frozen's operating points where RATCHET-2 is no slower at equal FA:

| score | RATCHET-2 (E14) | full re-arm (E29) |
|---|---|---|
| ME-AD ae | 0.38 | 0.38 |
| ME-AD candi | 0.23 | **0.62** |
| ME-AD iforest | 0.38 | 0.46 |
| ME-AD m2n2 | 0.54 | 0.23 |
| ME-AD moment | 0.00 | 0.00 |
| ME-AD moment_norevin | 0.00 | 0.00 |
| ME-AD mvtflow | 0.00 | 0.00 |
| ME-AD vae | 0.15 | 0.23 |
| ME-AD w1acas | 0.08 | 0.08 |
| KUKA ae (descriptive) | 0.69 | **0.77** |
| KUKA iforest (descriptive) | 0.62 | **0.62** |

## Reading

- **Abrupt ME-AD scores (ae, vae, m2n2, candi).** Every monitor catches the real wear within 1-3 cycles, so the comparison is decided by single cycles. Frozen's lower false-alarm count lets it keep a lower threshold, and it usually wins by 1 cycle.
- **Gradual ME-AD scores (MOMENT, W1-ACAS).** Frozen's own false-alarm rate is very low (0.2-0.4 per 1000). RATCHET-2 cannot get that low within the 3x threshold grid, so by the strict rule every point is a loss.
  - At the closest point it reaches, it is far faster: MOMENT 65 vs 277 cycles, W1-ACAS 0 vs 147 (E14, E29).
  - This is the same separate-event false-alarm excess as on ME-AD physics (E29).
- **KUKA (seen before the protocol, descriptive only).** On the AE score, RATCHET-2 with full re-arm is no slower than frozen at 10 of 13 operating points. Point A (c = 1), where R10 is judged, is one of the 3 exceptions.
  - The KUKA delays move in 4.93 h sampling steps, and frozen's own delay is not monotone in its threshold.
  - **R10 still counts as failed**, as the protocol requires. The paper shows the full curve next to it.

## For the paper

- On detector scores, RATCHET-2 is a layer that prevents masking (E6S/E14: every wear case detected, 4-51x fewer false alarms than the detectors' own thresholds).
- At equal false alarms it is usually not faster than frozen on abrupt scores. On gradual scores it is much faster, at a false-alarm rate frozen does not exceed.
- This is reported as a scope limit. The detector's strength is gradual wear, which is where masking happens.
