# E32 results: 3-sigma reference floor with full re-arm

Protocol: `notes/shewhart_floor_protocol.md` (92918bd), committed before the runs. Runner: `runners/run_e32.sh` (110 voraus jobs plus the ME-AD and score sweeps, no tracebacks). Evaluation: `scripts/e32_eval.py` → `results/metrics/E32_matched_phys.csv`.

## Decision (by the fixed rule)

**D0 does not hold, so the 3-sigma floor is reported as an ablation.** RATCHET-2X keeps full re-arm without a floor. D1, D2, D4 and D5 hold.

| | hypothesis | result | verdict |
|---|---|---|---|
| D0 | floor idle on voraus: alarm series identical to E29 | 241/250 runs | **fails** |
| D1 | no masking | ramps 80/80, dip 40/40, excursion 40/40, local 60/60, f1 5/5, f2 5/5 | holds |
| D2 | f1 FA ≤ 15.5 (not held out) | **14.1** per 1000 (E29 20.7; frozen 3.99) | holds |
| D3 | f2 FA ≤ E29's (held out) | 6.0906, identical to E29: the floor never binds on f2 | holds against E29's value; the protocol's rounded limit (6.09) is exceeded by the rounding |
| D4 | delay at c = 1 ≤ 1.1 × E29 | f1 18, f2 70 (identical) | holds |
| D5 | matched FA: 5/5 and ≤ frozen (f2 held out) | **f1 28** vs frozen 69 (E29: 65); f2 194 vs frozen 224 (E29: 194) | holds |
| D6 | scores (reported) | ME-AD 4/9 no slower than frozen; KUKA AE 49.3 vs 19.7 h; MOMENT 149 (E29 65), W1-ACAS 42 (E29 0) | - |

## The 9 voraus runs where the floor bound (D0)

| run | change |
|---|---|
| E12_return, 7 streams | the harmless-return alarm moves by a few cycles; one stream has 1 alarm instead of 2 |
| E7R_dip2, stream 2, slope 0.0002 | detection 2 cycles later (353 vs 351) |
| E2LFR, stream 1, slope 0.002 | one late repeat alarm fewer (47 vs 48); detection unchanged |

In these streams, the 2-SD injected dip plus noise sometimes takes a column's slow EWMA below −3. This mostly happens on peer columns, which combine several joints. The protocol's expectation that the floor never binds on 2-SD dips was therefore wrong. The changes are small, but D0 required identity and the rule is applied as written.

## Reading

- **What the floor does on real data.**
  - f1: false alarms fall from 20.7 to 14.1 per 1000.
  - f1 at frozen's false-alarm rate: detection in 28 cycles, against 65 for RATCHET-2X and 69 for frozen.
  - f2: nothing changes, because its healthy level never falls 3 SD.
  - It costs nothing on the benchmarks beyond the 9 small changes above.
- **What it costs on detector scores.** On slowly drifting scores the floor gives back much of the one-way reference's gain (MOMENT 149 vs 65 cycles; W1-ACAS 42 vs 0), as E28's floor did. So it is not a choice for score monitoring.
- **The remaining false-alarm gap.** On ME-AD f1, RATCHET-2X raises 20.7 false alarms per 1000 against frozen's 3.99; the floored ablation raises 14.1. This gap comes from large harmless level drops followed by partial returns (Proposition 4). It cannot be removed from one signal alone without a covariate that explains the drop. The paper states this, and offers the 3-sigma floor as an operator option, with the trade-off measured here.
- **Not adopted after the fact.** Adopting the floor now would change the decision rule after seeing the result. If the paper ever does so, it must say so explicitly.
