# E28 results: floored RATCHET-2 on detector scores (both hypotheses fail)

Protocol: `notes/floor_scores_protocol.md`, committed before the runs. Evaluation: `scripts/e28_eval.py` → `results/metrics/E28_matched.csv`.

Point A: median delay at false alarms ≤ frozen's.

| detector score | frozen | RATCHET-2 (E14) | floored (c = 2) |
|---|---|---|---|
| KUKA AE (h) | **19.7** | 69.0 | 69.0 |
| KUKA iForest (h) | 108.9 | **24.7** | 44.4 |
| ME-AD: floored or RATCHET-2 no slower than frozen | - | **6/9** | 5/9 |

ME-AD per detector (cycles), frozen / RATCHET-2 / floored:

- ae 1 / 2 / 2
- candi 2 / 2 / 2
- iforest 3 / 25 / 29
- m2n2 1 / 1 / 1
- moment 277 / **65** / 217
- moment_norevin 261 / **65** / 177
- mvtflow 16 / 27 / 26
- vae 1 / 1 / 2
- w1acas 147 / **0** / 27

## Verdicts

- **Q1 does not hold.** On KUKA AE the floor changes nothing (69 h against frozen's 19.7 h). On KUKA iForest it is slower than unfloored RATCHET-2 (44.4 vs 24.7 h), though still faster than frozen.
- **Q2 does not hold.** 5/9 against unfloored RATCHET-2's 6/9. On the three slow-score detectors (MOMENT, MOMENT without RevIN, W1-ACAS), where the one-way reference helped most, the floor gives back much of the gain.

## Reading

On detector scores, the sinking reference is not what slows the KUKA AE response, and it helps on slowly drifting scores. The paper therefore recommends the unfloored reference for score monitoring. Together with E26 and E27, the floor is a documented ablation: it suppresses harmless-return alarms and lowers some false alarms, and it costs speed elsewhere. The KUKA AE result (R10) stays an open weakness.
