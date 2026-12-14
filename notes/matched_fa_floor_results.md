# E27 results: floored RATCHET-2X at matched false alarms (real ME-AD)

Protocol: `notes/matched_fa_floor_protocol.md`, committed before the runs. Evaluation: `scripts/e27_eval.py` → `results/metrics/E27_matched.csv`. Matched in 10/10 seeds; detected 10/10.

| family | frozen (c = 1) | RATCHET-2X at point A (E17) | RATCHET-2XF at point A | verdict |
|---|---|---|---|---|
| f1 | 69 | 65 | **52** | M1 **holds** |
| f2 | 224 | **194** | 240 | M2 **does not hold** |

Median delays in cycles, at false alarms ≤ frozen's, per seed.

## Reading

- **On f1, the floor is the best of the three at equal false alarms**, 25% faster than frozen.
- **On f2 it is 7% slower than frozen and 24% slower than RATCHET-2X.** The floor's gains are not uniform across real streams. This confirms E26's decision: RATCHET-2X stays the main detector, and RATCHET-2XF is an ablation with a documented trade-off (fewer false alarms and immunity to harmless returns, against a slower response after an excursion and on f2).
- **Across E17 and E27, RATCHET-2X is the only monitor that is never slower than frozen** at matched false alarms on either real ME-AD family.
