# E8S results: an injected excursion in real ME-AD detector scores, before the real wear

Protocol: `notes/e8s_protocol.md`, commit 5fa7aca (14 Dec 2026, 06:42), before the runs.
Evaluation: `python scripts/e8s_eval.py`. 9 detectors x 5 seeds x {RATCHET, frozen} x X in {3, 6};
180 jobs, no errors.

## Outcomes

| | prediction | outcome |
|---|---|---|
| V1 | RATCHET misses the real wear in 0 seeds, all detectors, both X | **holds** (0/90) |
| V2 | at X = 6, frozen slower than at X = 0 for >= 5/9; RATCHET unchanged for >= 7/9 | **does not hold**: frozen slower for only 1/9 (iforest: 3 -> 32 cycles); RATCHET unchanged for 8/9 |
| V3 | at X = 6, RATCHET faster than frozen for >= 6/9 | **does not hold**: 4/9 |

## Median delay to the real wear (cycles)

| detector | frozen X=0 | X=3 | X=6 | RATCHET X=0 | X=3 | X=6 |
|---|---|---|---|---|---|---|
| AE | 1 | 1 | 1 | 2 | 2 | 2 |
| VAE | 1 | 1 | 1 | 2 | 2 | 2 |
| M2N2 | 1 | 1 | 1 | 1 | 1 | 1 |
| CANDI | 2 | 2 | 2 | 2 | 2 | 2 |
| MVT-Flow | 16 | 16 | 16 | 19 | 19 | 19 |
| Isolation Forest | 3 | 17 | 32 | 53 | 17 | 17 |
| MOMENT | **277** | 277 | 277 | **73** | 73 | 73 |
| MOMENT no RevIN | **261** | 261 | 261 | **73** | 73 | 73 |
| W1-ACAS | **147** | 147 | 147 | **27** | 27 | 27 |

No monitor missed a seed in any setting.

## Why the prediction failed (diagnosis after the results)

1. **The frozen reference was already desensitised before the injected excursion.**
   - The real healthy excursion around row 7630 had already made frozen re-arm upward, raising its
     baseline.
   - The injected bump at row 10000 is not much higher, so frozen barely alarmed on it: its
     false-alarm rate rose only from 5.98 to 6.11 per 1000 for AE.
   - Its delay could therefore not grow further.
   - This is visible in the X = 0 column: for MOMENT, MOMENT without RevIN and W1-ACAS, frozen
     already needs 147-277 cycles, while RATCHET needs 27-73.
2. **For AE, VAE, M2N2 and CANDI the real wear is a large jump in the score.**
   - Every monitor detects it within 1-2 cycles, so no excursion can delay it.
   - V3 counts these ties as failures. Excluding ties, RATCHET is faster in 4 of 6 detectors (the
     exception is MVT-Flow, 19 vs 16).
3. **Isolation Forest is the one detector where the injected excursion acted as in E8.**
   - Frozen's delay grew from 3 to 17 to 32 cycles.
   - RATCHET's dropped from 53 to 17 cycles.

## Reading

- **On real scores, RATCHET's sensitivity to the real wear never got worse after an excursion.** It
  stayed within tolerance for 8/9 detectors, missed 0 seeds and, for iforest, improved.
- **The controlled E8 effect (frozen 3.6x slower) needs wear that rises slowly relative to the
  excursion.** In ME-AD, the strong detectors see the wear as an abrupt jump, so the effect shows
  only where the detector's score rises gradually: MOMENT, W1-ACAS and iforest.
- **For the paper:** report V2 and V3 as failed predictions. The supported real-data statement is
  narrower: RATCHET is 3.6-5.4x faster than frozen for the three detectors whose score rises
  gradually (MOMENT, MOMENT without RevIN, W1-ACAS), and it never loses a detection.
