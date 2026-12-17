# E11 results: RATCHET vs frozen at matched false-alarm rates

Protocol: `notes/matched_fa_protocol.md`, committed (970ee14) before the runs. Sweep: `scripts/run_matched_fa.py` → `results/metrics/E11_sweep.csv` (1,430 runs). Evaluation: `scripts/e11_eval.py` → `E11_matched.csv`, `E11_curves.csv`.

Check: at c = 1 the sweep reproduces the E6S alarms exactly (ME-AD AE seed 0: 17.66 false alarms per 1000, delay 2).

## Point A: RATCHET made as quiet as frozen (frozen at c = 1)

Medians over 5 seeds; delay in cycles (ME-AD) or hours (KUKA).

| detector | frozen FA | RATCHET FA (c) | frozen delay | RATCHET delay |
|---|---|---|---|---|
| AE | 5.98 | 5.03 (2.5) | 1 | 2 |
| CANDI | 5.36 | 4.78 (2.0) | 2 | 2 |
| Isolation Forest | 1.04 | 1.00 (1.75) | 3 | 43 |
| M2N2 | 4.74 | 3.82 (2.5) | 1 | 19 |
| MOMENT | 0.21 | 0.42 (3.0, not matched) | 277 | 116 |
| MOMENT no RevIN | 0.42 | 0.42 (3.0) | 261 | 116 |
| MVT-Flow | 7.23 | 5.98 (2.5) | 16 | 25 |
| VAE | 5.90 | 5.28 (2.0) | 1 | 26 |
| W1-ACAS | 0.21 | 0.21 (3.0) | 147 | 27 |
| KUKA AE | 4.70 | 4.56 (1.15) | 19.7 h | 19.7 h |
| KUKA iForest | 5.27 | 4.84 (1.0) | 108.9 h | 128.8 h |

## Point B: frozen made as sensitive as RATCHET (RATCHET at c = 1)

Frozen reaches only 0.4-12 false alarms per 1000 even at its lowest threshold (c = 0.5), never RATCHET's level on ME-AD. Lowering frozen's threshold does not buy speed on the gradual detectors: MOMENT stays at 277/261 cycles (RATCHET 73), and W1-ACAS goes from 147 to 73 (RATCHET 27). Frozen is faster at point B for MVT-Flow (2 vs 19), Isolation Forest (29 vs 53) and both KUKA detectors (14.8 vs 19.7 h, 54 vs 124 h).

## Hypotheses

- **M1 (detection at matched rate): HOLDS.** RATCHET detects in 5/5 seeds for all 9 detectors.
- **M2 (delay at matched rate, ME-AD): DOES NOT HOLD.** RATCHET's delay is no larger than frozen's for 4 of 9 detectors (target 6). It is slower for Isolation Forest, M2N2, MVT-Flow and VAE, where the score jumps at the wear and frozen catches it in 1-16 cycles.
- **M3 (gradual-signal detectors): HOLDS.** RATCHET is 2.2-5.4x faster: 116 vs 277 and 116 vs 261 cycles (MOMENT, MOMENT without RevIN), and 27 vs 147 (W1-ACAS). For MOMENT, RATCHET's quietest grid point (c = 3) still has 0.42 against frozen's 0.21 false alarms per 1000, so that one cell is not exactly matched.
- **M4 (KUKA): DOES NOT HOLD.** AE is equal (19.7 h). Isolation Forest is 18% slower (128.8 vs 108.9 h; the limit was 10%).
- **M5 (mirror): HOLDS.** At RATCHET's operating point, frozen is not faster for 7 of 9 ME-AD detectors.

## Reading for the paper

- The earlier weakness is now a precise trade-off rather than an unexplained gap. When a detector's score **jumps** at the wear, any monitor catches it within a few cycles, and RATCHET's higher threshold costs 1-40 cycles at equal false alarms. When the score **creeps** upward, the case masking is about, RATCHET is 2-5x faster at equal false alarms. No threshold lets frozen match RATCHET there, because frozen's re-arming lifts its reference at each alarm (Proposition 5).
- Frozen's false-alarm rate barely responds to its threshold (point B), which is the same re-arming effect: after a false alarm it re-arms upward and goes quiet.
- The matched thresholds are chosen on the test stream, so this is an oracle comparison of operating curves, not a deployable setting.
- Disclose M2 and M4 as stated, with the jump/creep explanation.
