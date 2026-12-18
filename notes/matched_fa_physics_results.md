# E17 results: matched false alarms on real ME-AD physics

Protocol: `notes/matched_fa_physics_protocol.md` (50c9b40), fixed before the runs. Evaluation: `scripts/e17_eval.py` → `results/metrics/E17_matched.csv`. All runs completed without error.

Point A: frozen at its own threshold against each monitor at its smallest threshold scale c whose false-alarm rate per 1000 label-0 cycles is at most frozen's, matched per seed. Every seed matched (5/5) for every monitor.

| stream | frozen: FA / delay | RATCHET-2 at frozen's FA: FA / delay | **RATCHET-2X at frozen's FA**: FA / delay |
|---|---|---|---|
| ME-AD f1 | 3.74-4.15 / **69** | 3.53 / 69 (c = 1.5) | 1.87-3.74 / **65** (c = 2.0-2.5) |
| ME-AD f2 | 0.52-1.56 / **224** | 0.26-1.04 / 210 (c = 1.3-1.75) | 0.52-1.56 / **194** (c = 1.3-1.75) |

All monitors detect 5/5 at point A.

- **S1 holds.** On f1, RATCHET-2X's median delay is 65 against frozen's 69, with equal or fewer false alarms.
- **S2 holds.** On f2, it is 194 against 224, 13% faster at equal or fewer false alarms.
- **RATCHET-2 (reported):** 69 vs 69 on f1, 210 vs 224 on f2.

## Reading, stated honestly

- At matched false alarms RATCHET-2X is **never slower** than frozen and is faster on both real gearbox streams, but **modestly**: 6% faster on f1 and 13% on f2.
- The large unmatched gains (f1: 18 vs 69; f2: 70 vs 224) are mostly bought with a higher false-alarm rate at the default calibration. The paper must present them together with their false-alarm rates, or use the matched numbers.
- RATCHET's main advantage over a frozen reference was never raw speed on a clean end-stage fault. It is that frozen breaks when a harmless change precedes wear: after an excursion, wear takes 394.5 cycles to detect against RATCHET-2X's 173.5 (E16). Self-updating references, for their part, miss slow wear entirely (E1-E8). This sweep shows that RATCHET-2X pays nothing for that robustness at equal false alarms on real data.
