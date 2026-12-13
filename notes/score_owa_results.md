# E6S results: RATCHET on any frozen detector's anomaly score

Protocol: `notes/score_owa_protocol.md` (commit 85bbf15, before the full run). Run on 14 Dec 2026,
CPU, 275 jobs, 0 failures. Evaluation: `python scripts/score_owa_eval.py` ->
`results/metrics/E6S_{e1f1,kuka}_per_run.csv`. "Own threshold" = the detector's own fixed alarm
threshold (99th percentile of its calibration scores), on the same cycles.

## Hypotheses

| | hypothesis | outcome |
|---|---|---|
| H1 | RATCHET on the score has fewer ME-AD false alarms than the own threshold for >= 7/9 detectors | **supported: 8/9** (the 9th, W1-ACAS, has 0 false alarms because it never alarms, and misses the wear) |
| H2 | RATCHET misses the ME-AD wear in no more seeds than the own threshold, for every detector | **supported: 9/9**, and it rescues 3 detectors that missed in 5/5 seeds |
| H3 | RATCHET's slow-phase alarm rate is >= the symmetric reference's for every detector | **not supported**: 5/9; the slow-phase rates are small for every system (<= 0.04) and the differences are small |
| H4 | KUKA: RATCHET detects the leak 5/5 with fewer false alarms than the own threshold (AE, iforest) | **supported** |

## ME-AD family 1 (9 detectors, 5 seeds each): own threshold vs RATCHET on the same score

| detector | FA / 1000, own threshold | FA / 1000, RATCHET | seeds missing the wear, own -> RATCHET | median delay (cycles), RATCHET |
|---|---|---|---|---|
| AE | 76.9 | 19.2 | 0 -> 0 | 2 |
| VAE | 79.5 | 16.3 | 0 -> 0 | 2 |
| Isolation Forest | 55.4 | 3.8 | 0 -> 0 | 53 |
| MVT-Flow | 92.5 | 22.6 | 0 -> 0 | 19 |
| M2N2 (frozen) | 144.9 | 17.7 | 0 -> 0 | 1 |
| CANDI (static) | 624.1 | 12.1 | 0 -> 0 | 2 |
| W1-ACAS (static) | 0.0 | 5.6 | **5 -> 0** | 27 |
| MOMENT | 21.2 | 4.6 | **5 -> 0** | 73 |
| MOMENT, no RevIN | 20.6 | 4.6 | **5 -> 0** | 73 |

Adding RATCHET to a frozen detector cuts false alarms 4-51x (3.6x for MOMENT) on 8 detectors and
never loses a detection. It turns the three detectors that never caught the wear with their own
threshold (W1-ACAS, MOMENT, MOMENT without RevIN) into 5/5 detection.

## KUKA lubricant leak (AE and Isolation Forest, 5 seeds; calibration cycles excluded)

| detector | FA / 1000, own threshold | FA / 1000, RATCHET | leak detected (seeds) | mean delay (h), RATCHET |
|---|---|---|---|---|
| AE | 59.5 | 5.4 | 5/5 | 55.4 |
| Isolation Forest | 62.5 | 5.7 | 5/5 | 153.8 |

The own thresholds "detect" at 0 h only because they alarm on about 6% of all healthy cycles.

## Ablation on scores: which part of RATCHET matters?

The same monitor with a **frozen** reference, also on the score, gave:

| | AE | VAE | iforest | MVT-Flow | M2N2 | CANDI | W1-ACAS | MOMENT | MOMENT no RevIN |
|---|---|---|---|---|---|---|---|---|---|
| FA/1000 frozen ref | 6.0 | 5.9 | 1.0 | 7.2 | 4.7 | 5.4 | 0.2 | 0.2 | 0.4 |
| FA/1000 RATCHET | 19.2 | 16.3 | 3.8 | 22.6 | 17.7 | 12.1 | 5.6 | 4.6 | 4.6 |
| seeds missing, frozen ref | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

On KUKA scores the frozen reference was also slightly better: 4.7 vs 5.4 FA/1000 (AE) and 5.3 vs
5.7 (iforest), and faster: 29.6 vs 55.4 h and 85.2 vs 153.8 h.

**Honest reading:** on detector scores, most of the gain comes from the monitoring layer RATCHET
shares with its frozen-reference variant: per-task standardisation, smoothing, and the
familywise bootstrap threshold. The one-way reference adds no benefit there and costs some false
alarms, because its threshold must also cover healthy drawups. These score streams contain no
large benign downward shifts for the one-way update to absorb. Where those exist (physics
indicators under condition changes; theory, Prop. 4; the KUKA temperature step), the one-way
reference is what keeps a non-adaptive monitor usable without masking. In all cases RATCHET never
masks (0 misses everywhere), whereas the detectors' own self-updating versions do.

**Follow-up (14 Dec, `notes/ratchet_s_results.md`).** A slower-reference variant (RATCHET-S) narrows this
gap but does not close it. The experiment with a harmless dip followed by wear (E7) shows where a
one-way reference wins: up to 2.2x faster than frozen, with the symmetric reference missing the wear.

For the paper:
- Claim "the RATCHET layer turns any frozen detector into a low-false-alarm, non-masking monitor",
  with this table.
- Report the frozen-reference ablation openly.
- Do not claim that the one-way reference beats a frozen reference on scores.
