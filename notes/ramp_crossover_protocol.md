# E30 protocol: plain ramps, where RATCHET-2X is faster and where it is not (fresh streams)

Fixed on 15 Dec 2026, before any E30 run. This file is committed first.

## Why

The scorecard lists "slower than frozen on plain ramps": over all 80 E16 ramp runs, the median delay is 190 for RATCHET-2X against 175 for frozen. That median pools four slopes and two conditions. Broken down by cell, the E16 medians (10 streams) are:

| condition | slope | frozen | RATCHET-2X |
|---|---|---|---|
| no tasks | 0.0001 | 569.5 | 413.5 |
| no tasks | 0.0002 | 283.5 | 234.5 |
| no tasks | 0.0005 | 125.0 | 123.5 |
| no tasks | 0.002 | 44.0 | 46.5 |
| tasks | 0.0001 | 537.0 | 543.5 |
| tasks | 0.0002 | 306.0 | 316.5 |
| tasks | 0.0005 | 165.0 | 171.5 |
| tasks | 0.002 | 52.0 | 54.0 |

The pattern was read off these numbers. E30 tests it on **new, independent streams** (stream seeds 10-29, never used before), so the test is confirmatory. The pattern is:

- without task changes, faster on slow wear;
- about equal on fast wear;
- with task changes, a few percent slower.

## Runs

- **Streams.** `run_owa_voraus.py`, E2LFR settings (`--horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001`, both conditions), stream seeds 10-29, with `--seeds k --stream-seed k`.
- **Monitors:**
  - frozen (no augment), output `E30_frozen/seed<k>`;
  - RATCHET-2X (`ratchet2 --augment`), output `E30_X/seed<k>`;
  - RATCHET-2X with full re-arm (`--r2-rearm all`, E29), output `E30_Xra/seed<k>`. Reported, and used in the hypotheses only if E29 adopts it.
- **Runner.** `runners/run_e30.sh`. **Evaluation.** `scripts/e30_eval.py`.
- **Pairing.** Runs are paired by (stream seed, condition, slope). A missed run counts as an infinite delay.

## Hypotheses (for RATCHET-2X; repeated for the full re-arm variant if E29 adopts it)

- **C1 (no masking).** All 160 wear runs are detected.
- **C2 (no tasks, slow wear).** At slopes 0.0002 and 0.0001 (40 paired runs), RATCHET-2X's delay is below frozen's: paired one-sided Wilcoxon p < 0.05, and the median is lower.
- **C3 (with tasks, small cost).** At every slope, RATCHET-2X's median delay is ≤ 1.1 × frozen's.
- **C4 (crossover with slope, no tasks).** The median paired ratio RATCHET-2X/frozen at slope 0.0001 is below the one at slope 0.002.

## How the result is used

- If C1-C3 hold, the paper replaces "slower than frozen on plain ramps" with the scoped statement: faster on slow wear without task changes, within 10% with task changes. The per-cell table and the pooled medians are both reported.
- If C3 fails, the weakness stays in the paper with its measured size.
- If C2 fails, the claim of an advantage on plain ramps is dropped.

Every outcome is reported.
