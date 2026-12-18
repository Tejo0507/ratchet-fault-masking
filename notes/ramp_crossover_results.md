# E30 results: plain ramps on 20 fresh streams (seeds 10-29)

Protocol: `notes/ramp_crossover_protocol.md` (9f32ccb), committed before the runs. Runner: `runners/run_e30.sh` (60 jobs, no tracebacks). Evaluation: `scripts/e30_eval.py` → `results/metrics/E30_cells.csv`.

E29 adopted full re-arm, so the hypotheses apply to it as well. Its delays are identical to RATCHET-2X's on every run here: no pre-onset alarms occur, so by A0 nothing differs.

## Verdicts

| | hypothesis | result | verdict |
|---|---|---|---|
| C1 | no masking | 160/160 (frozen 160/160) | holds |
| C2 | no tasks, slow wear: faster than frozen | median 324.5 vs 393.5 cycles; paired one-sided Wilcoxon p = 1.8e-8 | **holds** |
| C3 | tasks: every median ≤ 1.1 × frozen | ratios of medians 1.13, 1.03, 1.03, 1.04 (slowest slope first) | **does not hold** (slowest slope) |
| C4 | crossover with slope | paired ratio 0.73 at slope 0.0001 vs 1.04 at 0.002 | **holds** |

## Per cell (median delay in cycles; median paired ratio RATCHET-2X / frozen)

| condition | slope | frozen | RATCHET-2X | paired ratio |
|---|---|---|---|---|
| no tasks | 0.0001 | 564.5 | **426.0** | 0.73 |
| no tasks | 0.0002 | 281.0 | **250.5** | 0.89 |
| no tasks | 0.0005 | 131.5 | 125.0 | 0.98 |
| no tasks | 0.002 | 42.0 | 44.0 | 1.04 |
| tasks | 0.0001 | 467.5 | 527.5 | 1.01 |
| tasks | 0.0002 | 302.5 | 311.5 | 1.02 |
| tasks | 0.0005 | 150.5 | 155.0 | 1.02 |
| tasks | 0.002 | 51.0 | 53.0 | 1.02 |

Pooled over all 160 runs: 178.5 vs frozen 172.5. Over E16's 80 runs it was 190 vs 175.

## Reading

- **E16's pattern replicates on independent streams.** Without task changes, RATCHET-2X is faster than frozen on slow wear, by 11-27%, and the advantage grows as the wear gets slower (C4). On fast wear the two are within 4%.
- **With task changes, RATCHET-2X is slightly slower at every slope.**
  - The typical paired run is 1-2% slower.
  - At the slowest slope the median delay is 13% higher. This is because the delay distribution spreads out there, which a paired median does not reflect.
  - C3 fails by the protocol's measure, the ratio of medians.
- **For the paper,** replace "slower than frozen on plain ramps" with: "On plain ramps without task changes, RATCHET-2X is faster than frozen on slow wear (11-27%, p = 2e-8, 20 fresh streams). With task changes it is 1-2% slower per run, and up to 13% slower in median at the slowest slope." The full table goes in the paper.
