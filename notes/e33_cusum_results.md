# E33 results: CUSUM against RATCHET-2X on the fresh E30 streams

Protocol: notes/e33_cusum_protocol.md (committed in 599301c before any run). Runs: `E33_cusum/seed10-29`, 698 s on the CPU. Evaluation: `python scripts/e33_eval.py`, metrics in `results/metrics/E33_cells.csv`. RATCHET-2X is the full re-arm version (`E30_Xra`); the frozen reference (`E30_frozen`) is shown for context.

## Median delay in cycles (20 paired streams per cell)

| condition | slope | CUSUM | RATCHET-2X | frozen | median paired ratio RATCHET-2X/CUSUM |
|---|---|---|---|---|---|
| no tasks | 0.0001 | 417 | 426 | 564.5 | 0.999 |
| no tasks | 0.0002 | 245 | 250.5 | 281 | 1.015 |
| no tasks | 0.0005 | 125 | 125 | 131.5 | 1.008 |
| no tasks | 0.002 | 47 | 44 | 42 | 0.950 |
| tasks | 0.0001 | 679 | 527.5 | 467.5 | 0.788 |
| tasks | 0.0002 | 460 | 311.5 | 302.5 | 0.666 |
| tasks | 0.0005 | 293 | 155 | 150.5 | 0.551 |
| tasks | 0.002 | 113 | 53 | 51 | 0.465 |

Pooled medians over all 160 runs: RATCHET-2X 178.5, CUSUM 270.5, frozen 172.5.

## Hypotheses

- **K1 (no masking): HOLDS.** CUSUM detected 160 of 160 runs.
- **K2 (with task changes): HOLDS.** RATCHET-2X was faster over the 80 paired runs (one-sided Wilcoxon p = 3.9e-15) and its median was lower at every slope.
- **K3 (no task changes, slow wear): HOLDS.** At slopes 0.0002 and 0.0001, 324.5 against 318.5 cycles, ratio 1.019 (limit 1.1).
- **K4 (no task changes, all slopes): HOLDS.** Median paired ratio 1.000.

## Reading for the paper

The advantage of CUSUM over single-scale RATCHET on stable slow ramps (E2LFR) disappears for RATCHET-2X: on the same streams the two are equal without task changes, and RATCHET-2X is 1.3 to 2.1 times faster with task changes. On KUKA, CUSUM raised 17.8 false alarms per 1000 against 1.93 for single-scale RATCHET (E4); E33 does not change that comparison.
