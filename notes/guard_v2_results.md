# guard_v2 results (12 Dec 2026)

Design and frozen hyperparameters: `notes/guard_v2_design.md`, written before the ME-AD fault-phase run. All numbers come from real runs: mean ± 95% t-interval over seeds 0-4, on CPU.
- **Baselines.** Taken from the existing per-run files: `E1f1_mid`, `E1_mid` and `E2_ramp`.
- **guard_v2 results.** `results/csv/E1_guardv2/{f1,all16}_mid/` and `results/csv/E2_guardv2/`; metrics in `results/metrics/E1_guardv2/` and `E2_guardv2_per_run.csv`.
- **Regenerate.** `scripts/report_guard_v2.py metrics|report`.
- **Figure.** `notes/guard_v2_results.png` (300 dpi).

## Plain-English verdict
guard_v2 does **not** meet the goal on ME-AD family 1.
- **Family 1 (f1, AE).**
  - Mean delay is 53 ± 93, against 36 ± 26 for guard. Per seed it is 3, 30, 34, 185 and 13, so it is faster than guard in 4 of 5 seeds, but one seed is very late.
  - False alarms are 3.2 ± 5.4 against 2.7 ± 0.8. One seed has 10.6/1000.
  - AUROC is 0.80 against 0.78 for guard, so it is only partly recovered. Frozen and finetune_recal have 0.85.
  - finetune_recal stays the best trade-off on f1: delay 1, FA 10, AUROC 0.85.
- **16-op stream.**
  - For AE and VAE, guard_v2 is much faster than guard: 47 vs 346 (AE) and 82 vs 388 (VAE). It also has a higher AUROC: 0.75 vs 0.58 and 0.73 vs 0.58. These are the best delays and AUROCs among the low-FA methods.
  - The cost is more false alarms: 6.6 / 5.6 per 1000 against 0.6-0.8 for guard. They are driven by single seeds (AE seed 1: 24/1000; VAE seed 2: 15/1000).
  - With Isolation Forest guard_v2 fails: 38/1000 false alarms and AUROC 0.51.
- **voraus-AD (tuning data).**
  - Zero false alarms everywhere.
  - Faster than guard on the slowest ramps (AE tasks s=0.001: 93 vs 126), but slower on fast ramps (20 vs 9).
  - Lower AUROC than guard (0.92 vs 0.96).
- **The theory did not hold on real data.** The e-detector's nominal guarantee is at most 1000/c = 0.01 false alarms per 1000 cycles under exchangeability. Real healthy ME-AD scores are not exchangeable: they drift and are autocorrelated. In round 1, every trend-bet setting at c ≤ 1e3 gave 6-55 false alarms/1000 on the healthy ME-AD segment. So the "principled false-alarm guarantee" is not supported on this data.

## Table 1: ME-AD family 1 (f1, AE, dataset_mid labels)
| strategy | delay | missed | FA/1000 ref | AUROC | AUPRC | alarm slow |
|---|---|---|---|---|---|---|
| frozen | 1 ± 1 | 0/5 | 76.9 ± 24.3 | 0.85 ± 0.04 | 0.56 ± 0.08 | 0.137 ± 0.029 |
| finetune_recal | 1 ± 1 | 0/5 | 10.2 ± 1.6 | 0.85 ± 0.02 | 0.62 ± 0.01 | 0.013 ± 0.002 |
| conformal_adaptive | 32 ± 84 | 0/5 | 11.6 ± 0.6 | 0.85 ± 0.04 | 0.56 ± 0.08 | 0.011 ± 0.001 |
| guard | 36 ± 26 | 0/5 | 2.7 ± 0.8 | 0.78 ± 0.09 | 0.22 ± 0.15 | 0.004 ± 0.002 |
| **guard_v2** | 53 ± 93 | 0/5 | 3.2 ± 5.4 | 0.80 ± 0.10 | 0.40 ± 0.24 | 0.008 ± 0.017 |

guard_v2 per seed (delay / FA / AUROC): 3 / 2.5 / 0.83; 30 / 10.6 / 0.66; 34 / 0.0 / 0.84; 185 / 0.2 / 0.85; 13 / 2.9 / 0.79.

## Table 2: ME-AD 16-op stream (all16, dataset_mid, pooled metrics)
| det | strategy | delay | missed | FA/1000 ref | AUROC | AUPRC |
|---|---|---|---|---|---|---|
| ae | frozen | 80 ± 7 | 0/5 | 49.1 ± 7.2 | 0.66 ± 0.01 | 0.14 ± 0.01 |
| ae | finetune_recal | 300 ± 174 | 0/5 | 8.8 ± 3.3 | 0.62 ± 0.01 | 0.12 ± 0.00 |
| ae | conformal_adaptive | 101 ± 3 | 0/5 | 14.0 ± 0.9 | 0.66 ± 0.01 | 0.14 ± 0.01 |
| ae | guard | 346 ± 120 | 0/5 | 0.8 ± 0.4 | 0.58 ± 0.03 | 0.10 ± 0.02 |
| ae | **guard_v2** | 47 ± 29 | 0/5 | 6.6 ± 12.4 | 0.75 ± 0.18 | 0.34 ± 0.24 |
| vae | frozen | 53 ± 27 | 0/5 | 57.5 ± 10.4 | 0.63 ± 0.01 | 0.12 ± 0.01 |
| vae | finetune_recal | 399 ± 0 | 0/5 | 8.9 ± 1.5 | 0.58 ± 0.02 | 0.11 ± 0.01 |
| vae | conformal_adaptive | 143 ± 76 | 0/5 | 13.7 ± 1.7 | 0.63 ± 0.01 | 0.12 ± 0.01 |
| vae | guard | 388 ± 140 | 0/5 | 0.6 ± 0.4 | 0.58 ± 0.04 | 0.12 ± 0.03 |
| vae | **guard_v2** | 82 ± 105 | 0/5 | 5.6 ± 7.4 | 0.73 ± 0.13 | 0.31 ± 0.30 |
| iforest | frozen | 124 ± 25 | 0/5 | 23.8 ± 7.0 | 0.73 ± 0.02 | 0.14 ± 0.01 |
| iforest | finetune_recal | 118 ± 12 | 0/5 | 12.9 ± 1.1 | 0.53 ± 0.00 | 0.10 ± 0.00 |
| iforest | conformal_adaptive | 102 ± 0 | 0/5 | 11.4 ± 0.9 | 0.73 ± 0.02 | 0.14 ± 0.01 |
| iforest | guard | 52 ± 14 | 0/5 | 4.4 ± 0.9 | 0.51 ± 0.02 | 0.09 ± 0.02 |
| iforest | **guard_v2** | 19 ± 13 | 0/5 | 38.2 ± 1.1 | 0.51 ± 0.01 | 0.09 ± 0.00 |

The caveats of `notes/e1_results.md` on pooled all16 metrics (campaign-B noise, pooled thresholds) apply here too.

## Table 3: voraus-AD E2, AE, delay / missed per ramp slope (this is the tuning data, so it is not a fair test)
| condition | strategy | s=0.02 | s=0.01 | s=0.005 | s=0.002 | s=0.001 | FA/1000 | AUROC |
|---|---|---|---|---|---|---|---|---|
| tasks | frozen | 7 ± 1 / 0 | 16 ± 0 / 0 | 22 ± 8 / 0 | 40 ± 0 / 0 | 40 ± 0 / 0 | 667 | 0.736 ± 0.008 |
| tasks | finetune_recal | 7 ± 0 / 0 | 15 ± 0 / 0 | 18 ± 2 / 0 | 23 ± 12 / 0 | 32 ± 14 / 0 | 667 | 0.586 ± 0.011 |
| tasks | conformal_adaptive | 34 ± 2 / 0 | 40 ± 0 / 0 | 40 ± 0 / 0 | 41 ± 1 / 0 | 42 ± 1 / 0 | 37 | 0.736 ± 0.008 |
| tasks | guard | 9 ± 0 / 0 | 16 ± 0 / 0 | 24 ± 1 / 0 | 59 ± 4 / 0 | 126 ± 9 / 0 | 0 | 0.962 ± 0.005 |
| tasks | **guard_v2** | 20 ± 1 / 0 | 24 ± 2 / 0 | 32 ± 2 / 0 | 51 ± 3 / 0 | 93 ± 7 / 0 | 0 | 0.922 ± 0.012 |
| notask | frozen | 7 ± 1 / 0 | 16 ± 0 / 0 | 22 ± 8 / 0 | 73 ± 2 / 0 | 138 ± 22 / 0 | 12 | 0.923 ± 0.008 |
| notask | finetune_recal | 8 ± 1 / 0 | 16 ± 1 / 0 | 19 ± 0 / 0 | 56 ± 79 / 2 | – / 5 | 10 | 0.856 ± 0.008 |
| notask | conformal_adaptive | 8 ± 1 / 0 | 16 ± 0 / 0 | 31 ± 8 / 0 | 73 ± 2 / 0 | 119 ± 12 / 0 | 17 | 0.923 ± 0.008 |
| notask | guard | 11 ± 1 / 0 | 18 ± 1 / 0 | 25 ± 1 / 0 | 54 ± 5 / 0 | 93 ± 8 / 0 | 0 | 0.938 ± 0.006 |
| notask | **guard_v2** | 20 ± 1 / 0 | 24 ± 2 / 0 | 32 ± 2 / 0 | 52 ± 3 / 0 | 88 ± 7 / 0 | 0 | 0.870 ± 0.020 |

FA and AUROC are means over slopes. The Isolation Forest tables are printed by `report_guard_v2.py report`. On the `tasks` stream with Isolation Forest, guard_v2 has 0 false alarms and delays of 15 / 18 / 22 / 33 / 69, against 7 / 10 / 15 / 22 / 125 for guard.

## Interpretation and caveats
- **What helped.** Pooling evidence across tasks is what makes guard_v2 fast on the interleaved 16-op stream: one decision from all ops instead of 16 separate CUSUM/MK tests. It is the main positive finding, and it fits the voraus gain on slow ramps.
- **What did not help.**
  - The conformal/e-value threshold c does not control false alarms on real data. It had to be raised to 1e5 to bring the healthy ME-AD rate down to about 2-3/1000. The variance across seeds is large: one seed per detector has 10-24/1000.
  - The fixed 20-cycle bag caps the evidence per cycle at p ≥ 1/21, so sharp end-stage faults are not caught faster than gradual ones. That explains the slow fast-ramp delays on voraus.
- **Isolation Forest.** guard_v2 is unusable with Isolation Forest on all16 (38 FA/1000, AUROC 0.5). A likely cause, not verified: the iforest anchors are refits on only 10 cycles, so their scores are noisy and non-stationary, and the rank test fires on that noise.
- **Honest status.** guard_v2 is an interesting variant for AE/VAE on multi-task streams. It does not replace guard as a uniformly better method, and the f1 goal (lower delay, AUROC ≈ 0.85, FA ≈ 3) is not met.
