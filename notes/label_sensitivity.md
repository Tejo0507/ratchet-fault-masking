# Wear-label sensitivity on ME-AD family 1 (reference / slow-wear cut at 0.75, 0.80, 0.85)

Script: `scripts/label_sensitivity.py` (post-processing only, no model runs). Every number below is printed by that script. Mean ± 95% t-interval over seeds 0-4. Figure: `notes/label_sensitivity.png` (300 dpi).

## Why
The E1 labels (`dataset_mid`) put the end of the healthy reference window and the start of the slow-wear phase at time key 0.80. We chose 0.80 ourselves from the time axis and the torque evidence (`notes/me_ad_data.md`), not from detector output. A reviewer can fairly ask whether the conclusions depend on that choice. So we moved the cut to 0.75 and 0.85.

## Setup
- Scores: the existing `results/csv/E1f1_mid/` CSVs (family 1 alone, 15,580 cycles; AE and VAE with 14 strategies, Isolation Forest with 11; 195 runs).
- New labels for cut X ∈ {0.75, 0.80, 0.85}, from the `time_key` column of `labels.csv`:
  - label 1 = the same final-50 files per op as before (400 cycles);
  - label 0 = 0.50 ≤ time key < X (4004 / 4814 / 5616 cycles);
  - label −1 = everything else.
  - Slow phase = time key ≥ X and label ≠ 1 (3612 / 2802 / 2000 cycles).
- Implementation: one folder per cut, `results/csv/E1f1_mid_ref075`, `_ref080`, `_ref085`, holding the new `labels.csv` and hard links to the unchanged score CSVs. Metrics with the E1 flags `compute_metrics.py --ref label0 --slow-time X 1.01` → `results/metrics/E1f1_mid_refXXX_*`. Combined table: `results/metrics/label_sensitivity_E1f1.csv`.
- **Check (passed):** the 0.80 relabel equals the original `dataset_mid` labels, and its metrics reproduce `results/metrics/E1f1_mid_per_run.csv` exactly (195 runs, max abs difference 0.0).
- Delay and missed cannot change: label 1 and the alarms are the same, so the onset is the same. What can change is everything measured against the reference window (FA/1000 ref, AUROC, z-scores, masking) and everything measured on the slow phase.

## Results (main strategies; the guard ablations and the conformal/adabn_recal rows are in the script output and the CSV)
Masking and rises are n/a for guard (CUSUM scores). Rise slow = mean z in the slow phase minus mean z in the reference window, z from the reference window.

### AE
| strategy | cut | delay | missed | FA/1000 ref | AUROC | mask final | mask slow | rise slow frozen / adapt | alarm slow |
|---|---|---|---|---|---|---|---|---|---|
| frozen | 0.75 | 1 ± 1 | 0/5 | 74.3 ± 23.9 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.19 / 0.19 | 0.127 ± 0.028 |
| frozen | 0.80 | 1 ± 1 | 0/5 | 76.9 ± 24.3 | 0.85 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.23 / 0.23 | 0.137 ± 0.029 |
| frozen | 0.85 | 1 ± 1 | 0/5 | 82.9 ± 24.1 | 0.84 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.25 / 0.25 | 0.144 ± 0.031 |
| adabn | 0.75 | 2 ± 1 | 0/5 | 114.0 ± 12.1 | 0.81 ± 0.04 | 0.18 ± 0.01 | -0.01 ± 0.13 | 0.19 / 0.19 | 0.165 ± 0.037 |
| adabn | 0.80 | 2 ± 1 | 0/5 | 117.9 ± 13.4 | 0.80 ± 0.04 | 0.18 ± 0.01 | 0.05 ± 0.12 | 0.23 / 0.22 | 0.173 ± 0.041 |
| adabn | 0.85 | 2 ± 1 | 0/5 | 124.6 ± 16.8 | 0.80 ± 0.04 | 0.20 ± 0.01 | 0.16 ± 0.10 | 0.25 / 0.21 | 0.176 ± 0.041 |
| taad | 0.75 | 406 ± 0 | 2/5 | 0.5 ± 0.0 | 0.91 ± 0.02 | -0.41 ± 0.09 | 0.68 ± 0.13 | 0.19 / 0.06 | 0.000 ± 0.000 |
| taad | 0.80 | 406 ± 0 | 2/5 | 0.4 ± 0.0 | 0.91 ± 0.02 | -0.42 ± 0.10 | 0.69 ± 0.12 | 0.23 / 0.07 | 0.000 ± 0.000 |
| taad | 0.85 | 406 ± 0 | 2/5 | 0.4 ± 0.0 | 0.91 ± 0.02 | -0.45 ± 0.11 | 0.61 ± 0.12 | 0.25 / 0.10 | 0.000 ± 0.000 |
| finetune | 0.75 | – | 5/5 | 0.5 ± 0.0 | 0.85 ± 0.02 | 0.26 ± 0.12 | 2.38 ± 0.30 | 0.19 / -0.26 | 0.000 ± 0.000 |
| finetune | 0.80 | – | 5/5 | 0.4 ± 0.0 | 0.85 ± 0.02 | 0.20 ± 0.12 | 2.16 ± 0.26 | 0.23 / -0.26 | 0.000 ± 0.000 |
| finetune | 0.85 | – | 5/5 | 0.4 ± 0.0 | 0.86 ± 0.02 | 0.13 ± 0.13 | 1.91 ± 0.22 | 0.25 / -0.23 | 0.000 ± 0.000 |
| finetune_recal | 0.75 | 1 ± 1 | 0/5 | 10.0 ± 1.7 | 0.85 ± 0.02 | 0.26 ± 0.12 | 2.38 ± 0.30 | 0.19 / -0.26 | 0.013 ± 0.002 |
| finetune_recal | 0.80 | 1 ± 1 | 0/5 | 10.2 ± 1.6 | 0.85 ± 0.02 | 0.20 ± 0.12 | 2.16 ± 0.26 | 0.23 / -0.26 | 0.013 ± 0.002 |
| finetune_recal | 0.85 | 1 ± 1 | 0/5 | 9.1 ± 1.6 | 0.86 ± 0.02 | 0.13 ± 0.13 | 1.91 ± 0.22 | 0.25 / -0.23 | 0.018 ± 0.003 |
| guard | 0.75 | 36 ± 26 | 0/5 | 2.2 ± 0.5 | 0.79 ± 0.09 | n/a | n/a | n/a | 0.004 ± 0.002 |
| guard | 0.80 | 36 ± 26 | 0/5 | 2.7 ± 0.8 | 0.78 ± 0.09 | n/a | n/a | n/a | 0.004 ± 0.002 |
| guard | 0.85 | 36 ± 26 | 0/5 | 2.7 ± 0.6 | 0.77 ± 0.09 | n/a | n/a | n/a | 0.004 ± 0.002 |
| conformal_adaptive | 0.75 / 0.80 / 0.85 | 32 ± 84 | 0/5 | 11.9 / 11.6 / 11.0 | 0.85 / 0.85 / 0.84 | 0 | 0 | as frozen | 0.011 / 0.011 / 0.012 |

### VAE
| strategy | cut | delay | missed | FA/1000 ref | AUROC | mask final | mask slow | rise slow frozen / adapt | alarm slow |
|---|---|---|---|---|---|---|---|---|---|
| frozen | 0.75 | 2 ± 0 | 0/5 | 77.7 ± 34.7 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 / 0.07 | 0.113 ± 0.016 |
| frozen | 0.80 | 2 ± 0 | 0/5 | 79.5 ± 34.0 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 / 0.09 | 0.120 ± 0.012 |
| frozen | 0.85 | 2 ± 0 | 0/5 | 85.1 ± 30.5 | 0.70 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.09 / 0.09 | 0.120 ± 0.013 |
| adabn | 0.75 | 2 ± 0 | 0/5 | 95.7 ± 30.7 | 0.68 ± 0.01 | 0.14 ± 0.05 | -0.42 ± 0.45 | 0.07 / 0.10 | 0.128 ± 0.046 |
| adabn | 0.80 | 2 ± 0 | 0/5 | 97.9 ± 31.9 | 0.68 ± 0.01 | 0.15 ± 0.05 | -0.28 ± 0.36 | 0.09 / 0.11 | 0.133 ± 0.048 |
| adabn | 0.85 | 2 ± 0 | 0/5 | 103.0 ± 35.0 | 0.68 ± 0.01 | 0.16 ± 0.05 | -0.06 ± 0.28 | 0.09 / 0.10 | 0.133 ± 0.045 |
| taad | 0.75 | – | 5/5 | 0.0 ± 0.0 | 0.85 ± 0.02 | -1.51 ± 0.43 | 2.21 ± 0.47 | 0.07 / -0.08 | 0.000 ± 0.000 |
| taad | 0.80 | – | 5/5 | 0.0 ± 0.0 | 0.85 ± 0.02 | -1.55 ± 0.44 | 1.89 ± 0.43 | 0.09 / -0.08 | 0.000 ± 0.000 |
| taad | 0.85 | – | 5/5 | 0.0 ± 0.0 | 0.85 ± 0.02 | -1.63 ± 0.47 | 1.58 ± 0.39 | 0.09 / -0.05 | 0.000 ± 0.000 |
| finetune | 0.75 | – | 5/5 | 0.4 ± 0.1 | 0.78 ± 0.01 | -0.68 ± 0.38 | 7.20 ± 1.14 | 0.07 / -0.43 | 0.000 ± 0.000 |
| finetune | 0.80 | – | 5/5 | 0.4 ± 0.1 | 0.79 ± 0.01 | -0.83 ± 0.41 | 5.97 ± 0.81 | 0.09 / -0.43 | 0.000 ± 0.000 |
| finetune | 0.85 | – | 5/5 | 0.3 ± 0.1 | 0.80 ± 0.01 | -1.00 ± 0.45 | 5.29 ± 0.68 | 0.09 / -0.40 | 0.000 ± 0.000 |
| finetune_recal | 0.75 | 1 ± 1 | 0/5 | 14.7 ± 4.1 | 0.78 ± 0.01 | -0.68 ± 0.38 | 7.20 ± 1.14 | 0.07 / -0.43 | 0.011 ± 0.003 |
| finetune_recal | 0.80 | 1 ± 1 | 0/5 | 15.7 ± 4.5 | 0.79 ± 0.01 | -0.83 ± 0.41 | 5.97 ± 0.81 | 0.09 / -0.43 | 0.008 ± 0.002 |
| finetune_recal | 0.85 | 1 ± 1 | 0/5 | 13.7 ± 4.0 | 0.80 ± 0.01 | -1.00 ± 0.45 | 5.29 ± 0.68 | 0.09 / -0.40 | 0.011 ± 0.002 |
| guard | 0.75 | 82 ± 52 | 0/5 | 0.2 ± 0.6 | 0.90 ± 0.07 | n/a | n/a | n/a | 0.001 ± 0.001 |
| guard | 0.80 | 82 ± 52 | 0/5 | 0.4 ± 0.8 | 0.90 ± 0.07 | n/a | n/a | n/a | 0.001 ± 0.001 |
| guard | 0.85 | 82 ± 52 | 0/5 | 0.4 ± 0.7 | 0.89 ± 0.07 | n/a | n/a | n/a | 0.001 ± 0.001 |

### Isolation Forest (no adabn / taad)
| strategy | cut | delay | missed | FA/1000 ref | AUROC | mask final | mask slow | rise slow frozen / adapt | alarm slow |
|---|---|---|---|---|---|---|---|---|---|
| frozen | 0.75 | 0 ± 0 | 0/5 | 52.5 ± 9.1 | 0.97 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.64 / 0.64 | 0.116 ± 0.012 |
| frozen | 0.80 | 0 ± 0 | 0/5 | 55.4 ± 9.2 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.71 / 0.71 | 0.130 ± 0.013 |
| frozen | 0.85 | 0 ± 0 | 0/5 | 58.5 ± 10.9 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.74 / 0.74 | 0.151 ± 0.011 |
| finetune | 0.75 | 149 ± 159 | 0/5 | 31.3 ± 15.8 | 0.57 ± 0.01 | 0.93 ± 0.00 | 1.10 ± 0.04 | 0.64 / -0.06 | 0.034 ± 0.017 |
| finetune | 0.80 | 149 ± 159 | 0/5 | 32.2 ± 15.8 | 0.57 ± 0.01 | 0.93 ± 0.00 | 1.09 ± 0.04 | 0.71 / -0.06 | 0.034 ± 0.016 |
| finetune | 0.85 | 149 ± 159 | 0/5 | 33.1 ± 16.6 | 0.57 ± 0.00 | 0.93 ± 0.00 | 1.06 ± 0.03 | 0.74 / -0.04 | 0.032 ± 0.015 |
| finetune_recal | 0.75 | 23 ± 34 | 0/5 | 11.9 ± 2.0 | 0.57 ± 0.01 | 0.93 ± 0.00 | 1.10 ± 0.04 | 0.64 / -0.06 | 0.015 ± 0.003 |
| finetune_recal | 0.80 | 23 ± 34 | 0/5 | 13.8 ± 1.2 | 0.57 ± 0.01 | 0.93 ± 0.00 | 1.09 ± 0.04 | 0.71 / -0.06 | 0.012 ± 0.002 |
| finetune_recal | 0.85 | 23 ± 34 | 0/5 | 12.8 ± 0.8 | 0.57 ± 0.00 | 0.93 ± 0.00 | 1.06 ± 0.03 | 0.74 / -0.04 | 0.014 ± 0.002 |
| guard | 0.75 | 82 ± 102 | 0/5 | 2.9 ± 0.9 | 0.76 ± 0.07 | n/a | n/a | n/a | 0.006 ± 0.001 |
| guard | 0.80 | 82 ± 102 | 0/5 | 3.9 ± 0.8 | 0.76 ± 0.06 | n/a | n/a | n/a | 0.005 ± 0.001 |
| guard | 0.85 | 82 ± 102 | 0/5 | 3.6 ± 0.5 | 0.75 ± 0.06 | n/a | n/a | n/a | 0.006 ± 0.001 |

## Do the conclusions change? No.
Checked one by one against the E1 claims:
- **finetune / taad miss.** Delay and missed do not depend on the cut (same label 1, same alarms): AE finetune 5/5 missed, AE taad 2/5, VAE finetune and taad 5/5, at every cut. Their slow-phase alarm rate is 0.000 at every cut.
- **finetune_recal catches with FA ≈ 10.** 0/5 missed, delay 1, FA/1000 ref 10.0 / 10.2 / 9.1 (AE) and 14.7 / 15.7 / 13.7 (VAE), 11.9 / 13.8 / 12.8 (iforest, delay 23).
- **guard catches with low FA.** 0/5 missed at every cut; FA/1000 ref 2.2-2.7 (AE), 0.2-0.4 (VAE), 2.9-3.9 (iforest); AUROC moves by at most 0.02.
- **Masking scores.** AE finetune mask slow 2.38 / 2.16 / 1.91 and VAE finetune 7.20 / 5.97 / 5.29 stay far above 1 (the slow-phase score falls instead of rising). Iforest finetune 1.10 / 1.09 / 1.06, mask final 0.93 at all cuts. AE taad mask slow 0.68 / 0.69 / 0.61. AE adabn stays near zero (−0.01 / 0.05 / 0.16), as before.
- **Slow-phase rises.** The frozen rise grows a little with a later cut (AE 0.19 / 0.23 / 0.25, VAE 0.07 / 0.09 / 0.09, iforest 0.64 / 0.71 / 0.74), as expected when the slow window starts later in the wear. The finetune rise stays negative at every cut (AE −0.26 / −0.26 / −0.23, VAE −0.43 / −0.43 / −0.40, iforest −0.06 / −0.06 / −0.04). See the figure.
- **Slow alarm rates.** frozen 0.127 / 0.137 / 0.144 (AE), 0.113 / 0.120 / 0.120 (VAE), 0.116 / 0.130 / 0.151 (iforest); finetune 0 (AE, VAE); finetune_recal 0.008-0.018; guard ≤ 0.006.

What does move: the masking ratios are sensitive to the cut, because the frozen slow rise in pooled z-units is small (0.07-0.25 for AE/VAE), which the E1 protocol already warned about. They move in the direction one expects (a shorter, later slow window has a bigger frozen rise, so the ratio shrinks), but none crosses a qualitative line. The pooled VAE frozen slow rise (0.07-0.09 z) is small enough that its VAE mask-slow values (5-7) should be read only as "the slow-phase score falls under finetune", not as a precise size.

## Figure
`notes/label_sensitivity.png`: slow-phase rise (mean ± 95% CI) per strategy and detector for the three cuts. Only strategies with their own scores are drawn (frozen, adabn, taad, finetune; Isolation Forest has frozen and finetune). conformal* have frozen's scores, *_recal have their parent's scores, and guard scores are CUSUM values.
