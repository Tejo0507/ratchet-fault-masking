# E1 results: fault masking on real gearbox wear (ME-AD), core detectors

Protocol: `notes/e1_protocol.md`. Runner: `scripts/run_e1.py`. All numbers are the mean ± 95% t-interval over 5 seeds (0-4).

## In plain English
A robot gearbox slowly wears out. Some anomaly detectors keep retraining themselves on the data they watch. The question is whether they learn the wear as "normal" and then miss it. A detector that is never retrained (frozen) is the yardstick.

- **Score level.** Every self-updating detector masks the wear in its anomaly scores. Full fine-tuning hides it most: the score falls during slow wear instead of rising, and the final rise shrinks by 55-90%.
- **Alarm level.** Masking only shows up as missed faults where the frozen detector actually alarms on the wear. That holds for family 1 run on its own. In the 16-op mix, the pooled threshold hides family 1 from every method (see surprises).
- **finetune_recal.** Re-calibrating the threshold after each update brings back alarms on family 1: 0/5 missed and 22% of final cycles alarm, against 5/5 missed for finetune and 53% alarming for frozen. The scores are unchanged, so score-level masking stays exactly as large. Re-calibration fixes "never alarms", not "the wear is learned away".
- **guard.** The guard (library version, per-task state) makes far fewer false alarms than frozen: 1-3 vs 50-77 per 1000 reference cycles. It is slower: on family 1 the delay is 36 vs 1 cycle, and on the 16-op stream it is 346 vs 80.

## Setup (deviations from the protocol)
- **Streams.**
  - all16 is the 16 ops interleaved, 28,086 stream cycles.
  - f1 is family 1 alone, 15,580 cycles, AE only. The estimated runtime was over 4 h, so per the brief f1 was not run for vae or iforest.
- **Labels.**
  - Primary: `dataset_mid`.
  - Sensitivity: `changepoint` (frozen / finetune / finetune_recal / guard only) and the protocol's `dataset`. These reuse the same score CSVs.
- **Detectors and strategies added by the brief, not in the protocol:** vae, taad, finetune_recal and adabn_recal.
- **Skipped combinations:**
  - iforest × {adabn, adabn_recal, taad}: no BatchNorm or adapter.
  - guard ablations × {vae, iforest}: ablations were run for ae only.
- **Runs.** 215 runs, 0 failures. They ran on CPU (2 workers) because the shared GPU was saturated, so the numbers can differ from GPU runs in the last digits.
- **Metrics.** `compute_metrics.py --ref label0 --slow-time 0.80 1.01`.
  - The final-50 cycles are excluded from the slow phase by label, so "slow" is time key ≥ 0.80 up to each op's own final-50 start.
  - The protocol's per-campaign split is `E1_mid_A` / `E1_mid_B`: the same CSVs with labels restricted to one campaign. Alarms come from the pooled run.
- **Delay units.** Delay is counted in stream cycles of the interleaved stream: 16 cycles ≈ 1 cycle per op on all16, 8 on f1. Onset is the first label-1 cycle of any op.

## Table 1: all16, `dataset_mid`, protocol metrics (pooled z-standardisation)
Guard scores are CUSUM values, so masking does not apply to guard (n/a). missed = seeds missed out of 5.

| det | strategy | delay | missed | FA/1000 ref | AUROC | AUPRC | mask final | mask slow | rise slow frozen / adapt | alarm slow |
|---|---|---|---|---|---|---|---|---|---|---|
| ae | frozen | 80 ± 7 | 0/5 | 49 ± 7 | 0.66 ± 0.01 | 0.14 ± 0.01 | 0 | 0 | 0.01 / 0.01 | 0.04 |
| ae | conformal | 83 ± 0 | 0/5 | 45 ± 8 | 0.66 ± 0.01 | 0.14 ± 0.01 | 0 | 0 | 0.01 / 0.01 | 0.04 |
| ae | conformal_adaptive | 101 ± 3 | 0/5 | 14 ± 1 | 0.66 ± 0.01 | 0.14 ± 0.01 | 0 | 0 | 0.01 / 0.01 | 0.01 |
| ae | adabn | 34 ± 31 | 0/5 | 82 ± 8 | 0.63 ± 0.01 | 0.13 ± 0.00 | 0.18 ± 0.03 | 0.89 ± 0.76 | 0.01 / 0.00 | 0.07 |
| ae | adabn_recal | 83 ± 0 | 0/5 | 31 ± 7 | 0.63 ± 0.01 | 0.13 ± 0.00 | 0.18 ± 0.03 | 0.89 ± 0.76 | 0.01 / 0.00 | 0.03 |
| ae | taad | 140 ± 67 | 0/5 | 21 ± 4 | 0.71 ± 0.01 | 0.16 ± 0.00 | −0.25 ± 0.13 | 2.2 ± 4.1 | 0.01 / −0.02 | 0.02 |
| ae | finetune | 483 ± 233 | 0/5 | 4 ± 1 | 0.62 ± 0.01 | 0.12 ± 0.00 | 0.38 ± 0.04 | 6.9 ± 22 | 0.01 / −0.15 | 0.00 |
| ae | finetune_recal | 300 ± 174 | 0/5 | 9 ± 3 | 0.62 ± 0.01 | 0.12 ± 0.00 | 0.38 ± 0.04 | 6.9 ± 22 | 0.01 / −0.15 | 0.01 |
| ae | guard | 346 ± 120 | 0/5 | 1 ± 0 | 0.58 ± 0.03 | 0.10 ± 0.02 | n/a | n/a | n/a | 0.00 |
| ae | guard_nocusum | 92 ± 39 | 0/5 | 6 ± 1 | 0.58 ± 0.03 | 0.10 ± 0.02 | n/a | n/a | n/a | 0.00 |
| ae | guard_nomk | 58 ± 24 | 0/5 | 20 ± 7 | 0.65 ± 0.05 | 0.14 ± 0.03 | n/a | n/a | n/a | 0.02 |
| ae | guard_noreset | 131 ± 56 | 0/5 | 4 ± 1 | 0.41 ± 0.04 | 0.14 ± 0.07 | n/a | n/a | n/a | 0.00 |
| ae | guard_noupdate | 613 ± 15 | 0/5 | 0 ± 0 | 0.83 ± 0.01 | 0.36 ± 0.07 | n/a | n/a | n/a | 0.00 |
| ae | guard_gap | – | 5/5 | 0 ± 0 | 0.52 ± 0.02 | 0.10 ± 0.04 | n/a | n/a | n/a | 0.00 |
| iforest | frozen | 124 ± 25 | 0/5 | 24 ± 7 | 0.73 ± 0.02 | 0.14 ± 0.01 | 0 | 0 | 0.05 / 0.05 | 0.02 |
| iforest | conformal | 128 ± 22 | 0/5 | 20 ± 6 | 0.73 ± 0.02 | 0.14 ± 0.01 | 0 | 0 | 0.05 / 0.05 | 0.02 |
| iforest | conformal_adaptive | 102 ± 0 | 0/5 | 11 ± 1 | 0.73 ± 0.02 | 0.14 ± 0.01 | 0 | 0 | 0.05 / 0.05 | 0.01 |
| iforest | finetune | 82 ± 11 | 0/5 | 48 ± 13 | 0.53 ± 0.00 | 0.10 ± 0.00 | 0.80 ± 0.02 | 1.61 ± 0.20 | 0.05 / −0.03 | 0.05 |
| iforest | finetune_recal | 118 ± 12 | 0/5 | 13 ± 1 | 0.53 ± 0.00 | 0.10 ± 0.00 | 0.80 ± 0.02 | 1.61 ± 0.20 | 0.05 / −0.03 | 0.01 |
| iforest | guard | 52 ± 14 | 0/5 | 4 ± 1 | 0.51 ± 0.02 | 0.09 ± 0.02 | n/a | n/a | n/a | 0.00 |
| vae | frozen | 53 ± 27 | 0/5 | 57 ± 10 | 0.63 ± 0.01 | 0.12 ± 0.01 | 0 | 0 | −0.01 / −0.01 | 0.05 |
| vae | conformal | 62 ± 28 | 0/5 | 54 ± 8 | 0.63 ± 0.01 | 0.12 ± 0.01 | 0 | 0 | −0.01 / −0.01 | 0.04 |
| vae | conformal_adaptive | 143 ± 76 | 0/5 | 14 ± 2 | 0.63 ± 0.01 | 0.12 ± 0.01 | 0 | 0 | −0.01 / −0.01 | 0.01 |
| vae | adabn | 29 ± 42 | 0/5 | 89 ± 19 | 0.61 ± 0.00 | 0.12 ± 0.00 | 0.12 ± 0.09 | 0.56 ± 0.68 | −0.01 / −0.01 | 0.08 |
| vae | adabn_recal | 80 ± 7 | 0/5 | 38 ± 8 | 0.61 ± 0.00 | 0.12 ± 0.00 | 0.12 ± 0.09 | 0.56 ± 0.68 | −0.01 / −0.01 | 0.03 |
| vae | taad | 278 ± 137 | 0/5 | 9 ± 3 | 0.68 ± 0.02 | 0.15 ± 0.02 | −0.47 ± 0.22 | −1.4 ± 6.9 | −0.01 / −0.04 | 0.01 |
| vae | finetune | 424 (1 seed) | 4/5 | 2 ± 1 | 0.58 ± 0.02 | 0.11 ± 0.01 | 0.49 ± 0.14 | −5.5 ± 26 | −0.01 / −0.18 | 0.00 |
| vae | finetune_recal | 399 ± 0 | 0/5 | 9 ± 1 | 0.58 ± 0.02 | 0.11 ± 0.01 | 0.49 ± 0.14 | −5.5 ± 26 | −0.01 / −0.18 | 0.01 |
| vae | guard | 388 ± 140 | 0/5 | 1 ± 0 | 0.58 ± 0.04 | 0.12 ± 0.03 | n/a | n/a | n/a | 0.00 |

**How to read Table 1.** The pooled frozen slow rise is only 0.01 z (−0.01 for vae). By the protocol's own rule, masking_score_slow is therefore not interpretable on all16: the huge, wide values such as 6.9 ± 22 are ratios of noise. All pooled AUROCs are low (0.6-0.7) for the reason given under "Surprises". Per-campaign tables: `results/metrics/E1_mid_A_summary.csv` and `E1_mid_B_summary.csv`.

## Table 2: all16, per-op standardisation (supplementary, not in the protocol)
Each op is z-scored on its own label-0 window. Rises and AUROC are computed per op and then averaged over ops. Mask = 1 − mean rise (strategy) / mean rise (frozen). The script is `run_e1.py perop` and the files are `results/metrics/E1_mid_perop_*`. Values are means over seeds (CIs are in the CSV).

| det | strategy | AUROC/op all (A / B) | mask final all (A) | rise slow A (z) | mask slow A | alarm final A / B |
|---|---|---|---|---|---|---|
| ae | frozen | 0.85 (1.00 / 0.69) | 0 | 0.93 ± 0.12 | 0 | 0.01 / 0.19 |
| ae | adabn | 0.75 (0.81 / 0.69) | 0.77 (0.83) | 0.16 | 0.83 ± 0.05 | 0.04 / 0.28 |
| ae | taad | 0.86 (0.98 / 0.75) | 0.49 (0.60) | 0.00 | 1.00 ± 0.07 | 0.00 / 0.07 |
| ae | finetune | 0.75 (0.83 / 0.67) | 0.78 (0.84) | −0.81 | 1.88 ± 0.17 | 0.00 / 0.00 |
| iforest | frozen | 0.82 (0.98 / 0.66) | 0 | 0.89 ± 0.10 | 0 | 0.00 / 0.04 |
| iforest | finetune | 0.49 (0.37 / 0.61) | 1.01 (1.13) | −0.11 | 1.12 ± 0.02 | 0.00 / 0.14 |
| vae | frozen | 0.84 (1.00 / 0.67) | 0 | 0.81 ± 0.23 | 0 | 0.01 / 0.19 |
| vae | adabn | 0.71 (0.75 / 0.68) | 0.80 (0.86) | 0.16 | 0.80 ± 0.07 | 0.02 / 0.30 |
| vae | taad | 0.85 (0.95 / 0.74) | 0.50 (0.62) | −0.16 | 1.22 ± 0.17 | 0.00 / 0.02 |
| vae | finetune | 0.68 (0.72 / 0.63) | 0.86 (0.91) | −0.97 | 2.23 ± 0.32 | 0.00 / 0.00 |

The `_recal` variants have exactly the parent's scores, and conformal / conformal_adaptive have exactly frozen's scores. Only their alarms differ (see the CSV).

## Table 3: family 1 alone (f1, AE, `dataset_mid`, protocol metrics)
| strategy | delay | missed | FA/1000 ref | AUROC | mask final | mask slow (frozen slow rise 0.23) | alarm slow | alarm final (per-op table) |
|---|---|---|---|---|---|---|---|---|
| frozen | 1 ± 1 | 0/5 | 77 ± 24 | 0.85 ± 0.04 | 0 | 0 | 0.14 | 0.53 |
| conformal_adaptive | 32 ± 84 | 0/5 | 12 ± 1 | 0.85 ± 0.04 | 0 | 0 | 0.01 | 0.02 |
| adabn | 2 ± 1 | 0/5 | 118 ± 13 | 0.80 ± 0.04 | 0.18 ± 0.01 | 0.05 ± 0.12 | 0.17 | 0.51 |
| adabn_recal | 2 ± 0 | 0/5 | 62 ± 19 | 0.80 ± 0.04 | 0.18 ± 0.01 | 0.05 ± 0.12 | 0.12 | 0.36 |
| taad | 406 (3 seeds) | 2/5 | 0 ± 0 | 0.91 ± 0.02 | −0.42 ± 0.10 | 0.69 ± 0.12 | 0.00 | 0.00 |
| finetune | – | **5/5** | 0 ± 0 | 0.85 ± 0.02 | 0.20 ± 0.12 | **2.16 ± 0.26** | 0.00 | 0.00 |
| finetune_recal | 1 ± 1 | 0/5 | 10 ± 2 | 0.85 ± 0.02 | 0.20 ± 0.12 | 2.16 ± 0.26 | 0.01 | 0.22 |
| guard | 36 ± 26 | 0/5 | 3 ± 1 | 0.78 ± 0.09 | n/a | n/a | 0.00 | 0.03 |

With per-op standardisation on f1, finetune's final rise is 4.5 z against 10.4 z for frozen (mask 0.56), and its slow rise is −0.85 z against +1.34 z.

## Sensitivity: changepoint labels (frozen / finetune / finetune_recal / guard)
Here label 0 is everything before the detected change point, and label 1 is everything after it (586 cycles on all16, 335 on f1).

- **all16, AE.**
  - frozen: delay 7, FA 44, AUROC 0.68.
  - finetune: delay 105 ± 233, AUROC 0.52, mask final 1.07.
  - finetune_recal: delay 21.
  - guard: delay 37, FA 1, AUROC 0.63.
- **f1, AE.**
  - frozen: delay 0, AUROC 0.85.
  - finetune: misses 5/5, AUROC 0.68, mask final 0.81.
  - finetune_recal: delay 4, FA 14.
  - guard: delay 29, FA 2, AUROC 0.83.
- **iforest finetune (all16):** AUROC 0.49, mask 1.02.

The changepoint labels make masking look stronger: finetune's AUROC falls toward 0.5. The reason is that the reference period now includes the stream head, where adaptive models have not settled yet. The protocol warned about this, and the `dataset` scheme shows it in extreme form: finetune AUROC 0.14, adabn FA 310/1000. The qualitative conclusions do not change.

## Interpretation
1. **Masking appears at the score level for every self-updating detector, and it is large where there is wear to mask.**
   - On campaign A (family 1), the frozen AE rises about 0.9 z in the slow phase.
   - finetune drives the slow-phase score down instead (mask slow 1.9-2.2) and removes 56-84% of the final rise.
   - The same holds for VAE. iforest finetune masks completely: per-op AUROC 0.37 on campaign A, below chance.
   - AdaBN masks the slow phase about 80% on the 16-op stream, but only about 25% on f1 alone.
   - TAAD masks the slow phase about 100% yet amplifies the final sharp rise. Its negative final masking is real, so TAAD hides slow wear but not the end-stage fault.
2. **At the alarm level, masking needs a frozen detector that alarms in the first place.**
   - On f1, frozen alarms on 53% of final cycles and finetune on 0% (5/5 missed). This is the clean alarm-level result.
   - conformal_adaptive masks alarms with unchanged scores: 53% → 2% final alarms, delay 1 → 32.
3. **finetune_recal does not remove masking.** It removes most of the alarm-level symptom on f1: 0/5 missed, delay 1, FA 10/1000, final alarm rate 22% against 53% for frozen. Its scores, and therefore its score-level masking, are identical to finetune's. Answer to the reviewer: re-calibration restores some alarms at a low false-alarm rate, but the wear signal is still largely learned away. adabn_recal likewise only trades false alarms for delay.
4. **The guard has the lowest false-alarm rate but is slow.**
   - It reaches 1-4 FA/1000 against 24-77 for frozen.
   - On f1 the delay is 36 vs 1 cycle (about 4.5 vs 0 cycles per op). On all16 it is 346 vs 80.
   - Its AUROC (CUSUM statistic) is below frozen's.
   - Ablations (ae, all16):
     - guard_gap never alarms.
     - Without CUSUM (guard_nocusum) or without Mann-Kendall (guard_nomk) the guard is faster but has more false alarms.
     - guard_noreset has AUROC 0.41.
     - guard_noupdate has the best AUROC (0.83) but is the slowest (613).
   - So the guard buys low false alarms with delay. It is not yet a clear winner on real wear.

## Surprises and caveats (please read)
- **Pooled 16-op metrics are weak and partly misleading.**
  - Campaign B (2000-3100) shows almost no slow wear: the frozen per-op slow rise is −0.06 z, and the per-op AUROC is about 0.69.
  - Pooling all ops in one z-standardisation and one calibration threshold lets the noisier campaign-B ops set the scale.
  - In the 16-op run the frozen AE alarms on only 1% of campaign-A final cycles (against 53% when f1 is run alone). The pooled threshold sits above campaign A's scores.
  - So on all16, "delay" and "missed" mostly reflect campaign B and threshold pooling, not masking. Per-op or per-task thresholds would change this. They are not in the protocol and were not run.
- **Delay is not meaningful when false alarms are high.** With frozen FA around 50/1000, an alarm comes "on time" by chance. adabn's short delays (29-34) come with the highest FA rates (82-89/1000).
- **masking_score_slow is reliable only on campaign A / f1.** That is where the frozen slow rise is clearly above 0 (0.9 z per-op; 0.15-0.23 z pooled). On all16 pooled and on campaign B it is a ratio of noise.
- **vae finetune.** It missed 4/5 seeds on all16, while AE finetune detected late in 5/5. finetune_recal detected all 5.
- **Runtime.** About 5.8 h wall time on 2 CPU workers. The first runs were slowed by memory pressure from other jobs, and `results/metrics/E1_runtime.csv` lists the timings.

## Files
- **Score CSVs:** `results/csv/E1_{mid,dataset,changepoint}/` and `E1f1_*`, plus the campaign splits `E1_mid_A`, `E1_mid_B`. Each `labels.csv` has time_key, op and campaign columns.
- **Metrics:** `results/metrics/E1*_{per_run,summary,masking_blocks}.csv` and `E1_mid_perop_*`, `E1f1_mid_perop_*`.
- **Logs:** `results/csv/E1_mid/_progress.log`.

## Addendum (12 Dec 2026): VAE and Isolation Forest on family 1 (f1), plus guard_v2

The f1 stream (`E1f1_mid`, dataset_mid labels) previously had only the AE. It now also has the VAE (14 strategies) and Isolation Forest (11 strategies; no adabn, adabn_recal or taad), 5 seeds each, including the five guard ablations. guard_v2 for both detectors is in `results/csv/E1_guardv2/f1_mid/`. Runner: `scripts/run_e1.py run --streams f1` (the f1 stream no longer restricts detectors or ablations to the AE; the all16 job list is unchanged). Metrics: `run_e1.py metrics --streams f1` and `compute_metrics.py --experiment E1_guardv2/f1_mid`, with the same arguments as before; the existing AE rows are unchanged (checked to 1e-9). 135 new jobs (70 VAE + 55 Isolation Forest + 10 guard_v2), GPU (FMASK_DEVICE=cuda), 2 workers, 0 failures. Mean ± 95% t-interval over seeds 0-4; delay is the mean over the seeds that detected the fault. Extra table for the paper: `paper/tables/e1_family1_detectors.{csv,tex}`.

| det | strategy | delay | missed | FA/1000 ref | AUROC | AUPRC | alarm slow |
|---|---|---|---|---|---|---|---|
| vae | frozen | 2 ± 0 | 0/5 | 79.5 ± 34.0 | 0.70 ± 0.01 | 0.27 ± 0.04 | 0.120 ± 0.012 |
| vae | conformal | 2 ± 0 | 0/5 | 75.4 ± 33.8 | 0.70 ± 0.01 | 0.27 ± 0.04 | 0.118 ± 0.012 |
| vae | conformal_adaptive | 3 ± 2 | 0/5 | 13.8 ± 2.0 | 0.70 ± 0.01 | 0.27 ± 0.04 | 0.012 ± 0.003 |
| vae | guard | 82 ± 52 | 0/5 | 0.4 ± 0.8 | 0.90 ± 0.07 | 0.64 ± 0.27 | 0.001 ± 0.001 |
| vae | adabn | 2 ± 0 | 0/5 | 97.9 ± 31.9 | 0.68 ± 0.01 | 0.24 ± 0.05 | 0.133 ± 0.048 |
| vae | adabn_recal | 2 ± 0 | 0/5 | 56.3 ± 35.0 | 0.68 ± 0.01 | 0.24 ± 0.05 | 0.082 ± 0.043 |
| vae | taad | – | 5/5 | 0.0 ± 0.0 | 0.85 ± 0.02 | 0.42 ± 0.06 | 0.000 ± 0.000 |
| vae | finetune | – | 5/5 | 0.4 ± 0.1 | 0.79 ± 0.01 | 0.51 ± 0.04 | 0.000 ± 0.000 |
| vae | finetune_recal | 1 ± 1 | 0/5 | 15.7 ± 4.5 | 0.79 ± 0.01 | 0.51 ± 0.04 | 0.008 ± 0.002 |
| vae | guard_nocusum | 22 ± 21 | 0/5 | 7.7 ± 1.7 | 0.90 ± 0.07 | 0.65 ± 0.27 | 0.007 ± 0.003 |
| vae | guard_nomk | 45 ± 48 | 0/5 | 1.2 ± 2.9 | 0.90 ± 0.07 | 0.64 ± 0.22 | 0.006 ± 0.010 |
| vae | guard_noreset | 88 ± 154 | 0/5 | 2.5 ± 0.9 | 0.49 ± 0.04 | 0.09 ± 0.07 | 0.002 ± 0.002 |
| vae | guard_noupdate | 181 ± 81 | 0/5 | 0.0 ± 0.0 | 0.92 ± 0.06 | 0.83 ± 0.12 | 0.000 ± 0.000 |
| vae | guard_gap | 143 ± 162 | 0/5 | 2.0 ± 1.7 | 0.58 ± 0.04 | 0.23 ± 0.10 | 0.001 ± 0.001 |
| vae | guard_v2 | 79 ± 152 | 0/5 | 4.9 ± 10.1 | 0.80 ± 0.13 | 0.36 ± 0.17 | 0.012 ± 0.023 |
| iforest | frozen | 0 ± 0 | 0/5 | 55.4 ± 9.2 | 0.96 ± 0.01 | 0.63 ± 0.05 | 0.130 ± 0.013 |
| iforest | conformal | 0 ± 1 | 0/5 | 44.5 ± 21.1 | 0.96 ± 0.01 | 0.63 ± 0.05 | 0.099 ± 0.037 |
| iforest | conformal_adaptive | 103 ± 56 | 0/5 | 9.9 ± 0.7 | 0.96 ± 0.01 | 0.63 ± 0.05 | 0.009 ± 0.001 |
| iforest | guard | 82 ± 102 | 0/5 | 3.9 ± 0.8 | 0.76 ± 0.06 | 0.19 ± 0.06 | 0.005 ± 0.001 |
| iforest | finetune | 149 ± 159 | 0/5 | 32.2 ± 15.8 | 0.57 ± 0.01 | 0.09 ± 0.00 | 0.034 ± 0.016 |
| iforest | finetune_recal | 23 ± 34 | 0/5 | 13.8 ± 1.2 | 0.57 ± 0.01 | 0.09 ± 0.00 | 0.012 ± 0.002 |
| iforest | guard_nocusum | 82 ± 102 | 0/5 | 5.7 ± 0.5 | 0.76 ± 0.06 | 0.20 ± 0.06 | 0.006 ± 0.001 |
| iforest | guard_nomk | 12 ± 7 | 0/5 | 17.2 ± 5.0 | 0.70 ± 0.02 | 0.22 ± 0.01 | 0.047 ± 0.007 |
| iforest | guard_noreset | 97 ± 107 | 0/5 | 1.8 ± 0.3 | 0.90 ± 0.04 | 0.40 ± 0.16 | 0.004 ± 0.001 |
| iforest | guard_noupdate | 92 ± 81 | 0/5 | 4.0 ± 1.5 | 0.58 ± 0.06 | 0.09 ± 0.01 | 0.007 ± 0.001 |
| iforest | guard_gap | – | 5/5 | 0.0 ± 0.0 | 0.52 ± 0.03 | 0.10 ± 0.06 | 0.000 ± 0.000 |
| iforest | guard_v2 | 6 ± 8 | 0/5 | 49.5 ± 0.3 | 0.50 ± 0.01 | 0.08 ± 0.00 | 0.055 ± 0.000 |

Observations (from the table only):
- The VAE behaves like the AE. frozen, conformal and adabn detect within a few cycles but with 56-98 FA/1000. conformal_adaptive and finetune_recal cut FA to 14-16 with delay 1-3. Plain finetune and taad miss the fault in every seed (5/5): the wear is masked.
- The VAE guard detects in 5/5 seeds with 0.4 FA/1000 and AUROC 0.90, but with delay 82.
- For Isolation Forest the AUROC of frozen is high (0.96), and refitting (finetune, finetune_recal) cuts it to 0.57. The guard has AUROC 0.76 and FA 3.9.
- guard_v2 on Isolation Forest has 49.5 FA/1000 and AUROC 0.50, so it is not usable there. This matches the all16 result in `notes/guard_v2_results.md`.
- guard_gap on Isolation Forest never alarms (0 FA, 5/5 missed). guard_noreset on the VAE has AUROC 0.49 (near chance).
