# MOMENT on ME-AD family 1 (E1, issue #8)

Runs finished on 14 Dec 2026 (seed 4 done at 10:23) on Tejo's machine (RTX 4050), exact fp32. The stream is the same ME-AD family 1 stream as E1f1_mid: 15,580 cycles, onset at stream order 15164, 400 worn cycles. There are two detectors, MOMENT and MOMENT without RevIN. Each has three strategies (frozen, finetune_head, finetune_online) and seeds 0-4, giving 30 runs. All 30 CSVs are complete: 15,580 rows each, with no missing scores. Threshold = 99th percentile of the calibration scores, from the model as first fitted. Frozen is deterministic, so its 5 seeds are identical.

Cost per 1000 cycles: frozen and finetune_head about 21 s, finetune_online about 345 s. Peak GPU memory was under 1 GB.

Metrics: `labels.csv` replaced by `results/csv/E1f1_mid/labels.csv` (same cycle order, checked; it adds `time_key`). The runner's own file is kept as `labels_runner.csv.bak`. Then `scripts/compute_metrics.py --experiment E1f1_moment --ref label0 --slow-time 0.80 1.01`.

| detector | strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC |
|---|---|---|---|---|---|---|
| MOMENT | frozen | - | 5/5 | 21.2 | 0.512 | 0.079 |
| MOMENT | finetune_head | 333 | 0/5 | 22.2 | 0.520 | 0.082 |
| MOMENT | finetune_online | - | 5/5 | 0.0 | 0.672 ± 0.001 | 0.299 |
| MOMENT no RevIN | frozen | - | 5/5 | 20.6 | 0.524 | 0.080 |
| MOMENT no RevIN | finetune_head | 333 | 0/5 | 20.4 ± 0.1 | 0.539 | 0.085 |
| MOMENT no RevIN | finetune_online | - | 5/5 | 0.0 | 0.660 ± 0.001 | 0.283 |

(± only where the seeds differ; 95% t-interval over 5 seeds.)

What it shows:
- **Frozen MOMENT is a weak wear detector on this data.** AUROC is about 0.51. Worn cycles do score higher (median 1.26 vs 0.99 for healthy), but the frozen threshold (1.764) sits just above the highest worn score (1.761), so the fixed-threshold rule never fires after onset. The healthy rise in z is small (+0.04).
- **finetune_online collapses the whole score scale.** Online updates push every score down about 70x: healthy median 0.014, worn median 0.017, against a threshold of 0.95. The detector never alarms, healthy or worn, in any seed. The ranking improves (AUROC 0.67), so the wear is still faintly visible. But this is masking in the operational sense: the self-updating model's output no longer reaches any threshold fixed at deployment.
- **finetune_head** lowers the scale about 2x (median 0.54) and detects after 333 cycles, with the same false-alarm rate as frozen (about 21 per 1000).
- The `masking_score` column (−21 for finetune_online) is not meaningful here. It divides by the frozen rise, which is close to zero (+0.04 z). Use the raw levels above instead.
- RevIN makes little difference: every number moves by less than 0.03 AUROC.
- **Link to RATCHET.** RATCHET on frozen MOMENT scores (notes/score_owa_results.md) detects 5/5 at 73 cycles with 4.6 FA/1000. On the excursion stream (E8S) it detects at 73 cycles against 277 for the frozen reference. So RATCHET turns a detector that a fixed threshold cannot use into one that detects the wear.

Paper reading: a foundation model with online fine-tuning is the most extreme masking case in the study. Its score falls below every threshold set at deployment. For frozen MOMENT, RATCHET on the score recovers the wear that the fixed threshold misses. RATCHET has not been run on the finetune_online scores, so the paper should make no claim about that case.
