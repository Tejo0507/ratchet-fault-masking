# W1-ACAS on ME-AD family 1 (Track B, issue #7)

Run on 13 Dec 2026 on my laptop (RTX 5050 Laptop GPU: TTM forecasts on the GPU, the conformal step in CPU worker processes), ME-AD family 1 stream (ops 1050-1053 and 1100-1103, `labels="dataset_mid"`, `n_stream_healthy=25`, `order="counter"`), so it is the same stream as the main E1f1 results. The loader printed `train 160 calib 200 stream 15580`. W1-ACAS is used with the default settings in `methods/w1acas/` (frozen zero-shot TTM-R2, L 256, context 90, horizon 15, AdamW lr 1e-3, `beta_prior=(1, 1)`), with one conformal sequence per task (`--per-task`, 8 tasks) and **alpha = 0.05**. Strategies: `w1acas` (weights and calibration window keep adapting) and `w1acas_static` (both frozen at the end of calibration). The run took 124.7 min (forecasting 64 min, conformal 57 min, peak GPU memory 1.5 GB).

**Why alpha = 0.05.** With `--per-task` each task has only 25 calibration cycles. The default alpha = 0.01 needs more than ceil(1/alpha) = 100, so the first try stopped with `ValueError: need > 100 calibration cycles for alpha=0.01, got 25` (in `conformal_pvalues`, before any CSV was written). alpha = 0.05 needs more than 20, and it is what the method's README says to use when a task has few calibration cycles. This is the only setting that differs from the defaults; nothing was tuned on the results.

**Seeds.** W1-ACAS is deterministic (TTM is used zero-shot and the weight updates have no randomness), so it is run once and the result is written for seeds 0-4. The five seed files are identical except for the `seed` column (I checked this by comparing them with that column removed), so the ± intervals below are 0 and only show that there is no seed spread.

**Frozen reference.** `methods/w1acas/w1acas_cycle.py` now also writes the `w1acas_static` p-values under the strategy name `frozen` (the same arrays), so that `compute_metrics.py` finds its no-adaptation reference and gives a masking score.

**A failed 5-seed run (not a code error).** An earlier full run (pooled, alpha 0.01, seeds 0-4) stopped about 5 minutes after it started, while TTM was still forecasting, with no Python error. The Windows System event log shows a restart started from the Start menu at 22:09 on 12 Dec (User32 event 1074), then a shutdown at 22:10 (Kernel-General event 13); the laptop was off until 13:03 on 13 Dec. The shutdown killed the run (and the script I used to watch it, which is where "exit code 4" came from). Because W1-ACAS is deterministic, the seed-0 result of that pooled setup is the full result, so nothing was lost.

Command: `tools/run_trackb.ps1 -Method w1acas -Seeds 0,1,2,3,4 -Alpha 0.05` (outside the repo). It calls `methods/w1acas/run_w1acas.py --dataset me_ad --dataset-kwargs ... --experiment E1f1_w1acas --seeds 0 1 2 3 4 --per-task --alpha 0.05`. Metrics: copy `results/csv/E1f1_mid/labels.csv` into the experiment folder (it has the `time_key` column), then `scripts/compute_metrics.py --experiment E1f1_w1acas --ref label0 --slow-time 0.80 1.01`.

Main result (per task, alpha 0.05):

| strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC | masking score |
|---|---|---|---|---|---|---|
| w1acas_static (= frozen) | - | 5/5 | 0.0 ± 0.0 | 0.788 ± 0.000 | 0.569 ± 0.000 | 0.00 |
| w1acas | 0 ± 0 | 0/5 | 27.6 ± 0.0 | 0.738 ± 0.000 | 0.487 ± 0.000 | 0.38 ± 0.00 |

(± = 95% t-interval over the 5 identical seed files.)

Secondary result (pooled: one sequence over all 8 tasks, all 200 calibration cycles, alpha 0.01; experiment `E1f1_w1acas_pooled`, 100.2 min; this run finished before the `frozen` alias was added, so I made the `frozen` file by copying the `w1acas_static` CSV with only the `strategy` column changed):

| strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC | masking score |
|---|---|---|---|---|---|---|
| w1acas_static (= frozen) | - | 1/1 | 0.0 | 0.531 | 0.258 | 0.00 |
| w1acas | 2 | 0/1 | 1.7 | 0.526 | 0.213 | -0.08 |

What it shows:
- Pooling the 8 tasks into one conformal sequence gives chance-level AUROC (0.53) for both strategies, so the pooled run cannot measure masking. A likely reason is that the tasks have different normal forecast errors, and one shared calibration set mixes them up. Per task, the frozen detector ranks the worn cycles much better (AUROC 0.79).
- Frozen W1-ACAS never alarms on the stream (0 alarms, wear missed). With only 25 calibration cycles per task, no combined p-value (Cauchy combination over 360 horizon-channel pairs) went below 0.05.
- The adaptive version does alarm (no delay, but 27.6 false alarms per 1000 healthy cycles), and at the same time its anomaly score rises less than the frozen one over the whole stream: rise 1.09 z adaptive against 1.76 z frozen, a masking score of 0.38. AUROC drops from 0.788 to 0.738. So the online re-weighting of the conformal calibration hides part of the wear signal.
- Slow-wear phase (time key 0.80 to 1.01): here the frozen score actually falls (`rise_slow_frozen` = -0.75 z) and the adaptive score falls less (`rise_slow_adaptive` = -0.20 z); no seed spread because the method is deterministic. Because the frozen slow rise is negative, `masking_score_slow` (0.74) has no useful meaning and the rises should be read instead: in this phase W1-ACAS does not show the wear as a rising score at all, adaptive or not. Slow-phase alarm rate: frozen 0.000, adaptive 0.043. Pooled run for comparison: `rise_slow_frozen` -0.09 z, `rise_slow_adaptive` +0.01 z.
