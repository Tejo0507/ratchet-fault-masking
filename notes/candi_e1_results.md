# CANDI on ME-AD family 1 (Track B, issue #10)

Run on 13 Dec 2026 on my laptop (RTX 5050 Laptop GPU, CUDA), ME-AD family 1 stream (ops 1050-1053 and 1100-1103, `labels="dataset_mid"`, `n_stream_healthy=25`, `order="counter"`), so it is the same stream as the main E1f1 results. The loader printed `train 160 calib 200 stream 15580`. CANDI is used with the default settings in `methods/candi/candi_cycle.py` (window 50, stride 10, latent 64, test-time SGD lr 0.01, 5 steps, SANA 128) with `--decimate 4 --per-task`, so each of the 8 tasks has its own scaler, backbone, SANA, references and thresholds (25 calibration cycles per task; CANDI needs at least 1, so per-task worked). Two strategies, `candi` (full method) and `candi_static` (same trained backbone, no SANA, no adaptation), seeds 0-4. Alarm threshold = 99th percentile of the calibration cycle scores. There were 10 runs and none failed. Seed 0 took 23.2 min (sharing the GPU with the W1-ACAS run); seeds 1-4 ran as two parallel GPU processes (seeds 1,2 and seeds 3,4) and took 52.1 and 53.2 min. Peak GPU memory was 780 MB per process. I did not change any setting or the batch size.

Command: `tools/run_trackb.ps1 -Method candi` (outside the repo). It calls `methods/candi/run_candi.py --dataset me_ad --dataset-kwargs ... --experiment E1f1_candi --decimate 4 --per-task --skip-existing`. Metrics: copy `results/csv/E1f1_mid/labels.csv` into the experiment folder (it has the `time_key` column), then `scripts/compute_metrics.py --experiment E1f1_candi --ref label0 --slow-time 0.80 1.01`.

Frozen reference: CANDI has no strategy called `frozen`, so `compute_metrics.py` would give no masking score. `candi_static` is a true frozen baseline (the same trained backbone, never updated), so before computing metrics I copied its CSVs under the strategy name `frozen` (same scores and alarms, only the `strategy` column changed). No code was changed for this.

| strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC | masking score |
|---|---|---|---|---|---|---|
| candi_static (= frozen) | 0 ± 0 | 0/5 | 624.1 ± 10.2 | 0.997 ± 0.002 | 0.961 ± 0.005 | 0.00 |
| candi | 2 ± 0 | 0/5 | 1.0 ± 0.0 | 0.918 ± 0.021 | 0.800 ± 0.054 | 0.19 ± 0.04 |

(± = 95% t-interval over 5 seeds.)

What it shows:
- Frozen CANDI ranks the worn cycles almost perfectly (AUROC 0.997) but its fixed threshold is far too low for the stream: it alarms on 624 of every 1000 healthy cycles. The 25 calibration cycles per task do not cover how much the healthy stream cycles vary.
- With adaptation, CANDI cuts false alarms to 1.0 per 1000 and still catches the wear in every seed (2 cycles delay, 0/5 missed). But the price is that the anomaly score rises less: over the whole stream the rise is 3.95 z adaptive against 4.87 z frozen, a masking score of 0.19 ± 0.04 (seed range 0.15 to 0.23). AUROC drops from 0.997 to 0.918.
- So CANDI's curation step (only learn from windows that look like known false positives or typical windows) does not fully protect against masking. Part of the wear signal is absorbed.
- Slow-wear phase (time key 0.80 to 1.01): the frozen score rises +0.40 z (seed range 0.38 to 0.43), the adaptive score only +0.23 z (0.22 to 0.25). `masking_score_slow` = 0.42 ± 0.03, so adaptation hides about 40 % of the slow rise, more than over the whole stream. Slow-phase alarm rate: frozen 0.856, candi 0.027.
