# MVT-Flow on ME-AD family 1 (Track B, issue #9)

Run on 12 Dec 2026 on Tejo's machine (RTX 4050), ME-AD family 1 stream (ops 1050-1103, `labels="dataset_mid"`, `n_stream_healthy=25`, `order="counter"`), so it is the same stream as the main E1f1 results. MVT-Flow is used with the official settings (70 epochs, `frequency_divider=1`, 24 channels, L = 1836) and two strategies, frozen and finetune, with seeds 0-4. Threshold = 99th percentile of the calibration scores. There were 10 runs and none failed. Each frozen seed took about 0.5 min and each finetune seed about 3.5 min.

Command: `tools/run_mvtflow_e1.ps1` (outside the repo). It calls `methods/mvtflow/run_mvtflow.py --dataset me_ad --dataset-kwargs ... --experiment E1f1_mvtflow`. Metrics: `scripts/compute_metrics.py --experiment E1f1_mvtflow`.

| strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC | masking score |
|---|---|---|---|---|---|---|
| frozen | 0 ± 0 | 0/5 | 92.5 ± 16.6 | 0.763 ± 0.039 | 0.353 ± 0.083 | 0.00 |
| finetune | - | 5/5 | 0.1 ± 0.1 | 0.313 ± 0.024 | 0.051 ± 0.002 | 1.53 ± 0.25 |

(± = 95% t-interval over 5 seeds.)

What it shows:
- The same masking pattern as our own autoencoder. Frozen MVT-Flow catches the wear at once but raises many false alarms (92.5 per 1000 cycles, against 77 for the frozen AE). Finetuned MVT-Flow misses the wear in all 5 seeds.
- With finetuning, AUROC falls below 0.5 (0.31). The updated flow scores the worn cycles as *more* normal than the healthy ones. The masking score is above 1 (1.53), so the anomaly score falls as the wear grows, just as for finetuned AE and VAE.
- So masking is not specific to our detectors. It also happens with a published state-of-the-art method for robot data (the voraus-AD authors' own model).
- `masking_score_slow` is empty because the frozen slow-phase rise is too small to divide by on this stream (see `e1_protocol.md`).
