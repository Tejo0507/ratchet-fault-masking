# CANDI: short description

**Paper.** Kim, Mok, Lee, Shin and Yoon, "CANDI: Curated test-time adaptation for multivariate time-series anomaly detection", AAAI 2026 (arXiv:2604.01845). The code here is a port of the official TSB-AD version (`TSB_AD/models/CANDI.py`), licence "Modified MIT (Non-Commercial with Permission)", copied as `LICENSE_CANDI`.

**What it is.** CANDI is a test-time adaptation method for anomaly detection. A window autoencoder (an MLP) is trained on healthy data and then frozen. Two small extra modules (SANA, one at the input and one at the output) are added around it, and only these are updated during the stream, with plain SGD on the reconstruction error.

**What it adapts, and on what.** The point of CANDI is that it is careful about which windows it learns from ("curation"). From healthy calibration windows it builds two reference sets: the top 5 % scoring windows (known false positives) and the windows between Q1 and Q3 (typical windows). A new window is used for learning only if (a) it is flagged but lies close (Mahalanobis distance, chi-square radius) to a known false positive, or (b) it is not flagged and lies close to a typical window. A flagged window that looks new is never learned. This is exactly the guard our paper tests: slow wear moves the windows a little at a time, so each new window can still look "close" to a reference and get absorbed.

**How we use it on robot cycles.** Each cycle is scaled with the training statistics, decimated 4x (ME-AD is about 280 Hz) and cut into windows of 50 samples with stride 10. The cycle score is the mean of the top 10 % window scores. Each cycle is scored and the alarm is decided first; only then are its windows curated and maybe used for an update (5 SGD steps once a buffer holds 16 windows). Alarm threshold = 99th percentile of the calibration cycle scores, fixed for the whole stream. With `--per-task`, each of the 8 ME-AD family-1 tasks has its own scaler, backbone, SANA, references and thresholds (25 calibration cycles per task, CANDI needs at least 1).

**Settings (code defaults, not tuned on ME-AD).** win 50, stride 10, latent 64, batch 256, at most 50 epochs with early stopping (patience 5), AdamW lr 1e-3 for training, test-time SGD lr 0.01, 5 steps, gating init 0.5, anomaly ratio 5 %, SANA d_model = d_ff = 128, 8 heads. Two strategies: `candi` (full method) and `candi_static` (same trained backbone, no SANA, no adaptation). Seeds 0-4; the seed sets the autoencoder initialisation, the batch order, the SANA initialisation and the reference subsampling. Runs on the GPU.

**Changes from the official code.**
- SANA is smaller (128 instead of 512) to fit a small GPU, and the window stride is 10 instead of 1.
- References and thresholds are computed with SANA already attached (as deployed), so stream scores do not jump at the start for a purely mechanical reason.
- Reference sets are capped at 2000 windows; Ledoit-Wolf covariance is used when there are too few calibration windows for the plain pseudo-inverse.
- No labels are used anywhere, and early stopping uses the last 20 % of the training cycles, never the calibration or stream cycles.
