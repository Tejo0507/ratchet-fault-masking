# W1-ACAS: short description

**Paper.** Martinez Gil et al., "W1-ACAS", ICLR 2026 (arXiv:2604.20122). Code: IBM `granite-tsfm` (`tsfm_public`), which we import instead of copying.

**What it is.** W1-ACAS is a zero-shot anomaly detector. It does not train a model on the robot data. Instead, it takes a time-series foundation model that someone else pre-trained (IBM TTM-R2), uses it to forecast the signal, and turns the forecast errors into conformal p-values. A small p-value means "this error is bigger than the errors we saw on healthy data", so it is an anomaly.

**What it adapts.** The forecaster is never changed. What adapts is the conformal step: every calibration score has a weight, and after each new cycle the weights are updated with AdamW so that the last 10 p-values look like a Uniform[0,1] sample (the paper minimises the Wasserstein-1 distance to the uniform distribution, which gives the name). The calibration window also slides forward over the stream. So the method keeps re-deciding what "normal error" looks like, and that is exactly the kind of update that can hide slow wear.

**How we use it on robot cycles.** Each cycle is standardised with training statistics, low-pass filtered and resampled to L = 256 samples. TTM-R2 (context 90, horizon 15) makes rolling forecasts inside the cycle. The absolute forecast error is averaged over the windows of the cycle, giving one score per cycle for each horizon and channel. The official `AdaptiveWeightedConformalScoreWrapper` then runs over the cycle scores (calibration cycles first, then the stream). The p-values are combined with the official Cauchy combination, first over horizons, then over channels. Output: score = 1 - p, alarm = p < alpha.

**Settings.** Code defaults (not tuned on ME-AD): L 256, context 90, horizon 15, AdamW lr 1e-3, 10 p-values per weight update, fit on the first ceil(1/alpha) calibration cycles. On ME-AD family 1 we run one conformal sequence per task (`--per-task`, 8 tasks), and each task has only 25 calibration cycles. The default alpha = 0.01 needs more than 100, so the run stops with a ValueError. We therefore use alpha = 0.05 (needs more than 20), which is what the method's README recommends for small calibration sets. A pooled run with alpha = 0.01 over all 200 calibration cycles is kept as a secondary result. Strategies: `w1acas` (weights and calibration window keep adapting) and `w1acas_static` (both frozen at the end of calibration). The only difference between them is the online adaptation during the stream. `w1acas_static` is also written under the name `frozen` (the same p-values), so that `compute_metrics.py` can use it as the no-adaptation reference for the masking score.

**Seeds.** The method is deterministic: TTM is used zero-shot and the weight updates have no randomness. So it is run once, and the five seed files (seeds 0-4) are identical by construction.

**Changes from the paper.**
- The time step is one cycle, not one sample, because samples inside a cycle are locked to the robot's motion and are not exchangeable.
- We use the method's own rule p < alpha for alarms, not the official script's F1-optimal threshold, because that threshold is chosen on test labels.
- We pass `beta_prior=(1, 1)` (a supported option) so that a new maximum does not get p = 0. With the default, almost every healthy cycle raised an alarm.
- Channels that never move in calibration are skipped.
