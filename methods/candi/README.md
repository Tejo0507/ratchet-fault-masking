# CANDI on per-cycle robot streams

CANDI is "Curated test-time adaptation for multivariate time-series anomaly detection" (Kim, Mok, Lee, Shin & Yoon, AAAI 2026, arXiv:2604.01845).

The code is adapted from `external/CANDI/TSB-AD/TSB_AD/models/CANDI.py`, the self-contained version of the method. It also inlines the attention layers from `TSB_AD/layers/`. The licence is "Modified MIT (Non-Commercial with Permission)", copied here as `LICENSE_CANDI`: free for academic use, but commercial use needs written permission. The TSB-AD layers are Apache-2.0. The official code was read, never run. The vendored module is a faithful port, not a reimplementation from the paper.

Files:
- `candi_model.py`: the vendored MLP backbone, the SANA module and the attention layers.
- `candi_cycle.py`: windowing, training, calibration, curation and the per-cycle loop.
- `run_candi.py`: the command-line entry point. Every `CANDIConfig` field is also a flag.

## What CANDI updates, and on which samples

- **Backbone.** A window MLP autoencoder (encoder `LC -> LC/2 -> LC/4 -> latent`, mirrored decoder). It is trained once on healthy training cycles and then **frozen**.
- **What is updated.** Only two small added modules, `sana_in` and `sana_out` (SANA). The model then computes `x' = x + sana_in(x)`, `r = AE(x')`, and `recon = r - sana_out(r)`. Each SANA module has:
  - a per-channel temporal convolution,
  - one self-attention layer across channels,
  - a per-channel projection, scaled by a learnable per-channel gate `tanh(g)`.

  The modules are updated with plain SGD on the MSE between `recon` and `x`.
- **Which samples.** The unit is a window. The reference sets and the Mahalanobis metric come from healthy calibration windows:
  1. **Hard references:** the 5 % highest-scoring calibration windows. These are known false positives.
  2. **Moderate references:** calibration windows scoring between Q1 and Q3.
  3. **Metric:** the Mahalanobis metric of the L2-normalised latents.

  A test window is used for adaptation only if one of these holds:
  - **hard:** its score is above the window threshold `tau` AND it lies within `chi2.ppf(0.05, df=latent)` (squared distance) of ANY hard reference. In other words, it is flagged but looks like a known false positive.
  - **moderate:** its score is below `tau` AND it lies near ANY moderate reference.

  A flagged window that is not near a known false positive is never learned. This is the curation step, and the property under test in our paper. Slow wear moves windows gradually, so each new window can still be "near" a reference or "below tau", and so be absorbed.
- **When.** Hard and moderate windows go into separate buffers. Each buffer triggers `tta_steps` SGD steps once it holds at least 16 windows, and is then cleared.

## Mapping to per-cycle streaming

- **Windows.** Each cycle is scaled with the training-only scaler (`fmask.data.common.fit_scaler`) and optionally decimated (`--decimate`, use 4 for ME-AD at about 280 Hz). It is then cut into windows of `L=50` with stride 10.
- **Cycle score** = mean of the top 10 % window scores (`--cycle-agg top10`, alternatives `mean` and `max`).
- **Order within a step.** One stream step is one cycle. CANDI's batch of 256 consecutive windows becomes the cycle's roughly 100 windows. The cycle is scored first, and the alarm is decided first. Only then are its windows curated and buffered, and an update runs if a buffer is full. This keeps the stream causal, as in the official loop.
- **Two thresholds:**
  - **Window threshold `tau`** (curation only): CANDI's own rule, the `(100 - anomaly_ratio)` = 95th percentile of window scores. We compute it on the calibration windows, as in the main repo. TSB-AD uses training windows.
  - **Cycle alarm threshold:** the docs/data_format.md rule, the 99th percentile of calibration cycle scores. It is fixed for the whole stream. CANDI also keeps its threshold fixed.
- **Training.** AdamW at 1e-3, batch 256, at most 50 epochs. Early stopping (patience 5) uses the last 20 % of the training cycles, as TSB-AD's `valid_size=0.2` does. The calibration cycles are not used for training. They play the role of CANDI's validation set (reference sets and thresholds).
- **Strategies:**
  - `candi`: the full method.
  - `candi_static`: the same trained backbone, with no SANA and no adaptation. It isolates the effect of adaptation.
- **Per-task option.** `--per-task` gives each `task_id` its own scaler, backbone, SANA, references and thresholds (for ME-AD's 7 tasks).
- **Output.** CSVs follow docs/data_format.md, with `method=candi` and `detector=mlp`. The seed controls the AE initialisation, the minibatch order, the SANA initialisation and the reference subsampling.

## Hyper-parameters

These follow TSB-AD `HP_list.py:122` and `run_CANDI`: `win_size=50`, `ttlr=0.01` (plain SGD), `tta_steps=5`, `gating_init=0.5`, `batch_size=256`, `latent_dim=64`, `anomaly_ratio=5`, `min_samples=16`.

## Deviations from the official code, and why

1. **SANA size.** `d_model = d_ff = 128` instead of 512, to fit a 6 GB GPU. `n_heads=8` and `e_layers=1` are unchanged.
2. **Stride.** The stride is 10, not 1. This gives about 100 windows per voraus cycle. The update rate stays about one update per buffer per cycle, close to the official one per 256 time steps.
3. **Calibration model.** Calibration is done with the model as deployed. SANA is attached at a nonzero, random initial residual (gating 0.5), and the reference sets and both thresholds are computed with SANA attached and not yet trained. Officially the reference sets come from the bare backbone, while the stream is scored with SANA attached. That mismatch would raise every stream score at the start, independent of any fault, and make CANDI look worse for a mechanical reason.
4. **Reference sets.** Each is capped at 2000 windows (random subsample, seeded). Mahalanobis distances are computed by whitening plus `cdist`, which is exact and avoids the official `B x n_ref x d` tensor.
5. **Covariance.**
   - `--cov auto` uses the official `pinv` of the sample covariance when there are at least 10·d calibration windows.
   - Otherwise it uses Ledoit-Wolf shrinkage, because the sample covariance is rank-deficient and the chi-square radius would be arbitrary.
   - `--cov pinv` and `--cov ledoit_wolf` force one choice.
6. **Small calibration sets.** `topk` is at least 1. Officially, `topk = 0` silently selects all windows.
7. **Training details:**
   - Early stopping uses the mean validation MSE over all batches, not only the last batch.
   - The best weights are restored.
   - Data use the training-only scaler, not TSB-AD's per-array re-normalisation (which also normalises test data with test statistics).
   - There are no labels anywhere.

## Smoke test (voraus-AD, ramp on torque/current channels, onset at stream cycle 100, seeds 0-4)

RESULTS_PLACEHOLDER
