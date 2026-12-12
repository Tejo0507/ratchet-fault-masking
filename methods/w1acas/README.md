# W1-ACAS on robot cycles

Adaptation of W1-ACAS (Martinez Gil et al., ICLR 2026, arXiv:2604.20122) to the
fault-masking cycle stream. W1-ACAS = a frozen, zero-shot time-series foundation
model forecaster (IBM TTM-R2) + conformal p-values whose calibration weights are
re-learned online so that recent p-values look Uniform[0,1] (Wasserstein-1 objective).

Files: `w1acas_cycle.py` (method), `run_w1acas.py` (CLI, writes SPEC.md CSVs).

## What the method does here, in plain English

1. **Pre-processing.** Each cycle is standardised with per-channel statistics from the
   training cycles (`fmask.data.common.fit_scaler`). It is then low-pass filtered
   (moving average of width ceil(T/L)) and resampled to L = 256 samples. voraus-AD
   (about 1080 samples per cycle) is decimated about 4x. ME-AD (800-1700 samples at
   280 Hz) is decimated 3-7x.
2. **Forecaster (frozen).** TTM-R2 is loaded the way the official
   `forecasters/granite_tsfm_forecaster.py` does it (`get_model(ckpt, context_length=90,
   prediction_length=15)`, no scaling, frequency token from `TimeSeriesPreprocessor` on an
   integer timestamp). It is never trained or fine-tuned. Inside every cycle it makes
   rolling forecasts with stride 1: context 90, horizon 15, every channel
   (TTM is channel-independent). That gives 152 windows per cycle.
3. **Nonconformity per cycle.** For each horizon h and channel f, take the absolute
   forecast error (the official `absolute_error`) and **average it over all rolling
   windows of the cycle**. Result: one nonconformity score per cycle per (h, f).
   We aggregate scores before the conformal step, not p-values after it, because
   conformal p-values need exchangeable scores. Within one cycle the timesteps are
   phase-locked to the trajectory and are not exchangeable. Across healthy cycles
   the scores are close to exchangeable.
4. **Adaptive conformal (official code, unmodified).** For each (h, f), one official
   `AdaptiveWeightedConformalScoreWrapper` processes the cycle-score sequence:
   calibration cycles first, then the stream. It is set up exactly as in
   `w1acas.py:367-401`:
   - `fit` on the first ceil(1/alpha) = 100 calibration cycles. Those in-sample p-values are discarded.
   - `predict` runs online over the remaining calibration cycles and then the stream.
     Each cycle's p-value is computed before the weights are updated.
   - After each cycle, AdamW updates the weights to minimise the W1 distance between the
     last 10 p-values and Uniform[0,1]. The update uses lr 1e-3, n_batch_update 10,
     the proximity prior, a projection onto the box/L1 constraint, and a window of
     min(max(100+H, N), 5000).
5. **Combination.** p-values are combined with the official `cauchy_combination_2d`:
   first across the 15 horizons, then across channels. These are the defaults in
   `main_acas_w1.py:54,61`.
6. **Output.** `score = 1 - p_cycle` (`main_acas_w1.py:235`). `alarm = p_cycle < alpha`
   with alpha = 0.01, the method's own rule. We do **not** use the official script's
   F1-optimal threshold, because it is tuned on test labels (`main_acas_w1.py:240`).

### Variants (column `strategy`)
- `w1acas`: as above. The weights keep adapting and the calibration window keeps sliding over the stream.
- `w1acas_static`: identical up to the end of the calibration cycles, including the
  online W1 updates over calibration cycles 101-142. After that, **both the weights and the
  calibration set are frozen**, and every stream p-value comes from the official
  `get_beta` against that fixed weighted calibration set. The only difference between
  the two variants is therefore the online adaptation during the stream.

## Faithfulness notes / deviations
- The official conformal code is imported from the installed `tsfm_public` package
  (granite-tsfm 0.3.12), not copied. Lines followed: `w1acas.py:183-443` (parameter logic,
  window size L333-337, wrapper construction L367-380, fit/predict L387-399, Cauchy
  aggregation L403-439), `conformal.py:1839-2137` (wrapper), `conformal.py:2139` (`get_beta`).
  `run_w1acas.py --check-official` compares our call sequence with the official
  `get_forecast_conformal_adaptive_online_score` on synthetic scores.
- **Time step = cycle, not sample.** The official method gives one p-value per sample of
  one long series. Here the conformal stream runs over cycles, and the forecaster runs
  inside each cycle. Per-sample p-values within a cycle are not computed (see point 3).
  `align_forecast` is therefore not needed: the score of each horizon is already a cycle mean.
- The calibration prefix is the SPEC.md `calib` split. Training cycles are used only for
  the scaler, because TTM is zero-shot. alpha = 0.01 needs more than 100 calibration
  cycles per conformal sequence. Use `--alpha 0.05` (more than 20) if a task has fewer.
- (h, f) pairs whose calibration scores are constant (channels that never move) are
  skipped and left as NaN p-values. The official `get_beta` uses `<=`, so a tie gives
  p = 0 and would raise an alarm on every cycle. Cauchy's `nanmean` ignores the NaNs.
- **p-value prior (deliberate deviation).** We pass `beta_prior=(1, 1)` to the official
  `fit` / `predict` / `get_beta`. This is a supported argument; the official code itself uses
  it for the signed `error` score (`w1acas.py:352`). The default for `absolute_error` is
  (1, 0), which gives p = #{s_j > s_t}/(n+1). That p is exactly 0 for any new maximum.
  With hundreds of (h, f) pairs, Cauchy-combined, some pair almost always hits p = 0. In our
  first smoke run this alarmed on 59 % (adaptive) and 64 % (static) of the healthy pre-onset
  cycles. (1, 1) gives the standard conservative p = (#{s_j > s_t}+1)/(n+2). The W1 weight
  objective is unchanged: it calls `get_beta` with its own default.
  `run_w1acas.py --check-official` runs with the official prior and matches the official
  function exactly (max |dp| = 0).
- **Conformal layer on CPU.** The official wrapper places its tensors on CUDA when CUDA is
  available. For these tiny tensors that took about 70 ms per update, against about 2 ms on
  CPU. The (h, f) sequences are independent, so they run in 4 CPU worker processes with
  CUDA hidden. The code is the same unmodified official code; only the device differs.
- Official quirk kept on purpose: `w1acas.py` passes `"n_epochs"` in `weighting_params`, but
  the wrapper reads `"epochs"` (default 2). So, like the official script, it runs 2 AdamW
  steps per update.
- Anti-aliasing (moving average) is our addition. TTM itself is not modified.
- `--per-task` (intended for ME-AD, 7 tasks) gives each task_id its own scaler and its own
  conformal sequence. By default everything is pooled. The dataset is chosen by name
  through `fmask.stream.load_dataset` (`voraus`, `nist`, `me_ad`).
- Determinism: frozen TTM and deterministic weight updates mean every seed gives the same scores.
  The CSVs for seeds 0-4 are still written, and they are identical.

## Run
```
set HF_HOME=D:\Robot_Anomaly_Detection\.cache\hf
D:\Robot_Anomaly_Detection\.venv\Scripts\python.exe methods\w1acas\run_w1acas.py --dataset voraus ^
    --experiment smoke_voraus/slope0.005 --ramp-slope 0.005 --ramp-onset 100
python scripts\compute_metrics.py --experiment smoke_voraus/slope0.005
```
(`results/metrics/smoke_voraus/` must exist for the nested experiment name.)
