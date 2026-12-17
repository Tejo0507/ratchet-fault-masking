# M2N2 (own reimplementation)

Kim, Park & Choo, "When Model Meets New Normals: Test-time Adaptation for
Unsupervised Time-series Anomaly Detection", AAAI 2024, arXiv:2312.11976.

The official code (`external/M2N2`) has no licence, so this folder is a clean
reimplementation written from the paper. No code was copied. We followed the
logic of these parts:

| Our code | Followed |
|---|---|
| `m2n2_model.py:EMADetrender` | `models/Normalizer.py:Detrender` |
| `m2n2_model.py:M2N2MLP` | `models/MLP.py:MLP`, `Encoder`, `Decoder` |
| `m2n2_cycle.py:train_model` | `Exp/MLP.py:MLP_Trainer.train` (AdamW, MSE, no detrender update) |
| `m2n2_cycle.py:_stream_pass` | `Exp/MLP.py:MLP_Tester.online` |
| threshold from a quantile of normal scores | `Exp/Tester.py:infer` (`q` thresholding) |

## What M2N2 does

**Backbone.** An MLP autoencoder. It reconstructs a short window (`window` time
steps x C channels). The anomaly score of a time step is the squared
reconstruction error, averaged over the channels.

**Detrending (what is removed).** The model keeps a running mean `m` for each
input channel. It is an exponential moving average:
`m <- gamma * m + (1 - gamma) * mean(window)`. The model encodes `x - m` and
adds `m` back to its output. A slow level change in a channel therefore moves
`m` and is not counted as a reconstruction error. The detrender is updated
before each window is scored, it uses no labels and no gradients, and it starts
at zero, because the inputs are standardised with the training statistics.

**Test-time update (what is learned, and on which samples).** After a window
is scored, M2N2 runs one plain SGD step (no momentum, learning rate `ttlr`) on
**all** autoencoder weights. The loss is the mean reconstruction error over the
time steps whose score is **below** the threshold `tau_w`. These are the
"new normals". Time steps at or above `tau_w` are masked out of the loss. There
is no other filter, so a fault that stays below `tau_w` gets learned as
normal.

## Mapping to per-cycle streaming

1. Each cycle is standardised with the training scaler, resampled to `L = 256`
   steps and cut into 32 non-overlapping windows of 8 steps. The stride equals
   the window, as in the original `eval_stride`.
2. The autoencoder is trained offline on the training cycles' windows (30
   epochs, AdamW, lr 1e-3, latent 16, about 0.1 M parameters, CPU).
3. **Calibration pass.** The weights are frozen and the detrender runs from
   zero over the healthy calibration cycles. This gives two thresholds:
   - `tau_w`: the 99th percentile of the calibration time-step scores. It is
     used only to choose which points are new normals for the update. The
     original uses a quantile of train scores (`q95` by default), so we use
     the calibration data instead, as `docs/data_format.md` asks.
   - `tau_c`: the 99th percentile of the calibration **cycle** scores. It
     sets the alarm (`docs/data_format.md` convention; M2N2 has no rule of its own).
     Both thresholds stay fixed. M2N2 adapts the model, not the threshold.
4. **Stream.** The detrender state carries on from the end of calibration. In
   the default `--unit window` mode, each window of each cycle runs the
   original loop in order: update the detrender, score the window, then take
   one SGD step on its below-`tau_w` points. One cycle is therefore 32 steps.
   `--unit cycle` instead batches all of a cycle's windows into one step. It
   uses an EMA factor of `gamma ** 32`, so the decay per cycle is the same.
5. **Cycle score** (state aggregation) is the mean of the cycle's time-step
   scores (`--agg max` is also available). An alarm is raised when the score
   is greater than `tau_c`. The score is computed before the update, so the
   loop is causal.

Defaults: `gamma = 0.99` and `ttlr = 1e-3`, the paper's defaults. The paper's
scripts tune these per dataset (`gamma` from 0.1 to 0.99999, `ttlr` from 0.005
to 1). Both are command-line flags.

## Strategies

| strategy | detrending | test-time SGD |
|---|---|---|
| `m2n2` | yes | yes (full method) |
| `m2n2_static` | yes | no |
| `m2n2_notrend` | no | yes |

## Run

```
python methods/m2n2/run_m2n2.py --dataset voraus --experiment E1 [--ramp-slope s --ramp-onset n] [--seeds 0 1 2 3 4]
python -m pytest methods/m2n2/test_m2n2.py -q
```

The output goes to
`results/csv/<experiment>/m2n2__mlp__<strategy>__seed<k>.csv` and
`labels.csv`. The dataset is chosen by name with `fmask.stream.load_dataset`
(`voraus`, `nist`, `me_ad`).
