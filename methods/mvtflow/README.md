# MVT-Flow on a cycle stream

MVT-Flow is the normalising-flow detector published with the voraus-AD dataset
(Brockmann et al., "voraus-AD: A New Dataset for Anomaly Detection in Robot
Applications", IEEE T-RO 2024, doi:10.1109/TRO.2023.3332224). Official code:
https://github.com/vorausrobotik/voraus-ad-dataset (commit a91a86a). The model
code here is a port of that code. The original code is under the MIT licence; its
notice is in `LICENSE_voraus-ad_MIT.txt`. The voraus-AD dataset itself is
CC BY-NC-SA 4.0.

## What the flow models

A whole robot cycle is one sample: a matrix of C signals by L time steps. The
flow is an invertible network that maps this matrix to a matrix `z` of the same
size. It is trained so that, for healthy cycles, `z` looks like independent
standard-normal noise. So the flow learns the joint distribution of all signals
over the whole cycle. The network is 4 blocks. Each block randomly permutes the
channels, then applies an affine coupling: one half of the channels is scaled
and shifted by amounts that a small 1-D convolution over time computes from the
other half (kernel 13, dilation 2, hidden width 2C, soft-clamped scale, clamp
1.2). All operations are over time, so the network has no fixed-length layer.

## How a cycle gets a score

1. Keep every n-th sample (`--frequency-divider`, official value 1, so no
   resampling).
2. Standardise each channel with the mean and std of the training cycles.
3. Pad with zeros at the end to L = the length of the longest training cycle.
   Crop cycles that are longer than L.
4. Run the flow. The negative log-likelihood (NLL) at time step t is
   `0.5*||z_t||^2 - log|det J|_t`.
5. Score = the mean NLL over the cycle's real (unpadded) time steps, divided by
   C. This is NLL per value, so cycles of different length can be compared
   (ME-AD: 204-1851 samples). The official score is the sum over the full
   padded window (`--score-norm sum`). Both are reported in the sudden-anomaly
   check below.

Alarm: score above the 99th percentile of the calibration-cycle scores of the
model as first trained. The threshold stays fixed for the whole stream.

## Strategies

* `frozen`: train once on the training cycles, never update. This is how the
  paper uses the method.
* `finetune`: the same convention as `src/fmask/strategies/adaptive.py`. Score
  the stream in chunks of N = 20 cycles. After each chunk, fine-tune all
  weights on the most recent W = 100 stream cycles (no labels) for 3 epochs,
  Adam, lr 1e-4.

## Changes made for the port

* FrEIA is not used. The official net is a simple chain (permute, coupling,
  permute, coupling, ...), so `mvtflow_model.py` re-implements `PermuteRandom`
  and the coupling block, following FrEIA's code (commit 14484f1, MIT) and the
  official `coupling_layers.py`. The maths is the same: the same split, the
  same ATAN soft clamp `0.636*atan`, and the same subnet. `test_mvtflow.py`
  checks that the flow inverts exactly and that its log-determinant matches an
  autograd Jacobian.
* The log-determinant is returned per time step, so the score can exclude
  padding. Summed over time, it equals the official value.
* The subnet's input and output widths come from the coupling split. For an
  even channel count this is identical to the official subnet. It also allows
  an odd channel count, which the official code does not support.
* The code runs on torch 2.x. No new packages were installed.

## Settings, and differences from the official ones

Official settings are used: 70 epochs, batch 32, Adam lr 8e-4, MultiStepLR at
epochs 11 and 61 with gamma 0.1, 4 coupling blocks, clamp 1.2, scale 2, no
hidden layers, kernel 13 and dilation 2. The training loss is the official
`get_loss`. It uses `sum z^2` without the factor 0.5, as in the original code;
the score uses 0.5. The model is small and fits the 6 GB GPU without any
reduction.

Differences:
* Model selection: the official script prints the test AUROC after every
  epoch. Here the last epoch is always used, so the test set is never used to
  choose a model.
* Seeds 0-4 instead of the official seed 177. The channel permutations are
  drawn from the seed with numpy's `default_rng`.
* Data: in stream mode, the training, calibration and stream cycles come from
  `fmask.stream.load_dataset`. For voraus this is 50/15/35 % of the PRE_A
  normal cycles, split by time, with the loader's 36 default channels. The
  official setup uses all 948 PRE_A cycles and 130 "machine" signals. The
  sudden-anomaly check below uses the official data protocol.
* Cycles longer than L are cropped. The official code meant to crop them, but
  a bug skips the crop for test samples.
* ME-AD: one model is shared by all tasks, with padding to the longest training
  cycle. A model per task (as suggested in METHODS_RECON.md) is not
  implemented.

## Files

* `mvtflow_model.py`: the ported flow.
* `mvtflow_cycle.py`: preprocessing, training, scoring and the two strategies.
* `run_mvtflow.py`: command line. Writes `results/csv/<experiment>/mvtflow__mvtflow__<strategy>__seed<k>.csv`
  and `labels.csv`. `--sudden-check` runs the official voraus-AD evaluation.
* `test_mvtflow.py`: synthetic test, CPU, about 15 s.

```
python methods/mvtflow/run_mvtflow.py --sudden-check --channels machine --seeds 0
python methods/mvtflow/run_mvtflow.py --dataset voraus --experiment smoke_voraus_mvtflow/slope0.001 --ramp-slope 0.001 --ramp-onset 100 --seeds 0
python scripts/compute_metrics.py --experiment smoke_voraus_mvtflow/slope0.001
```

## Smoke results (voraus-AD, seed 0)

**Official sudden-anomaly check** (`sudden_check.log`). The model was trained on
all 948 PRE_A cycles and scored on the 1174 other samples (755 anomalies). The
table gives the mean AUROC over the 12 categories, from the last epoch. The
paper reports about 0.93.

| channels | official score (sum) | length-normalised score |
|---|---|---|
| 130 machine signals (official) | **0.943** | 0.899 |
| 36 loader default channels | 0.901 | 0.885 |

The port reproduces the paper's result, with one seed (0) only. The
length-normalised score is about 0.04 lower on voraus. The official sum adds up
NLL over the padded window, so it also reacts to a change in cycle duration,
and that change is itself a symptom of several anomalies (collisions,
can weight). We still use the normalised score for streams, because ME-AD cycle
lengths differ by design. The weakest categories are COLLISION_CARTON,
COLLISION_CABLE and CAN_WEIGHT (0.73-0.80). This run was made before the
padding change for determinism (see below). That change gives the same output;
`test_mvtflow.py` checks this.

**Ramp streams** (36 channels; train/calib/stream 474/142/332; onset at cycle 100;
`results/metrics/smoke_voraus_mvtflow/`):

| slope | strategy | detection delay | false alarms /1000 before onset | AUROC | masking score |
|---|---|---|---|---|---|
| 0.001 | frozen | 36 | 0 | 0.970 | 0.00 |
| 0.001 | finetune | 8 | 560 | 0.708 | 0.985 |
| 0.005 | frozen | 8 | 0 | 0.990 | 0.00 |
| 0.005 | finetune | 6 | 560 | 0.977 | 0.994 |

The `finetune` strategy with the shared convention does not work well for this
flow. After the first update, which uses only 20 cycles at lr 1e-4 with a new
Adam optimizer, the healthy NLL rises by about 0.15-0.2 per value, above the
fixed calibration threshold. So the short delay comes from constant alarms, not
from better detection. These numbers should not be read as "finetune detects
earlier". Possible fixes, none applied here: recalibrate the threshold after
each update, or use a smaller lr.

**Runtime** (RTX GPU with 6 GB): training takes about 31-34 s (70 epochs, 474
cycles x 36 channels x 1164 steps). Stream scoring: frozen about 0.5 s per 1000
cycles; finetune about 15.5 s per 1000 cycles. The 130-channel official check
took 110 min to train. This is unexplained and was not investigated. The
36-channel check took 71 s.

Determinism: the CUDA backward of replicate padding is non-deterministic, so at
first the same seed gave different models. The padding is now done by
expand+cat (same maths), with deterministic cuDNN. The same seed now gives the
same model, so frozen and finetune share an identical starting model.
