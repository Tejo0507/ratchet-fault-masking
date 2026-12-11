# MOMENT as a streaming anomaly detector

MOMENT (Goswami et al., ICML 2024, arXiv:2402.03885; pip `momentfm`, MIT) is a
pre-trained time-series foundation model. It is trained to fill in masked
parts of a series. We use it the way the authors' anomaly-detection tutorial
does: feed it a cycle, let it reconstruct the cycle, and call the cycle
anomalous when the reconstruction error is large. The paper's code has no
online adaptation; the `finetune_online` strategy below is our own addition so
that MOMENT can be compared with the other self-updating detectors.

Weights: `AutonLab/MOMENT-1-small` (about 38 M parameters) by default.
`--model AutonLab/MOMENT-1-base` also works (it fits in 6 GB) but must be
downloaded first.

## Files

| file | venv | job |
|---|---|---|
| `run_moment.py` | `.venv` | loads the dataset via `fmask`, adds the optional ramp, scales, resamples, calls the worker, writes SPEC CSVs |
| `moment_worker.py` | `.venv-moment` | loads MOMENT, fine-tunes the head if asked, returns per-cycle errors (.npz) |
| `run_smoke.ps1` | - | voraus-AD smoke test (slopes 0.001 / 0.005, onset 100) + metrics |

The two-process design is needed because `momentfm` pins numpy 1.25 and
transformers 4.33, which clash with the main venv. The data travels as one
.npz file (train / calib / stream arrays) in `.cache\tmp`; scores come back as
another .npz. `HF_HOME` defaults to `D:\Robot_Anomaly_Detection\.cache\hf`, and
the hub is put offline when the weights are already cached.

## From a robot cycle to a score

1. **Scaling.** Every channel is standardised with mean and std from the
   training cycles only (`fmask.data.common.fit_scaler`), never the stream.
2. **Resampling.** MOMENT reads exactly 512 time steps. Every cycle, whatever
   its length or sampling rate, is linearly resampled to 512 steps
   (`common.resample`). No padding is needed, so the input mask is all ones.
   For long cycles (ME-AD at about 280 Hz) this is a down-sampling, which can
   blur very fast transients; slow torque drift is not affected.
3. **Channels.** MOMENT is univariate. A cycle with C channels becomes C
   separate series of length 512, all passed through the same model
   (channels are folded into the batch). This works for any C (voraus-AD,
   ME-AD with 24 channels, NIST). `--channels effort` keeps only the
   torque/current channels.
4. **Error.** For each channel, the mean squared error between input and
   reconstruction over the 512 steps (no masking at test time).
5. **Cycle score.** The mean of the C channel errors (`--worker-args "--agg max"`
   uses the worst channel instead). The per-channel errors are kept in the
   worker output for diagnosis.
6. **Alarm.** Score above the 99th percentile of the calibration-cycle scores
   (SPEC section 3), computed once from the model as first fitted.

The dataset is picked by name (`--dataset voraus|nist|me_ad`, with
`--dataset-kwargs` as JSON) through `fmask.stream.load_dataset`, so ME-AD
works as soon as `src/fmask/data/me_ad.py` exists. Nothing in this folder is
specific to one dataset.

## Two detectors: with and without RevIN

MOMENT normally runs every input window through RevIN: it subtracts the
window's own mean and divides by its own std, and re-applies both to the
output. That is why it generalises across very different series, but it also
means a cycle whose torque has crept up by a constant amount looks, to the
model, exactly like a normal cycle: the level shift is removed before the
model sees it and added back to the reconstruction, so the error barely
changes. Gearbox wear that raises torque slowly is exactly this kind of
change, so a RevIN-based detector can miss it for reasons that have nothing
to do with self-updating.

- `detector=moment`: the standard pipeline with RevIN (main variant, what
  the authors ship).
- `detector=moment_norevin`: RevIN replaced by an identity. Inputs keep the
  fixed training-set scaling from step 1, so an absolute level or scale change
  stays visible to the model and shows up in the error. The price is that the
  pre-trained model now sees inputs that are not normalised per window, which
  it was not trained on, so the zero-shot error is noisier; head fine-tuning
  (below) partly fixes this.

Report both. If `moment` misses a ramp that `moment_norevin` catches, the miss
is caused by the normalisation, not by adaptation.

## Three strategies

| strategy | what is trained | when |
|---|---|---|
| `frozen` | nothing (zero-shot) | never |
| `finetune_head` | reconstruction head only | once, on the training cycles |
| `finetune_online` | reconstruction head only | as `finetune_head`, then every N=20 stream cycles on the last W=100 stream cycles |

- Head fine-tuning follows the paper and tutorial: embedder and transformer
  encoder frozen, 30 % random patch masking, MSE loss, Adam lr 1e-4, 3 epochs,
  batch 128 series.
- `finetune_online` uses the same N=20 / W=100 / 3 epochs / lr 1e-4 as the
  core `finetune` strategy (`src/fmask/strategies/adaptive.py`). Each block of
  20 cycles is scored with the current head before the head is updated on it
  (causal). The window is unlabelled, so once wear starts the head is trained
  on worn cycles; this is the masking mechanism the paper studies.
- The threshold is fixed from the calibration scores of the model as first
  fitted (frozen: pre-trained; the other two: after training-set fine-tuning).
- `frozen` has no randomness; it is computed once and written for every seed.
  Seeds change patch masks and minibatch order for the fine-tuned strategies.

## Output

`results/csv/<experiment>/moment__<detector>__<strategy>__seed<k>.csv` with the
SPEC columns, `labels.csv`, and `moment_perf.txt` (stream runtime per 1000
cycles and peak GPU memory per run; .txt so the metrics script ignores it).

## Usage

```
D:\Robot_Anomaly_Detection\.venv\Scripts\python.exe methods\moment\run_moment.py `
    --dataset me_ad --experiment e1_me_ad_moment --seeds 0 1 2 3 4
powershell -File methods\moment\run_smoke.ps1
```
