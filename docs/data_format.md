# Data and output formats

Every loader, detector, adaptation strategy and outside method in this repository reads and writes the formats below. Any new method that follows them works with the shared metrics, figures and tests without changes.

## 1. Cycle record (loader output)

```python
@dataclass
class Cycle:
    signals: np.ndarray   # float32, shape (T, C); T may vary per cycle
    cycle_id: int         # global, strictly increasing in time order
    task_id: int          # robot task or program id (0 if the dataset has none)
    label: int            # 0 = healthy, 1 = faulty
    order: int            # position in the time-ordered stream (0..N-1)
    meta: dict            # channel names, timestamp, condition, fault type, ...
```

Each loader exposes:

- `load_stream(...) -> list[Cycle]` in time order;
- `train_cycles`, `calib_cycles` (held-out healthy cycles, used only for thresholds) and `stream_cycles` (the test stream), always split by time and never at random;
- `channel_names: list[str]`.

Normalisation statistics are fitted on training cycles only (`fmask.data.common.fit_scaler`), never on the stream. Models that need a fixed length resample each cycle to `L` samples (default 256) with `fmask.data.common.resample`.

## 2. Score CSV

One file per experiment, method, detector, adaptation strategy and seed:

```
results/csv/<experiment>/<method>__<detector>__<strategy>__seed<k>.csv
```

Columns, in this order:

| column | meaning |
|---|---|
| `method` | `core`, `candi`, `m2n2`, `w1acas`, `mvtflow`, `moment`, ... |
| `detector` | `ae`, `vae`, `iforest`, `ttm`, `moment`, `mvtflow`, ... |
| `strategy` | `frozen`, `finetune`, `adabn`, `taad`, `conformal`, `guard`, method names, and ablations |
| `seed` | 0 to 4 |
| `cycle_id` | from the loader |
| `task_id` | from the loader |
| `score` | raw anomaly score, higher means more anomalous |
| `alarm` | 0 or 1, the method's own alarm decision |

There is one row per stream cycle, in stream order. Ground-truth labels are not stored in the score CSVs. They are saved once per experiment as `results/csv/<experiment>/labels.csv` with the columns `cycle_id, task_id, label, order`, and the metrics join on `cycle_id`.

## 3. Alarm threshold

The default threshold is the 99th percentile of the scores on the healthy calibration cycles (split-conformal at alpha = 0.01). Methods with their own alarm rule (W1-ACAS, the guard's CUSUM, RATCHET) use that rule, and their READMEs describe it.

## 4. Seeds

Seeds 0 to 4. The seed controls model initialisation, minibatch order and any sampling.
