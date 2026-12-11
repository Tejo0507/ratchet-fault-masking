# ME-AD data loader notes (`src/fmask/data/me_ad.py`)

Robot: Mitsubishi RV-7FM, joint-3 gearbox with grease escaping. 16 operations (ops) in
3 families (README). Source here = the raw CSVs only. The `.pkl` files were never
unpickled; the dataset scripts were read, not run.

## Raw format and cleaning
- 28,824 CSV files (one per recorded cycle), no header, 36 columns, ~281 Hz
  (T = 0.003555 s). Columns (from `Import_data.py`): 1-6 q [rad], 7-12 dq [rad/s],
  13-18 ddq [rad/s^2], 19-24 motor torque tau [Nm], 25-30 `tau_MAT` (torque predicted
  by MERL's MATLAB model), 31-36 external torque estimated by that model. `tau_MAT` is
  in the CSV, so nothing pkl-only is needed. The torque sign is flipped with
  motDir = [-1,-1,1,1,-1,-1], as in `Import_data.py`.
- The cleaning is re-implemented (`clean=True`, default): drop raw rows [0:2] and
  [-2:], then the first and last 25 rows, plus every row within ±49 samples of any
  |ddq| > 200. This matches `range(50)` in the original. Rows are removed, not
  interpolated. No low-pass filtering (the pkl `*_filt` columns are not reproduced).
- 18 abnormal recordings are dropped by default (`drop_bad=True`): either cleaning
  removed (almost) everything, or the file is more than 1.5x the op's median length
  (up to 20,775 rows: several cycles or a stop in one file). None of them is in
  j < 70 or in the last 50 files.
- Samples per cycle after cleaning (kept cycles): min 204, median 1118, max 1851.
  Raw medians are 1408 (family 1), 303 (family 2 sub-paths) and 430 (family 3).
- Channels: the default is the README's 24 (`q1_position..q6_position`,
  `dq*_velocity`, `ddq*_acceleration`, `tau*_torque`). `channels="all"` adds
  `tau_mat*_model` and `tau_ext*_ext`.
  - `control_channels` = q, dq, ddq (18). These are the kinematics the robot was
    driven through. The README does not say whether they are commanded or
    encoder values.
  - `response_channels` = measured tau (6).
  - The regex helpers in `common.py` (`control_indices`/`effort_indices`) reproduce
    exactly this split. The extras are listed in `StreamData.info`: `tau_mat` is
    control-derived and `tau_ext` is response-derived.

## Time order and interleaving (evidence)
- Within an op, the sorted file name is chronological (j = pkl index).
- The file name range `(a-b)` is a loop counter. Each file covers about 30-40 counter
  steps, i.e. the logger saved one of every ~30 executions.
- The counter is shared across ops of one campaign. The final counters are 54977-54980
  for ops 1050-1053 and 55035-55036 for 1100-1103 (campaign A = family 1). For all
  family 2 and 3 ops they are 41149-41185 (campaign B).
- An op's executions therefore span the whole campaign, i.e. the ops were run
  interleaved (round-robin), not one after the other.
- Campaigns A and B have separate counters. I assume they ran over the same wear
  period. Evidence: (i) every op of both campaigns shows the same wear knee at the end
  of its own counter range (figure below); (ii) the README labels the first 70 files of
  every op healthy and the last 50 faulty, which would be wrong for whichever campaign
  came first if they were sequential.
- Global time key = b / (max b of the campaign). Cycles are sorted by
  (time key, op, j). `order="sequential"` (op after op) exists for ablation only.
- The zip-entry timestamps were checked and rejected: they are the export time
  (2023-11-16/24, ~5 min per op, op after op), not the acquisition time.
- Consequence: in the default 16-op stream, task_id changes at 27,649 of 27,685
  transitions (essentially every cycle). Other subsets: README Task1 ops (1050-1053)
  have 7,945 changes in 7,946 stream cycles; Task3 ops (3000, 3100) have 2,671 changes
  in 3,083.

## Splits (per op, by j, as in Generate_tasks.py)
- train: j < n_train (default 20).
- calib: j in [max(20, n_train), 70 - n_stream_healthy).
- stream: everything after. With n_train < 20, files n_train..19 are "unused", so
  calib and stream stay identical across train sizes (for the fallback study).
- `n_stream_healthy` (default 0) moves healthy files 70-k..69 from calib to the
  stream head, with label 0.
- Default counts (all 16 ops): train 320, calib 800, stream 27,686.
- Stream cycles per op: 1050: 1990, 1051: 1990, 1052: 1983, 1053: 1983,
  1100: 1860, 1101: 1858, 1102: 1858, 1103: 1858, 2000: 1534, 2100: 1528, 2200: 1537,
  2300: 1533, 2400: 1530, 2500: 1561, 3000: 1523, 3100: 1560.
- `task_id` = index in `me_ad.OPS`. `meta['op']` holds the 4-digit code.
- `cycle_id` is global over all 16 ops (the time rank); `order` is renumbered within
  each split by `StreamData.from_parts`.
- `ops=` accepts a list or a README task name (`"Task1"`, `"Task3"`, ...).

## Label schemes (`labels=`). None uses detector output.
- `dataset` (default). Label 1 for the last 50 files of each op (800 cycles).
  Stream cycles with 70 <= j < n-50 get -1 (ignore; they stay in the stream).
  train/calib = 0.
- `progressive`. Every stream cycle with j >= 70 gets 1, assuming wear grows from the
  start because grease was removed before recording. The data does not support this
  (see below): the torque is flat for ~95% of the stream.
- `changepoint`. Flagged as data-driven (fixed a priori, no detector output). The
  statistic is the per-cycle joint-3 torque RMS, z-scored per op on its j < 70 cycles,
  across all 16 ops in time order. Take medians over blocks of 100 cycles, then one
  least-squares mean-shift change point (AMOC) after the healthy block. Result:
  onset time key 0.979, 586 positive stream cycles (30-43 per op). The rest of the
  stream is 0, so the stream has negatives.

**Metrics caveat (for the orchestrator):**
- `metrics.run_metrics` does not exclude -1. With -1 present, `np.unique(label)` has
  3 values, so AUROC/AUPRC come out NaN. It needs a `label >= 0` mask.
- `find_onset` and the false-alarm counts (label == 0) already behave correctly.
- With the default split, `dataset` and `progressive` have no label-0 stream cycles.
  AUROC and `standardised_scores` (which needs pre-onset label 0) then need
  `n_stream_healthy > 0` (e.g. 25) or calib scores.

## Joint-3 torque drift (descriptive, not a detector)
Figure: `notes/me_ad_torque_trend.png`.

Per-cycle RMS of tau3, healthy = j < 70, final = last 50:

| op | healthy RMS [Nm] | healthy SD | final-50 RMS | drift [Nm] | drift / healthy SD |
|---|---|---|---|---|---|
| 1050-1053 | 161-192 | 0.5-0.6 | 171-211 | +5 to +19 | 9-30 |
| 1100-1103 | 185-220 | 0.7-0.9 | 199-243 | +9 to +23 | 12-26 |
| 2000 | 249 | 2.4 | 280 | +31 | 13 |
| 2100-2400 | 111-228 | 11-13 | 102-249 | -9 to +22 | -0.8 to 1.9 |
| 2500 | 163 | 1.0 | 160 | -2.5 | -2.5 |
| 3000, 3100 | 174, 183 | 4.8, 7.5 | 194, 201 | +20, +18 | 4.1, 2.4 |

- Between-task SD of the healthy RMS is 33 Nm (range 138 Nm). This is larger than any
  wear drift, so a detector must be task-aware or the task changes will dominate.
- **Shape (important):** the drift is **not** a slow ramp over the stream. The RMS is
  flat, or even slowly falls, from j = 70 to about n-70.
  - Campaign A falls by 1-3 Nm, i.e. median z -2 to -4.6 relative to healthy, likely
    run-in or temperature.
  - Campaign B stays within ±0.2 z until the last decile.
  - Then a sharp, accelerating rise in the last ~60-70 files per op (~last 3-4% of
    the counter range). For example, op 2000 in 10-file medians: 246, 247, 246, 249,
    255, 271, 281, 292, 302 Nm.
- Family 2 sub-paths 2100-2400 (random B location) have cycle-to-cycle noise of
  5-11 Nm, and the wear barely shows in their RMS.
- For the fault-masking question: the faulty period is short (~50-60 cycles per op,
  about 2-3% of the stream) and comes after ~1,500 essentially healthy stream cycles
  per op. Masking can only happen during that end phase. Detection is easy for
  family 1, 2000 and 3x00 (10-30 healthy SDs by the end) and hard for 2100-2500.

## Pilot recommendation
Use `labels="dataset", n_stream_healthy=25` (calib 20-44, healthy stream head 45-69):
expert labels with no peeking, and the stream has negatives and positives. Use
`changepoint` as a sensitivity check. Avoid `progressive` as a ground truth: it
labels ~95% physically healthy cycles as faulty.

## Cache
- Location: `D:\Robot_Anomaly_Detection\cache\me_ad\` (env `FMASK_MEAD_CACHE`), 3.8 GB:
  `<op>.npy` (raw float32, 36 cols, uncleaned, mmap-loaded), `<op>_index.parquet`,
  `summary.parquet`.
- Build: `python -m fmask.data.me_ad build` (~3 min, 4 processes).
- Task3 ops load in 0.6 s.
