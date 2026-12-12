# KUKA (E4) implementation notes

Code: `src/fmask/data/kuka.py`, `scripts/run_owa.py --dataset kuka`, `scripts/run_e4.py`,
`tests/test_kuka.py`. Protocol: `notes/kuka_protocol.md` (frozen, not edited). Nothing below
changes a protocol setting; these are the places where the protocol text needed a literal reading.

## Interpretations

- **Phase boundaries** are inclusive: a fingerprint belongs to the earlier phase if its start time
  is `<=` the boundary datetime (19-Jan-2023 19:13:00, 20-Apr 16:32:00, 24-Apr 13:00:00, 26-Apr
  13:15:00). Phase names: `healthy`, `leak`, `drain_partial`, `drain_full`, `crash`. Label 0 =
  `healthy`, 1 = everything after.
- **Split dates** use the fingerprint start time: train `< 2022-11-10 00:00`, calib `< 2022-11-24 00:00`,
  stream `>=` that.
- **time_key origin** = earliest fingerprint present in the data folder, before the temperature
  filter. The download is still running; if an earlier file than the current first one ever arrives,
  all time_keys shift (cycle ids too). Re-run everything once the download is complete.
- **Temperature filter** is on the fingerprint: mean over the six segments of the J3 RTD (column 1
  of `rtd_*`), kept if `>= 39.5`. `stride=k` is applied after the filter, to the filtered
  time-ordered fingerprint list (`[::k]`, offset 0), over all splits together.
- **cycle_id** = position in the (filtered, strided) list of all cycles; it therefore differs between
  stride 1 and stride 2 and between filter on/off. Every experiment folder has its own labels.csv.
- **Envelopes**: valid frames only, window 50 samples, hop 10 samples (1 kHz), no padding; channels
  J2, J3 current (columns 0, 1 of `curr_*`; J6 unused) and the six acceleration axes.
- **Indicators**: I1 = RMS of the moving-joint current over the full segment (raw 1 kHz signal, not
  the envelope); I2 = log(sqrt(sum over 3 axes of rms^2)) from `accf` column 0; I3 = log(sum over 3
  axes of columns bp1000_2000 + bp2000_3500 + bp3500_5000) (accf columns 7, 8, 9); log argument + 1e-30.
  They are computed once per fingerprint into the parquet index (`cache/kuka/index.parquet`) and
  stored in `meta["wear"]`. No sign flip in `run_owa.py` (`SIGN_FLIP["kuka"] = False`).

## Technical issues

- In some files the 1 kHz current and the resampled acceleration differ by one sample
  (8790 vs 8789). Both are cut to the common length before the envelope (train/calib period: 107 of
  984 segments differ, always by 1). Not seen in the first file checked.
- Index cache is incremental (files added later are processed, deleted ones dropped, `*.tmp.npz`
  ignored, unreadable files skipped with a warning and retried next call). Envelopes are not cached;
  loading 3400 stream cycles + train/calib takes a few seconds.
- `run_owa.py --dataset kuka --no-filter` writes `E4_kuka_owa_nofilter` (sensitivity analysis).
  `run_e4.py --no-filter --out E4_kuka_nofilter` likewise for the deep detectors.
- Per-phase metrics of the protocol (alarm rate and mean score per phase, score suppression,
  per-task alarm breakdown, predictions P1-P6) are NOT in `run_e4.py metrics`, which only calls
  `compute_metrics.py --ref label0` (onset = first label-1 stream cycle = first leak cycle). A
  separate analysis script is needed; labels.csv carries `phase`, `time_key`, `task_id` for it.

## Blinding

All sanity checks used only fingerprints before 2022-11-24, counts, and shapes. Smoke runs of
`run_owa.py` / `run_e4.py` (stride 10, one seed) were executed with their output discarded
(stdout to /dev/null, result folders deleted); no stream score, alarm or indicator was read.
