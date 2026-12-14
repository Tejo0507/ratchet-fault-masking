# Protocol E8S: a harmless excursion in real detector scores, before real wear (fixed 14 Dec 2026, before the runs)

## Why

E8 showed, on semi-synthetic physics streams, that one false alarm leaves the frozen reference
desensitised, while RATCHET is unaffected (Prop. 5). E8S tests the same mechanism on the real
ME-AD score streams of all 9 detectors, with the real gearbox wear.

## Design

- **Data.** The same score streams, calibration and settings as E6S (`run_score_owa.py`), group E1f1
  only.
- **Excursion.** On stream rows 10000-10049, which lie in the healthy label-0 segment
  (rows 7564-12378), the monitored value (log score) is raised by X calibration SDs of the row's
  task. The detector's scores themselves are untouched.
  - X in {3, 6}.
  - The real wear starts at row 15164 (label 1).
- **Monitors.** oneway (RATCHET) and frozen, 5 seeds.
- **Command.** `run_score_owa.py --only E1f1 --modes oneway frozen --bump X`. Outputs go to
  `results/csv/E1f1_scoreowa_bump{X}`.
- **Baseline.** The X = 0 runs are the existing E6S runs.
- **Delay.** As in E6S: from the first label-1 row to the first alarm on a label-1 row. The seed
  median is used.

## Predictions

- **V1:** RATCHET misses the real wear in 0 seeds for all 9 detectors, at both X.
- **V2:** at X = 6, frozen's median delay is larger than its E6S (X = 0) delay for >= 5/9 detectors.
  RATCHET's median delay is within max(10%, 5 cycles) of its E6S delay for >= 7/9 detectors.
- **V3:** at X = 6, RATCHET's median delay < frozen's for >= 6/9 detectors.
- **Reported without prediction:** X = 3, frozen misses, and alarm counts.
