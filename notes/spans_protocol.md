# E21 protocol: RATCHET-2X span sensitivity

Fixed on 15 Dec 2026 at about 00:20, before any E21 run.

## Why

RATCHET-2X's three smoothing spans (5, 25, 100) were set in E14 and never varied. A reviewer will ask whether the results depend on them.

## Runs

RATCHET-2X (`--modes ratchet2 --augment --r2-spans ...`) with two span sets, against the default results of E16:

- **A:** 3, 15, 60 (about 0.6x).
- **C:** 10, 50, 200 (2x).

Benchmarks and output folders:

- **Voraus replicated, 10 streams:** E2LFR ramps (80 runs), E2LFRZ slope 0 (20), E12_local_j1-j6 (60) and E8_bump6 (40) → `E21_<set>_<benchmark>`.
- **ME-AD f1 and f2 physics** → `E21_<set>_meadf1`, `E21_<set>_meadf2`.

## Hypotheses (each for A and C)

- **T1 (no masking).** Every wear run is detected on the voraus benchmarks.
- **T2 (healthy).** ≤ 2/20 slope-0 streams alarm.
- **T3 (stable speed).** The median delay on global ramps and on local wear is within ±25% of the default's (E16: 190 and 149.5).
- **T4 (real data).** ME-AD f1 and f2 are detected 5/5 each.

False-alarm rates are reported. If T1 or T4 fails for a span set, the paper states the span range over which the guarantees were checked.
