# Protocol E9: sensitivity of the main conclusions to the smoothing span (fixed 14 Dec 2026, before the runs)

## Why

All results use the EWMA smoothing span 25. A reviewer will ask whether the conclusions depend on
it. Here we vary only the span (10 and 50) and keep everything else the same:
- the symmetric memory stays at 100;
- beta, the bootstrap and the 10 independent streams stay the same.

## Runs

The command is `run_owa_voraus.py --span S --stream-seed k --seeds k`, for S in {10, 50},
k = 0..9, with modes oneway, frozen and symmetric:

| exp | content |
|---|---|
| E2LFR_sp{S} | ramps, slopes 0.0005, 0.0002, 0.0001, notask/tasks, horizon 1200 |
| E2LFRZ_sp{S} | slope 0, notask/tasks |
| E8_bump6_sp{S} | 6-SD excursion at cycles 150-199, wear from cycle 400, slopes 0.0005, 0.0002 |

## Predictions (each must hold for both S = 10 and S = 50)

- **T1:** RATCHET detects 60/60 ramp runs, and >= 18/20 slope-0 streams have no alarm.
- **T2:** The symmetric reference misses >= 8/10 at notask slope 0.0001.
- **T3:** E8 no-task cells: RATCHET's median delay < frozen's at both slopes.
- **Reported without prediction:** all delays with CIs, the task-change cells, and the thresholds.

Span 25 is the existing E2LFR/E8 result (all three already hold there).
