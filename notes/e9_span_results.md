# E9 results: the main conclusions do not depend on the smoothing span

Protocol: `notes/e9_span_protocol.md`, commit 1d19072 (14 Dec 2026), before the runs.
Evaluation: `python scripts/e9_eval.py`.

All runs use 10 independent block-bootstrap streams per cell. Delays are medians [95% bootstrap
CI] in cycles after onset.

## Outcomes: all hold for spans 10 and 50 (span 25 = the main runs)

| | prediction | span 10 | span 50 |
|---|---|---|---|
| T1 | RATCHET 60/60 ramps; >= 18/20 slope-0 clean | holds (60/60, 20/20) | holds (60/60, 20/20) |
| T2 | symmetric misses >= 8/10 at no-task slope 0.0001 | holds (10/10) | holds (10/10) |
| T3 | E8 (6-SD excursion), no tasks: RATCHET faster than frozen at both slopes | holds | holds |

No monitor alarmed on any of the 40 slope-0 streams.

## Key numbers

E8, 6-SD excursion then wear, no task changes:

| span | slope | frozen | RATCHET | symmetric |
|---|---|---|---|---|
| 10 | 0.0002 | 1146 [1021, 1178], 9/10 detected | **375 [343, 427]** | missed 10/10 |
| 10 | 0.0005 | 474 [430, 480] | **160 [147, 176]** | 1020, 7/10 detected |
| 25 | 0.0002 | 1107 [1012, 1139] | **305 [291, 346]** | missed 10/10 |
| 25 | 0.0005 | 460 [415, 476] | **137 [124, 149]** | 264 [160, 512] |
| 50 | 0.0002 | 867 [846, 926] | **263 [213, 280]** | missed 10/10 (2/10 detected) |
| 50 | 0.0005 | 366 [360, 379] | **124 [108, 134]** | 136 [111, 170] |

Plain ramps, no task changes, slope 0.0002:

| span | frozen | RATCHET | symmetric |
|---|---|---|---|
| 10 | 316 [290, 349] | 380 [363, 395] | missed 10/10 |
| 25 | 284 [271, 304] | 316 [276, 346] | missed 10/10 |
| 50 | 266 [246, 274] | 262 [216, 280] | 3/10 detected |

## Reading

- **Masking by the symmetric reference** persists at every span, and is strongest at the shortest
  span. This matches the boundary s* = h·sigma_eff/L: sigma_eff grows as the span shrinks.
- **A false alarm, then wear:** RATCHET is about 3x faster than frozen at every span.
- **On plain ramps,** RATCHET's cost relative to frozen shrinks as the span grows. At span 50 they
  are equal (262 vs 266), because the running minimum of a smoother signal is shallower.
- **Span 25** was set before these experiments and is not tuned here. The paper reports E9 as a
  sensitivity check.
