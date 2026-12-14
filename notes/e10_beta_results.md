# E10 results: the main conclusions do not depend on the false-alarm level beta

Protocol: `notes/e10_beta_protocol.md`, commit 02a3da8 (14 Dec 2026), before the runs.
Evaluation: `python scripts/e10_eval.py`. 10 independent streams per cell.

## Outcomes: all hold at beta = 0.01 and beta = 0.20 (beta = 0.05 = the main runs)

| | prediction | beta 0.01 | beta 0.20 |
|---|---|---|---|
| U1 | RATCHET 60/60 ramps; slope-0 streams with an alarm <= 2 (0.01) / <= 8 (0.20) | holds (60/60, 0/20) | holds (60/60, 0/20) |
| U2 | symmetric misses >= 8/10 at no-task 0.0001 | holds (10/10) | holds (10/10) |
| U3 | E8 6-SD excursion, no tasks: RATCHET faster than frozen at both slopes | holds (340 vs 998; 151 vs 421) | holds (275 vs 1023; 125 vs 430) |

## Reading

- **Each conclusion holds over a 20-fold range of the false-alarm level:** no masking by RATCHET,
  masking by the symmetric reference, and RATCHET about 3-4x faster than frozen after a false alarm.
- **On plain ramps,** RATCHET's delay cost relative to frozen disappears at beta = 0.20 without task
  changes (272 vs 278 cycles at 0.0002).
- **The threshold is conservative on these streams.** Even at beta = 0.20, none of the 20 slope-0
  streams raised an alarm. The block-bootstrap threshold over-covers the healthy voraus streams. This
  is the opposite of the anti-conservative risk noted in the theory, and the paper should say so.
