# Protocol E10: sensitivity to the false-alarm level beta (fixed 14 Dec 2026, before the runs)

## Change

Everything is the same as E9 (`notes/e9_span_protocol.md`), except that the span stays at 25 and the
familywise false-alarm level beta is 0.01 or 0.20 instead of 0.05 (`run_owa_voraus.py --beta B`).

## Runs

| exp | content |
|---|---|
| E2LFR_b{B} | ramps at slopes 0.0005, 0.0002 and 0.0001, notask and tasks |
| E2LFRZ_b{B} | slope 0 |
| E8_bump6_b{B} | 6-SD excursion, then wear at slopes 0.0005 and 0.0002 |

Modes: oneway, frozen and symmetric. Streams k = 0..9.

## Predictions (each for both B = 0.01 and B = 0.20)

- **U1:** RATCHET detects 60/60 ramp runs. Slope-0 streams with any alarm: <= 2/20 at B = 0.01 and
  <= 8/20 at B = 0.20.
- **U2:** the symmetric reference misses >= 8/10 at notask slope 0.0001.
- **U3:** in the no-task E8 cells, RATCHET's median delay is below frozen's at both slopes.
