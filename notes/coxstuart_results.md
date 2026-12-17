# E5CS results: Cox-Stuart trend test (CATS) vs RATCHET

Protocol: `notes/coxstuart_protocol.md` (commit 36e5700, before the runs). Runs on 14 Dec 2026,
CPU. Evaluation: `python scripts/e5cs_eval.py` -> `results/metrics/E5CS_{e2lf,kuka}_per_run.csv`.
RATCHET is the one-way monitor (`oneway` in code).

## Outcomes of the four protocol hypotheses

| | hypothesis | outcome |
|---|---|---|
| CS1 | Cox-Stuart detects no more ramps than RATCHET, and is slower wherever both detect | **not confirmed**: detection equal (80/80 each), but Cox-Stuart is faster on the slowest ramps |
| CS2 | Cox-Stuart raises no pre-onset alarm in >= 76/80 runs | confirmed: 80/80 clean |
| CS3 | Cox-Stuart detects the KUKA leak in 5/5 seeds | confirmed: 5/5 |
| CS4 | Cox-Stuart has more KUKA healthy false alarms than RATCHET | **not confirmed**: 1.61 vs 1.93 per 1000 |

## Synthetic friction ramps (voraus-AD, E2LF): median delay in cycles after onset, 10 runs per cell

All monitors detect 10/10 in every cell except the symmetric reference (0/10 at the two slowest
no-task slopes and at the slowest task slope).

| condition | slope (sd/cycle) | RATCHET | frozen | Cox-Stuart (growing) | Cox-Stuart (200-cycle window) | symmetric |
|---|---|---|---|---|---|---|
| no task changes | 0.002 | 44 | 42 | 82 | 82 | 38 |
| | 0.0005 | 145 | 139 | 119 | 101 | 488 |
| | 0.0002 | 284 | 337 | 143.5 | 110 | missed 10/10 |
| | 0.0001 | 659 | 532.5 | 158 | 112.5 | missed 10/10 |
| task changes | 0.002 | 55 | 53 | 140 | 140 | 46 |
| | 0.0005 | 144 | 157.5 | 158 | 158 | 145 |
| | 0.0002 | 277 | 284 | 266 | 264 | 488 |
| | 0.0001 | 652 | 660.5 | 478 | 419 | missed 10/10 |

## Control added after these results (not in the protocol): the same streams with no ramp

The no-task Cox-Stuart delays barely change with slope (158 / 143.5 / 119 cycles), which
suggested a reaction to something other than the ramp. On the slope-0 streams
(`run_owa_voraus.py --out E2LFZ_owa --horizon 1200 --slopes 0`, seeds 0-9):

| condition | RATCHET | frozen | Cox-Stuart (growing) | Cox-Stuart (window 200) |
|---|---|---|---|---|
| no task changes: runs with any alarm | 0/10 | 0/10 | **4/10** (median first alarm 184 cycles after cycle 120) | 0/10 |
| task changes: runs with any alarm | 0/10 | 0/10 | 0/10 | 0/10 |

So in the no-task condition part of the growing-window test's speed on slow ramps is a reaction
to a slow healthy trend in the voraus stream: it would be a false alarm in 4 of 10 healthy
streams. With task changes it raised no false alarm and was still faster than RATCHET on the two
slowest slopes (478 vs 652 and 266 vs 277 cycles).

## Real lubricant leak (KUKA E4, filtered, 5 seeds)

| monitor | healthy FA / 1000 | seeds detecting the leak | mean delay (h after leak onset) |
|---|---|---|---|
| RATCHET | 1.93 | 5/5 | **11.8** |
| frozen | 2.57 | 5/5 | 9.9 |
| symmetric | 1.29 | 5/5 | 9.9 |
| CUSUM | 17.82 | 5/5 | 5.9 |
| Cox-Stuart (growing) | 1.61 | 5/5 | 44.9 |
| Cox-Stuart (window 200) | 1.54 | 5/5 | 26.1 |

## Update after the replicated runs (notes/replicated_results.md)

On 10 independent healthy streams, Cox-Stuart's speed on the slowest no-task ramps does **not**
replicate:
- **Slowest no-task ramp:** 688 cycles with 6/10 detected, vs RATCHET's 578 with 10/10.
- **0.0002 no-task:** 9/10 detected.
- **Slope-0 control:** 1/20 streams with a false alarm.

The single-stream advantage came from a slow trend in that one fixed stream. With task changes,
Cox-Stuart is still faster on the slowest ramp (390 vs 596).

## Reading

- A trend test pools evidence over its whole window, so on long, perfectly linear, very slow
  ramps in a stationary stream it can be faster than RATCHET, which compares a 25-cycle smoothed
  level with its running minimum. It pays for this with false alarms on healthy streams that
  contain slow natural trends (4/10 in the no-task control) and with slow reaction to faster or
  non-linear deterioration.
- On the real leak, RATCHET catches the fault about 4x earlier than the CATS trend test
  (11.8 h vs 44.9 h) at almost the same false-alarm rate (1.93 vs 1.61 per 1000). On the fast
  synthetic ramps it is about 2-2.5x earlier (44 vs 82 and 55 vs 140 cycles).
- The two are complementary rather than competing. A trend test could run beside RATCHET
  as a slow-drift channel, with its own share of the false-alarm budget.
- For the paper: report CATS/Cox-Stuart as the published trend-detector baseline, with all four
  outcomes, the control, and the honest trade-off above.
