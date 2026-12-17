# E32 protocol: a 3-sigma floor on the reference (RATCHET-2X with full re-arm)

Fixed on 15 Dec 2026, before any E32 run. This file is committed first.

## Why: diagnosis of the E29 false alarms (ME-AD f1, seed 0; no tuning)

After E29, RATCHET-2X still raises about 57 separate false events on ME-AD f1, against frozen's 13. The diagnosis:

- **Shift.** f1's healthy stream lies far below its calibration data. In tasks 0-3, joints 3, 4 and 5 sit 3.4-4.7 calibration SD below the calibration mean, which is lower friction and harmless. Their peer contrasts sit 3-5.6 SD below theirs. The stream's spread is about 1.45x the calibration spread.
- **Where the alarms are.** 69% of the false alarms are on peer columns, 43 of 100 on joint 5's peer column alone. Joint 5's raw column has 15.
- **Mechanism.** The one-way reference follows the harmless drop down. The level then partly returns, and each partial return looks like a rise. This is the harmless-return case of Proposition 4. No single-signal monitor can tell such a return from wear after a dip. ME-AD has no temperature channel to explain it with a covariate.

## Why not E26's floor

- **Too tight.** E26's floor sat at −2 σ_slow, which is about −0.2 calibration SD. That is inside the ordinary healthy range. It lowered the thresholds and bound all the time.
- **Its costs.** It was slower after an excursion (E26 F3), and slower than frozen on f2 at matched false alarms (E27 M2: 240 vs 224).

## Change (one value, set by convention, not tuned)

The reference may not fall more than **3 calibration standard deviations** below the calibration mean:

  r ← max(min(r, m_slow), −3);  at a re-arm r ← max(m_mid, −3).

- **Where 3 comes from.** It is the Shewhart 3-sigma limit: a level more than 3 SD from the calibration mean is outside what calibration supports. The value was not chosen by comparing values on any stream.
- **Code.** `OneWayMonitor.r2_floor_z = 3`, runner flag `--r2-floor-z 3`, score-sweep tag `fz3`. It is used together with full re-arm (E29, now the main re-arm).

### Expected consequences

- **Calibration.** The slow EWMA of bootstrap streams has a white-noise SD of 0.1 calibration SD, so the floor should essentially never bind there. The thresholds should match E29's, and so should every voraus benchmark run, since their injected dips are 2 SD.
- **Where it binds.** Only on real streams whose healthy level falls more than 3 SD.
- **No absorption.** It is untouched (Proposition 9).
- **Possible cost.** Wear that starts after a harmless drop of more than 3 SD is detected later, from −3 rather than from the bottom of the drop.

## Disclosure

The f1 diagnosis above was read before this protocol, so the f1 false-alarm result is not a held-out test. The following were not examined for E32 and are the held-out tests:

- ME-AD f2, physics and matched false alarms;
- the voraus benchmarks;
- the detector scores.

## Runs (runner `runners/run_e32.sh`)

- **Voraus, 10 streams.** E2LFR, E2LFRZ, E7R_dip2, E8_bump6, E12_local_j1-j6, E12_return, with `ratchet2 --augment --r2-rearm all --r2-floor-z 3` and E16 settings. Outputs `E32_<exp>/seed<k>`.
- **ME-AD f1 and f2.** `run_owa.py --modes ratchet2 --augment --r2-rearm all --r2-floor-z 3 --scales <E17 grid>`. Outputs `E32_meadf1_sweep` and `E32_meadf2_sweep`.
- **Detector scores.** `run_matched_fa.py --modes ratchet2_ra_fz3 --out E32_sweep.csv`.

The comparator is E29 (RATCHET-2X with full re-arm), plus frozen from E17 and E11.

## Hypotheses

- **D0 (floor idle on benchmark data).** Every voraus run has the same alarm series as in E29.
- **D1 (no masking).** All wear is detected: ramps 80/80, dip 40/40, excursion 40/40, local 60/60, ME-AD f1 and f2 5/5.
- **D2 (ME-AD f1 false alarms; not held out).** The mean FA at c = 1 is ≤ 15.5 per 1000, which is 0.75 × E29's 20.7.
- **D3 (ME-AD f2 false alarms; held out).** The mean FA at c = 1 is ≤ 6.09 (E29).
- **D4 (speed on ME-AD).** The median delay at c = 1 is ≤ 1.1 × E29's on f1 (18) and f2 (70).
- **D5 (matched false alarms; f2 held out).** At point A (E17's rule), 5/5 detections and median delay ≤ frozen's on both f1 (69) and f2 (224).
- **D6 (scores, reported).** The R9 and R10 comparisons are repeated at point A and reported without a hypothesis.

## Decision rule

- **Adopted.** If D0, D1, D2, D4 and D5 hold, the 3-sigma floor becomes part of the main detector, RATCHET-2X.
- **Ablation.** Otherwise it is reported as an ablation.

Every outcome is reported.
