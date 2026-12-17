# E29 protocol: full re-arm (all smoothers acknowledge an alarm)

Fixed on 15 Dec 2026, before any E29 run. This file is committed first.

## Why: a diagnosis of the existing E16 outputs (no new runs)

RATCHET-2X raises 31.4 false-alarm cycles per 1000 healthy cycles on ME-AD f1 physics, while frozen raises 3.99. The E16 outputs (seed 0) show that most of these are repeats:

| monitor | false-alarm cycles | separate events (> 3 cycles since the previous alarm) |
|---|---|---|
| frozen | 18 | 13 |
| v1 (oneway) | 33 | 22 |
| RATCHET-2 | 77 | 32 |
| RATCHET-2X | 151 | 57 |

Runs of alarms on consecutive cycles (gaps of 1) make up most of the difference. The mechanism is the re-arm step:

- At an alarm, the reference is set to the mid smoother, r ← m_mid, and the slow smoother restarts there, m_slow ← m_mid.
- The fast smoother (span 5) is left where it is. During a rising excursion it sits above m_mid, so its statistic (m_fast − r)/σ_fast can exceed its threshold again on the next cycle.
- The repeat alarm reports the same excursion again. It is not a new event.

## Change (one structural change, no tuned value)

At an alarm, every smoother restarts at the mid level: m_fast, m_mid, m_slow ← m_mid, and r ← m_mid (with the E26 floor if one is set). Code: `OneWayMonitor.r2_rearm = "all"`; runner flag `--r2-rearm all`; matched-FA mode suffix `_ra`. The default (`"slow"`) is unchanged.

### Consequences that follow from the construction

- Calibration runs without alarms, so it never re-arms. **The thresholds h_ch are identical**, and so is the familywise guarantee on the first false alarm (Proposition 7).
- Everything up to and including the first alarm of a stream is identical. **The first alarm of every stream is unchanged**, and so is its attribution (E19, E22).
- Only what happens after an alarm changes: repeat alarms, and detection of wear that starts after a false alarm.

## Disclosure

The diagnosis was made on ME-AD f1, so f1 is not a held-out test of the false-alarm reduction. ME-AD f2, the voraus benchmarks and the detector scores (ME-AD, KUKA) were not examined for this.

## Runs

- **Voraus, replicated, 10 streams:** E2LFR, E2LFRZ, E7R_dip2, E8_bump6, E12_local_j1-j6, E12_return. Mode `ratchet2 --augment --r2-rearm all`, settings as in E16. Outputs `E29_<exp>/seed<k>`. Runner `runners/run_e29.sh`.
- **ME-AD f1 and f2 physics:** `run_owa.py --modes ratchet2 --augment --r2-rearm all --scales <E17 grid>`, outputs `E29_meadf1_sweep` and `E29_meadf2_sweep`. The c = 1 run is the default operating point. E17's grid is used: 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0.
- **Detector scores (ME-AD 9 detectors, KUKA AE and iForest):** `run_matched_fa.py --modes ratchet2_ra --out E29_sweep.csv`. This is RATCHET-2 on one score column, with E11's grid, compared with E14's RATCHET-2 and E11's frozen.

Comparators are the existing outputs: E16 (RATCHET-2X), E17 (matched FA, physics), E11/E14 (scores).

## Hypotheses

- **A0 (construction).** The thresholds and the first alarm of every run match RATCHET-2X's (E16) on ME-AD f1/f2 (seeds 0-4) and on the voraus runs. A failure here would be a code error, not a result.
- **A1 (no masking).** Every wear run is detected: E2LFR 80/80, E7R_dip2 40/40, E8_bump6 40/40, E12_local 60/60, ME-AD f1 and f2 5/5.
- **A2 (ME-AD f1 false alarms, not held out).** Mean FA at c = 1 ≤ 0.7 × 31.4 = 22.0 per 1000.
- **A3 (ME-AD f2 false alarms, held out).** Mean FA at c = 1 is below RATCHET-2X's 5.99 per 1000.
- **A4 (speed kept).** The median delay is ≤ 1.1 × RATCHET-2X's on each of:
  - global no-task ramps (172.5);
  - all ramps (190);
  - dip (196);
  - excursion (173.5);
  - local (149.5);
  - ME-AD f1 (18);
  - ME-AD f2 (70).
- **A5 (healthy).** ≤ 2/20 slope-0 streams alarm. By A0 this cannot change, so it is a check, not evidence.
- **A6 (matched FA, physics).** At E17's point A (smallest c with FA ≤ frozen's, per seed), full re-arm detects 5/5 on f1 and f2 with median delay ≤ RATCHET-2X's E17 values (65 and 194).
- **A7 (detector scores, the R9/R10 tests repeated).** At point A, RATCHET-2 with full re-arm is no slower than frozen on ≥ 6/9 ME-AD detectors (R9), and its KUKA AE delay is ≤ 1.1 × frozen's 19.7 h (R10).

The harmless return (E12_return) is reported without a hypothesis.

## Decision rule

- **Adopted.** If A0, A1, A4 and A2 hold, full re-arm becomes the re-arm step of the main detector, RATCHET-2X. Results from earlier experiments that depend only on the first alarm carry over unchanged: the thresholds, the first-alarm attribution, slope-0 counts, and the delay in any stream without an earlier false alarm. False-alarm rates and matched-FA delays are reported from E29.
- **Ablation.** Otherwise full re-arm is reported as an ablation, and RATCHET-2X keeps its current re-arm.

Every outcome is reported, including A3, A6 and A7 whichever way they go.
