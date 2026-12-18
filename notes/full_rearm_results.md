# E29 results: full re-arm (all smoothers acknowledge an alarm)

Protocol: `notes/full_rearm_protocol.md` (345b818), committed before the runs. Runner: `runners/run_e29.sh` (110 voraus jobs plus the ME-AD and score sweeps, no tracebacks). Evaluation: `scripts/e29_eval.py` → `results/metrics/E29_matched_phys.csv`, `E29_matched_scores.csv`.

## Decision

A0, A1, A4 and A2 hold, so **full re-arm becomes the re-arm step of RATCHET-2X**. A3 and A7 fail.

| | hypothesis | result | verdict |
|---|---|---|---|
| A0 | identical up to the first alarm | 260/260 runs (voraus and ME-AD) | holds |
| A1 | no masking | ramps 80/80, dip 40/40, excursion 40/40, local 60/60, ME-AD f1 5/5, f2 5/5 | holds |
| A2 | ME-AD f1 FA ≤ 22.0 (not held out) | **20.7** per 1000 (RATCHET-2X 31.4) | holds |
| A3 | ME-AD f2 FA < 5.99 (held out) | 6.09 | **fails** |
| A4 | every delay ≤ 1.1 × RATCHET-2X's | every median identical (172.5, 190, 196, 173.5, 149.5, 18, 70) | holds |
| A5 | ≤ 2/20 slope-0 streams alarm | 2/20 (unchanged, by A0) | holds (check) |
| A6 | matched FA, physics: delay ≤ E17 | f1 65 (frozen 69), f2 194 (frozen 224), matched 5/5 each | holds |
| A7 | scores: ≥ 6/9 ME-AD and KUKA AE ≤ 1.1 × frozen | ME-AD 4/9; KUKA AE 49.3 h vs frozen 19.7 h (RATCHET-2 69.0) | **fails** |

## What the change does

It removes repeat alarms of one excursion and nothing else.

| stream | alarm cycles, RATCHET-2X → full re-arm | separate events (> 3 cycles apart) |
|---|---|---|
| ME-AD f1, healthy (per seed) | 150-152 → 99-100 | 52-59 → 55-59 |
| ME-AD f2, healthy (per seed) | 23 → 23-24 | 23 → 23-24 |
| 6-SD harmless excursion, before wear (40 runs) | 470 → 218 | - |
| wear ramps, all alarms (80 runs, per run) | 44.7 → 31.3 | - |
| harmless return (per stream) | 1.3 → 1.3 | - |

- **ME-AD f1.** A third of the false-alarm cycles were repeats, and they are gone. The number of separate false events is unchanged (about 57, against frozen's 13).
- **ME-AD f2.** There were no repeats to remove (every alarm was its own event). In 2 of 5 seeds the changed state after an alarm produced one extra alarm, hence A3's 6.09 against 5.99.
- **Speed.** It is untouched: every benchmark median is identical, as are the matched-FA delays on physics.

## Detector scores (A7)

| score | frozen | RATCHET-2 (E14) | full re-arm |
|---|---|---|---|
| KUKA AE (h) | **19.7** | 69.0 | 49.3 |
| KUKA iForest (h) | 108.9 | **24.7** | **24.7** |
| ME-AD detectors no slower than frozen | - | 6/9 | 4/9 |

- **ME-AD.** The drop from 6/9 to 4/9 comes from M2N2 and VAE, which moved from 1 cycle to 2 cycles. Frozen detects both in 1 cycle.
- **KUKA AE.** Full re-arm is one recording session faster than RATCHET-2, but still slower than frozen.
- **R10 stays open.**

## Reading

- **The fix is principled and free.** The calibration and the first alarm of every stream are unchanged by construction, and A0 confirmed it in all 260 runs. Detection speed is unchanged. Repeat alarms of the same excursion fall by a third to a half.
- **The remaining false-alarm excess is real.** RATCHET-2X raises about 4x as many *separate* false events as frozen on ME-AD f1. That is the small-calibration-pool problem of E14/E15, and E15 and E18 did not solve it. The paper reports it.
- **Carry-over from earlier experiments.** Results that depend only on the first alarm carry over unchanged: the thresholds, the E19/E22 attribution, the slope-0 counts, and the delay in any stream without an earlier false alarm. False-alarm rates are taken from E29.
