# E4: KUKA KR16 accelerated wear test, protocol fixed before the runs

**Frozen 13 Dec 2026, before any stream-period KUKA data was looked at.** The git commit
that adds this file is the timestamp. Only the file list, the README and one October 2022
file (structure check) had been opened. Anything not specified here and decided later is
reported as exploratory.

## Data

J. Moore and D. Sawyer, "Equipment Health Monitoring for Industrial Robotic Arms",
IEEE CASE 2024, doi:10.1109/CASE59546.2024.10711629. Dataset: University of Sheffield ORDA,
doi:10.15131/shef.data.27368490, CC BY 4.0. KUKA KR16 L6, joint 3 rotated back and forth at
100 % speed and acceleration, maximum payload, 24/7 for 13 months. Every 1000 (later 2000)
repetitions a "fingerprint": three repetitions of a joint-3 motion at 10, 50, 100 % speed,
then the same on joint 2 (control). Signals: motor current of joints 2, 3, 6 (1 kHz, current
transformer on one phase), triaxial acceleration on joints 2 and 3 (25.6 kHz; 10.24 kHz for
the first 228 files), RTD temperatures of joints 2, 3 and the enclosure (1 Hz).

Reduction (`scripts/kuka_extract.py`): per fingerprint and segment we keep the raw current,
the acceleration resampled to 1 kHz, Welch band powers per axis (7 bands, 10 Hz-5 kHz),
RMS/kurtosis/crest per axis, mean RTD temperatures.

## Cycles, tasks, time

- One cycle = one (joint, speed) segment of one fingerprint. task_id 0-5 =
  (J2,10), (J2,50), (J2,100), (J3,10), (J3,50), (J3,100).
- Time = fingerprint start time from the file name (F_dd_Mon_yyyy_HH_MM_SS). Cycles are
  ordered by (time, task_id). time_key = hours since the first fingerprint.
- Temperature filter (the dataset authors' recommendation, README): drop fingerprints whose
  mean joint-3 RTD temperature over the six segments is below 39.5 °C (cool-down effects).
  Sensitivity analysis: no filter.

## Labels and phases (README "suggested labels")

| phase | until | label |
|---|---|---|
| healthy | 19-Jan-2023 19:13 | 0 |
| oil leaking (slow fault) | 20-Apr-2023 16:32 | 1 |
| oil partially drained | 24-Apr-2023 13:00 | 1 |
| oil fully drained | 26-Apr-2023 13:15 | 1 |
| crashed | end | 1 |

Onset for delays = first stream cycle of the leak phase. Known benign events, reported but
not used for labels: cool-downs (README list), and a step in the joint-2 accelerometer x/y
channels near 4200 h elapsed, not related to any known event.

## Splits (by time)

- train: first fingerprint up to 2022-11-10 00:00
- calib: 2022-11-10 00:00 to 2022-11-24 00:00
- stream: from 2022-11-24 00:00 (healthy stream about 8 weeks before the leak)

## Detectors and strategies

- Deep detectors: AE and Isolation Forest from `fmask.detectors`. Cycle signals = moving-RMS
  envelopes (50 ms window, 10 ms hop) of the joint-2 and joint-3 currents and of the six
  acceleration axes (8 channels), resampled to L = 256 by the standard pipeline, scaler
  fitted on train. Strategies: frozen, finetune, finetune_recal, adabn (AE), adabn_recal (AE),
  conformal_adaptive, guard; seeds 0-4. To bound compute, deep runs use every second
  fingerprint in time order; OWA uses all.
- OWA (notes/owa_method.md, settings unchanged): modes oneway, frozen, symmetric, cusum;
  seeds 0-4. Indicators per cycle, for the joint m that moves in that task, all oriented
  "wear = up" by physical hypothesis (not by data):
  - I1 = RMS of the joint-m motor current over the segment;
  - I2 = log of the joint-m vibration RMS (norm over the three axes);
  - I3 = log of the joint-m high-band vibration energy (sum over axes of the 1-2, 2-3.5 and
    3.5-5 kHz band powers).
  Stated risk: less oil can lower the current at high speed (less churning) while wear grows,
  so I1 may move down; I2/I3 are the main wear indicators by hypothesis.
- Combined system: OWA-oneway OR AE finetune_recal; also OWA-oneway OR AE finetune.

## Metrics

compute_metrics.py (delay from onset, missed, false alarms per 1000 healthy stream cycles,
AUROC, masking score), plus per phase: alarm rate and mean score in healthy stream, leak,
drained, crash; score suppression in the leak phase (adaptive vs frozen of the same
detector/seed, shift-corrected as in notes/score_suppression.md); per-task alarm breakdown.

## Predictions (directional; each reported as confirmed / not confirmed)

- P1 Masking: AE finetune and adabn have masking score > 0 in the leak phase in >= 4/5 seeds.
- P2 Alarm-level masking: AE finetune_recal leak-phase alarm rate < AE frozen leak-phase
  alarm rate (mean over seeds).
- P3 OWA detects: OWA-oneway raises at least one alarm in the leak phase in 5/5 seeds, with
  <= 5 false alarms per 1000 healthy stream cycles.
- P4 One-way vs symmetric: OWA-oneway leak-phase alarm rate > OWA-symmetric's, and delay <=.
- P5 Combined: OWA-oneway OR AE finetune_recal has a lower delay than AE finetune_recal alone
  and false alarms per 1000 <= AE frozen's.
- P6 Locality: in the leak phase, joint-3 tasks give more OWA alarms than joint-2 tasks,
  excluding joint-2 alarms after the 4200 h accelerometer step.

No setting above is changed after the stream is examined. If a step fails for a technical
reason, the fix and its reason are logged in notes/kuka_results.md.
