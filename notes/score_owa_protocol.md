# E6S: the one-way monitor on any detector's anomaly score (protocol)

Fixed and committed on 14 Dec 2026 before the full run. Before writing this, two timing jobs were
run (ME-AD AE and KUKA AE, monitor `oneway`, seed 0); only their alarm counts were printed and no
metric was computed.

## Question

Does the one-way reference work on the **anomaly score of an arbitrary frozen detector**, not only
on physics wear indicators? If so, the method no longer needs a hand-built indicator: it is a
layer that can be added to any detector.

## Data

Saved stream scores of the frozen (never-updated) version of every detector we ran:
- **ME-AD family 1** (E1f1, 15,580 cycles, 8 tasks): AE, VAE, Isolation Forest, MVT-Flow, M2N2
  (frozen), CANDI (static), W1-ACAS (static), MOMENT and MOMENT without RevIN (frozen).
  Seeds 0-4. The deterministic ones (W1-ACAS, MOMENT) use their seed-0 scores, with monitor seeds 0-4.
- **KUKA E4** (5,058 cycles, 6 tasks): AE and Isolation Forest (frozen), seeds 0-4.

## Method (`scripts/run_score_owa.py`, settings fixed, nothing tuned)

- Indicator = log(score) if every score of that file is > 0, else the raw score.
- Monitor calibration = the first 25 stream cycles of every task (200 on ME-AD, 150 on KUKA),
  which are the earliest, healthiest cycles. They are not monitored and are excluded from every
  metric (on ME-AD they are labelled -1 anyway).
- Monitors: `oneway`, `frozen`, `symmetric`, `cusum`, `coxstuart_w200`. Same settings as the
  physics runs: span 25, beta 0.05 familywise over the horizon, 200 block-bootstrap resamples,
  blocks of 10, re-arm after an alarm.
- Comparison: each detector's **own** fixed threshold (the `alarm` column of its frozen run) on
  the same cycles.

## Metrics (`scripts/score_owa_eval.py`)

- ME-AD: false alarms per 1000 label-0 cycles; detection = any alarm on label-1 cycles; slow-phase
  alarm rate (time_key 0.80-1.01, label != 1).
- KUKA: false alarms per 1000 healthy cycles after the calibration cycles; detection = any alarm in
  the leak phase; delay in hours from leak onset.

## Hypotheses

- **H1 (fewer false alarms).** Score-oneway has fewer ME-AD false alarms than the detector's own
  threshold for at least 7 of the 9 detectors (mean over seeds).
- **H2 (no masking).** For every ME-AD detector, score-oneway misses the label-1 wear in no more
  seeds than the detector's own threshold.
- **H3 (one-way vs symmetric).** For every ME-AD detector, the slow-phase alarm rate of
  score-oneway is at least that of score-symmetric.
- **H4 (KUKA).** For AE and Isolation Forest, score-oneway detects the leak in 5/5 seeds, with
  fewer healthy false alarms per 1000 than the detector's own threshold.

All results are reported, whether or not they support the hypotheses.
