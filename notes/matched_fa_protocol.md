# E11: RATCHET vs the frozen reference at matched false-alarm rates (protocol)

Fixed and committed on 14 Dec 2026 before any run. No result of this experiment existed when it was written.

## Why

On detector scores (E6S), the frozen reference raised 2-4x fewer alarm-cycle false alarms than RATCHET at the same β = 0.05. Comparing detection at one β does not settle which monitor is better, because the two monitors then operate at different false-alarm rates. The standard fair comparison is detection delay at an equal false-alarm rate, which this experiment provides.

## Data and settings

The same score streams and monitor settings as E6S (notes/score_owa_protocol.md): ME-AD family 1 with 9 detectors, KUKA E4 with AE and Isolation Forest, seeds 0-4, calibration on the first 25 stream cycles of every task, span 25, 200 bootstrap resamples, blocks of 10, and re-arm after every alarm. Monitors: `oneway` (RATCHET) and `frozen`.

## Threshold sweep (`scripts/run_matched_fa.py`)

Each monitor is fitted once per (detector, seed). Its bootstrap threshold h0 (β = 0.05) is then multiplied by c ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0}, and the stream is run once per c. Re-arming depends on the threshold, so every c is a full run.

For each run the script records:
- ME-AD: false alarms per 1000 label-0 cycles (alarm cycles, as in E6S), detection (any alarm on a label-1 cycle) and delay from the first label-1 cycle.
- KUKA: false alarms per 1000 healthy non-calibration cycles, and delay in hours from leak onset.

## Matching rule (fixed)

Matched point A ("at frozen's operating point"):
- The target false-alarm rate is frozen's rate at c = 1.
- RATCHET's matched threshold is the smallest c on the grid whose false-alarm rate is at most the target.
- If no c on the grid reaches the target, RATCHET at c = 3.0 is used and the case is reported as "not matched".

Matched point B ("at RATCHET's operating point"): the mirror image. The target is RATCHET's rate at c = 1, and frozen's smallest c with a rate at most that target is used. If no c on the grid reaches the target, frozen at c = 0.5 is used and the case is reported as "not matched".

The matched thresholds are chosen using the false-alarm rate on the test stream itself. They are therefore an oracle characterisation of each monitor's operating curve, not a deployable setting, and the paper must say so.

## Hypotheses

Delays are compared by median over seeds. A missed detection counts as an infinite delay, and ties count as "not worse".

- **M1 (detection at matched rate).** At point A, RATCHET detects the ME-AD wear in at least as many seeds as frozen does at c = 1, for at least 8 of the 9 detectors.
- **M2 (delay at matched rate, ME-AD).** At point A, RATCHET's median delay is no larger than frozen's for at least 6 of the 9 ME-AD detectors.
- **M3 (gradual-signal detectors).** For MOMENT, MOMENT without RevIN and W1-ACAS (the three detectors with a gradual score rise, where E6S delays were 27-277 cycles), RATCHET's median delay at point A is strictly smaller than frozen's at c = 1.
- **M4 (KUKA).** For AE and Isolation Forest on KUKA, RATCHET's median delay at point A is no more than 10% above frozen's at c = 1.
- **M5 (mirror).** At point B, frozen's median delay is no smaller than RATCHET's at c = 1 for at least 6 of the 9 ME-AD detectors.

Every result is reported, including the hypotheses that fail. Operating curves (false-alarm rate against delay, median over seeds) are saved for all detectors.
