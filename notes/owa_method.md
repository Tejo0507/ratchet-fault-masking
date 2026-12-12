# One-way adaptation (OWA): method specification

Written 13 Dec 2026, before any KUKA stream data was examined. Code: `src/fmask/oneway.py`,
`scripts/run_owa.py`, `scripts/run_owa_voraus.py`.

## Idea in one paragraph

Self-updating detectors hide slow wear because their reference follows the data in every
direction (notes/masking_boundary.md: a reference with memory L hides ramps slower than
about h/L). Wear, however, moves physical health indicators in one known direction:
friction, effort at a fixed motion and vibration energy go up, never down. Benign changes
(run-in, warm-up, task, payload and speed changes) move in either direction. OWA lets the
reference follow an indicator only in the healthy direction: r_t = min(r_{t-1}, x_t). It can
absorb improvement and harmless dips, but never deterioration, at any drift speed. OWA is a
safety layer next to a self-updating deep detector: the deep detector keeps false alarms low
and catches abrupt anomalies; OWA catches the slow wear the deep detector absorbs.

## Pieces (fixed settings; nothing tuned on a test stream)

1. **Wear indicators**, oriented so that wear moves them up (sign = sign of the healthy mean).
   - Robots with joint torque/current and velocity (ME-AD, voraus, NIST): per cycle and joint,
     friction power `P_j = mean(r_j * v_j)`, with `r_j` = effort minus a FIXED nuisance
     prediction (gains fitted once on training cycles: acceleration + the robot's own model
     torque / feedforward current / output torque sensor) minus its per-cycle mean.
     Gravity, payload, inertia, task and offset changes go to the nuisance part.
   - Fixed-routine robots without kinematics (KUKA): see notes/kuka_protocol.md.
2. **Per-task standardisation** with training+calibration mean and SD. A task never seen in
   calibration learns its baseline on its first `span` cycles (no alarms meanwhile), the same
   for every reference mode.
3. **Smoothing:** per-task EWMA, span S = 25 cycles.
4. **Reference** (per task and indicator): `oneway` r = running minimum of the smoothed value
   (start 0 = calibration mean). Same-indicator baselines: `frozen` r = 0; `symmetric` r =
   EWMA of the smoothed value with span 100 (the memory of the finetune window); `cusum`
   one-sided CUSUM, k = 0.5.
5. **Statistic:** S_t = max over indicators of (smoothed - r) / sd_EWMA.
6. **Threshold:** block bootstrap (block 10, 200 replicates) of the calibration cycles into
   healthy streams with the real stream's task schedule and length; threshold = 95 % quantile
   of max_t S_t. Meaning: P(any false alarm over the horizon) <= 0.05 if healthy variation
   looks like calibration. After an alarm the reference is re-armed at the current level.
7. **Combined system:** alarm = OWA alarm OR deep self-updating detector alarm.

## What it can and cannot do (stated before the KUKA test)

- Cannot mask wear that raises an indicator, at any speed (no masking boundary).
- Cannot tell "recovery from a harmless dip" from "wear starting at the bottom of the dip"
  until the indicator passes its pre-dip level, unless the dip is explained by a measured
  covariate (temperature). ME-AD (development set, no temperature) shows exactly this.
- Raises false alarms on harmless changes that move an indicator UP and are not explained by
  the nuisance model or a covariate (e.g. a sensor step).
- Blind to faults that do not move any indicator (e.g. a pure torque offset, which is assigned
  to the nuisance part by design).

## Development history (honest record)

ME-AD family 1 was used to develop the indicators (it had already been seen in E1):
Coulomb+viscous per joint (12 indicators) -> 10 FA/1000, delay 3; fixed-gain variant
identical; friction power (6 indicators) -> 6.9 FA/1000, delay 67, 0 slow-phase alarms.
On the worn joint alone the one-way statistic rises in the slow phase where frozen does
not (exploratory). NIST (benign changes) and voraus friction ramps were run with the final
settings, which were not changed afterwards.
