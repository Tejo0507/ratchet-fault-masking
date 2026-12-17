# E36 protocol: false alarms beyond the calibrated horizon

Fixed on 17 Dec 2026, before any E36 run. This file is committed first.

## Why

Every RATCHET threshold is calibrated by bootstrap for the length of the stream it monitors, which was 1320 cycles on the synthetic streams. The running minimum of a noisy smoothed level keeps falling slowly on an unbroken healthy stream, so the gap to the reference and the false alarms may grow if the monitor runs longer than its horizon. The paper advises recalibration after maintenance and the floored reference for long horizons, but the growth has never been measured. E36 measures it on healthy streams five times longer than the calibrated horizon.

## Runs

- **Streams.** `run_owa_voraus.py --slopes 0 --horizon 6480`, both conditions, fresh stream seeds 30-49 (`--seeds k --stream-seed k`), so each healthy stream has 6600 cycles and carries no wear.
- **Calibration.** `--fit-horizon 1320`: thresholds are calibrated by the usual bootstrap for 1320 cycles, the stream length of every earlier synthetic benchmark, and then run on all 6600 cycles. The option is added to `run_owa_voraus.py` for this experiment; without it the horizon stays the stream length.
- **Monitors.**
  - frozen reference (`--modes frozen`), output `E36_frozen/seed<k>`;
  - RATCHET-2X with full re-arm (`--modes ratchet2 --augment --r2-rearm all`), output `E36_Xra/seed<k>`;
  - RATCHET-2X with the floored reference of E26 (`--r2-floor 2`, with full re-arm), output `E36_XraF/seed<k>`.
- **Windows.** Five consecutive windows of 1320 cycles. Window 1 is the calibrated horizon.
- **Evaluation.** `scripts/e36_eval.py`. No setting is tuned after the runs.

## Hypotheses

- **L1 (inside the horizon).** For RATCHET-2X, the share of the 40 healthy streams with any alarm in window 1 is at most 0.10 (nominal level 0.05, with room for the noise of 40 streams).
- **L2 (no growth beyond it).** For RATCHET-2X, the alarms pooled over the 40 streams in window 5 are at most twice those in window 1 plus 5.
- **L3 (floor).** RATCHET-2X with the floored reference raises no more alarms in window 5 than RATCHET-2X.
- **Reported.** Alarms per 1000 cycles in each window for the three monitors, and the share of streams with any alarm by cycle 6600.

## How the result is used

- The per-window table goes into the Supplementary Material, and the limitation on the horizon in the Discussion is replaced by the measured result.
- If L2 fails, the paper states the measured growth and that the threshold must be recalibrated within its horizon.
- If L2 holds, the paper states that the false-alarm rate did not grow up to five times the calibrated horizon on these streams, and keeps the advice to recalibrate after maintenance.
- If L3 holds, the floored reference is named as the remedy for long horizons with the measured numbers. If it fails, that advice is withdrawn.
