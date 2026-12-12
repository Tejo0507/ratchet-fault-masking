# Wear labels against the raw joint-3 torque (ME-AD family 1)

Script: `scripts/torque_labels_figure.py`. Figure: `paper/figures/figS1_mead_f1_torque_labels.{png,pdf}` (300 dpi). Table: `results/metrics/torque_labels_f1.csv`.

## What is shown
- **Signal.** The per-cycle RMS of the measured joint-3 motor torque (`tau3_torque`, Nm) for each family-1 op, over the time key. No detector touches this signal, so it checks the labels from the physics side.
- **Smoothing.** Grey points are cycles and the black line is a rolling median of 50 cycles.
- **Zones** (`dataset_mid`, `src/fmask/data/me_ad.py`):
  - green: the healthy reference window, 0.50 ≤ time key < 0.80, label 0;
  - orange: slow wear, time key ≥ 0.80 but not in the last 50 files (label −1, scored as the slow phase);
  - red: final wear, the last 50 files of each op (label 1).

## Numbers (median RMS, shifts in units of the reference-window SD)

| op | reference median [Nm] | ref SD | slow median | slow shift (SD) | last fifth of slow phase (SD) | final median | final shift (SD) |
|---|---|---|---|---|---|---|---|
| 1050 | 168.46 | 0.83 | 169.20 | 0.89 | 1.47 | 175.79 | 8.82 |
| 1051 | 158.10 | 0.68 | 158.52 | 0.61 | 1.29 | 171.22 | 19.18 |
| 1052 | 188.77 | 0.75 | 189.47 | 0.94 | 1.79 | 209.00 | 27.13 |
| 1053 | 162.29 | 0.79 | 162.80 | 0.64 | 1.33 | 177.58 | 19.35 |
| 1100 | 191.69 | 0.76 | 192.99 | 1.70 | 2.36 | 200.43 | 11.47 |
| 1101 | 183.25 | 0.89 | 184.27 | 1.15 | 1.72 | 197.64 | 16.21 |
| 1102 | 217.34 | 1.13 | 218.95 | 1.43 | 2.15 | 241.24 | 21.20 |
| 1103 | 183.53 | 1.20 | 184.32 | 0.67 | 1.15 | 199.70 | 13.49 |

Counts per op: 579-624 reference cycles, 339-361 slow-phase cycles, 50 final cycles.

## Reading (honest)
1. **The slow phase is a real but small physical change.**
   - In every op the median torque in the slow phase is above the reference: +0.6 to +1.7 reference SDs. It grows to +1.2 to +2.4 SDs in the last fifth of the phase.
   - The final phase is much larger: +9 to +27 SDs.
   - This matches the detector results: the frozen AE's slow-phase rise is small (+0.23 z), while the final phase is detected at once.
2. **The healthy reference drifts down slightly.** From the start of the stream to about 0.78 the torque falls slowly in most ops (run-in / friction settling). So "healthy" is not perfectly stationary. This is one reason why real healthy data break exchangeability (`guard_v2_guarantee.md`).
3. **There is a small step at time key ≈ 0.80** in several ops (clearest in 1050, 1100 and 1102). Our cut sits exactly there. From this signal alone we cannot tell whether the step is the start of wear, a break in the recording, or a maintenance/temperature event. The labels were fixed from this time axis and the torque evidence (`me_ad_data.md`), and the label-sensitivity check (`label_sensitivity.md`) shows that moving the cut to 0.75 or 0.85 changes no conclusion. But the paper should describe the slow phase as **"the late-campaign period before the final files, in which the torque rises slowly"**, not as a verified wear-onset time.
4. **The steep rise starts a little before the red zone.** In most ops the torque begins to climb steeply in the last part of the orange zone, just before the final 50 files. So the end of the "slow" window already contains the start of the fast phase. This works against masking: it gives the self-updating detectors their easiest slow-phase signal. Their slow-phase alarm rates are nevertheless near zero (finetune 0.000, finetune_recal 0.013, M2N2 0.001, against 0.137 for frozen AE), so the masking finding is conservative with respect to this choice.

## Use in the paper
- Supplementary figure S1, with the caption from points 1, 3 and 4.
- Methods: describe the labels as fixed from the time axis and this torque signal, before any detector output, and cite the sensitivity check.
