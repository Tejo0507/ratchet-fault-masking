# E25 results: onset-robust wear-rate estimate (stop rule fired)

Protocol: `notes/wear_rate2_protocol.md`, committed before the runs. Script: `scripts/e25_select_rate.py` (synthetic only, 40 repetitions per cell).

Median estimate divided by the true slope at the first alarm after onset:

| onset | slope | C0 (E23) | C1 | C2 | C3 |
|---|---|---|---|---|---|
| 200 | 0.002 | 1.60 | 2.24 | 2.14 | 4.08 |
| | 0.005 | 0.98 | 1.60 | 1.48 | 1.77 |
| | 0.01 | 0.63 | 1.32 | 1.16 | 1.05 |
| | 0.02 | 0.43 | 1.20 | 0.99 | 0.79 |
| 400 | 0.002 | 1.12 | 2.30 | 2.20 | 3.61 |
| | 0.005 | 0.80 | 1.63 | 1.49 | 1.87 |
| | 0.01 | 0.39 | 1.42 | 1.25 | 1.22 |
| | 0.02 | 0.23 | 1.04 | 0.87 | 0.73 |
| 800 | 0.002 | 0.93 | 2.09 | 2.00 | 3.56 |
| | 0.005 | 0.47 | 1.44 | 1.33 | 1.73 |
| | 0.01 | 0.30 | 1.34 | 1.18 | 1.18 |
| | 0.02 | 0.16 | 1.03 | 0.87 | 0.79 |

Worst-case |log(median/true)|: C0 1.854, C1 0.835, **C2 0.786**, C3 1.405. The best, C2, exceeds log 1.5 = 0.405, so **the stop rule fired**. Stage 2 (voraus) was not run, and ŝ stays a severity ranking (E23).

## Reading

- **The onset bias is fixed.** C2 (time since the mid EWMA last touched the reference) is nearly independent of the onset: at s = 0.02 it gives 0.99, 0.87 and 0.87 for onsets 200, 400 and 800, where C0 gives 0.43, 0.23 and 0.16.
- **A second bias remains: slope dependence.** Every candidate overestimates slow wear, by about 2x for C2 at s = 0.002. A slow ramp crosses the threshold only when noise also pushes up, so the first alarm is selected on an upward excursion, the same winner's-curse effect as estimating an effect size at a significance threshold. Removing it would need a conditional (truncation-aware) estimator. This is not attempted here.
- **For the paper.** ŝ ranks wear rates (E23: ρ 0.93-0.97 within a set-up). Absolute rates and time-to-limit forecasts are not claimed.
