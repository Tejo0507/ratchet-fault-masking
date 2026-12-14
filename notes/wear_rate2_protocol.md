# E25 protocol: an onset-robust wear-rate estimate

Fixed on 15 Dec 2026 at about 01:10, before any E25 run.

## Why

E23's estimate C0 = (m_mid − r)/max(t − t_r − ℓ, 1) uses t_r, the last time the reference fell. A running minimum of healthy noise sets new lows ever more rarely, so t_r can be far before the onset, and C0 is biased low after a long healthy prefix (unit test: 0.0021 for a true 0.005).

## Candidates (all computed at the same alarm, for the attributed column; ℓ_k = (L_k − 1)/2)

- **C0:** E23's estimate.
- **C1 (last touch, lag-corrected):** t_0 = the last time m_mid ≤ r (CUSUM-style last-zero change point); ŝ = (m_mid − r)/max(t − t_0 − ℓ_mid, 1).
- **C2 (last touch, no lag):** ŝ = (m_mid − r)/max(t − t_0, 1).
- **C3 (lag difference):** ŝ = (m_mid − m_slow)/(ℓ_slow − ℓ_mid). For a ramp in steady state, an EWMA lags by ℓ_k·s.

## Stage 1: synthetic selection (no real or benchmark data)

- **Data:** 2 white-noise columns, calibration 400 rows, wear on column 0.
- **Grid:** onset ∈ {200, 400, 800}, slope ∈ {0.002, 0.005, 0.01, 0.02} σ per cycle, 40 repetitions per cell.
- **Statistic:** in each cell, e = |log(median ŝ / s)| at the first alarm after onset.
- **Selection:** the candidate with the smallest worst-case e. If that worst-case e > log 1.5, stop: ŝ remains a severity ranking (E23), and stage 2 is not run.

## Stage 2: voraus test (only if stage 1 selects a candidate)

- **Runs:** RATCHET-2X on E2LFR, no-task and tasks, slopes 0.002, 0.0005, 0.0002, 0.0001, 10 streams. Onset 120 (default, reuse E23's runs) and onset 600 → `E25_LFR_on600`.
- **H1 (onset invariance).** For the selected candidate, median ŝ(onset 600)/median ŝ(onset 120) lies in [0.8, 1.25] in ≥ 7 of 8 cells.
- **H2 (proportionality).** Every adjacent-slope ratio of medians (true 2, 2.5, 4) is within a factor 1.5 of the true ratio, in both conditions, at both onsets.
- **H3 (beats C0).** The selected candidate's worst |log| onset ratio over the 8 cells is smaller than C0's.

All results are reported.
