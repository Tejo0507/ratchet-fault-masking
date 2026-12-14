# E23 protocol: wear-rate estimate at the alarm

Fixed on 15 Dec 2026 at about 01:05, before any E23 run.

## Why

RATCHET-2X's reference r_c is the running minimum of the slow EWMA. Under a wear ramp of slope s starting at τ, r_c stops falling near τ. At an alarm at time t, the column's mid-scale EWMA has risen above r_c by about s·(t − t_r − ℓ), where t_r is the last time r_c fell and ℓ = (L_mid − 1)/2 is the mid EWMA's lag. The estimate

  ŝ_c = (m_mid,c − r_c) / max(t − t_r,c − ℓ, 1)

(in calibration-σ units per task cycle, for the attributed column c) therefore estimates the degradation rate at no extra cost. Detection is unchanged; E23 asserts its alarms equal E19's.

## Runs

RATCHET-2X (E16 settings) on E2LFR ramps (80 runs: 2 conditions × 4 slopes 0.002, 0.0005, 0.0002, 0.0001 × 10 streams) → `E23_LFR`. The attribution and the estimate at the first alarm after onset are recorded.

## Hypotheses (first alarm after onset; unit-free comparisons only)

- **G1 (rank).** Spearman ρ between ŝ and the true slope over the 80 runs is ≥ 0.8.
- **G2 (order).** Within each condition, the median ŝ strictly increases with the true slope (4 slopes).
- **G3 (scale).** Within each condition, the ratio of median ŝ at slope 0.002 to median ŝ at slope 0.0005 (true ratio 4) lies in [2, 8].

All results are reported. If G1 or G3 fails, the estimate is reported as an ordinal severity score only.
