# E23 results: RATCHET-2X estimates the wear rate at the alarm

Protocol: `notes/wear_rate_protocol.md`, committed before the runs. Evaluation: `scripts/e23_eval.py` → `results/metrics/E23_rates.csv`. Alarms are identical to E19's (asserted), so detection is unchanged.

Median estimate ŝ at the first alarm after onset (calibration-σ units per task cycle), 10 streams per cell:

| condition | s = 0.0001 | 0.0002 | 0.0005 | 0.002 |
|---|---|---|---|---|
| no task | 0.0048 | 0.0084 | 0.0182 | 0.0593 |
| tasks | 0.0116 | 0.0215 | 0.0504 | 0.2485 |

| hypothesis | result | verdict |
|---|---|---|
| G1 Spearman ρ(ŝ, s), 80 runs | 0.824 (within condition: 0.930, 0.967) | **holds** |
| G2 medians increase with s in each condition | yes, both | **holds** |
| G3 ratio at 0.002 vs 0.0005 (true 4) in [2, 8] | 3.26 and 4.93 | **holds** |

## Reading

- **The estimate is close to proportional to the true rate.** Adjacent-slope ratios are 1.75-1.85 (true 2), 2.17-2.34 (true 2.5) and 3.26-4.93 (true 4).
- **The pooled ρ is lower than the within-condition ρ because ŝ is in σ units.** The two conditions have different healthy spreads. Within one robot set-up, which is how an operator would use it, ŝ ranks the wear rate almost perfectly.
- **Prognosis.** A rate estimate gives a time-to-limit forecast, (limit − current level)/ŝ. This is stated as a use, not tested: E23 checked the rate, not a forecast against a failure limit.

## Limitation found after the runs (unit test, synthetic)

With 400 healthy cycles before onset and true rates 0.005 and 0.02, the first-alarm estimates were 0.0021 and 0.0025. The ordering is right, but both are low and the ratio is 1.2 instead of 4. The cause is that a running minimum of stationary noise sets new lows ever more rarely, so t_r can be long before the onset, which inflates the denominator. Estimates at later alarms, after a re-arm resets t_r, were 0.0066-0.0071 and 0.047-0.055 (ratio 7-8). The absolute rate from the first alarm is therefore not reliable when the healthy period before the wear is long. The paper should present ŝ as a **severity ranking**, with its absolute scale shown only under the E23 conditions. The unit test checks ordering only.

RATCHET-2X therefore gives four outputs from one alarm, with no extra parameters: **whether** (alarm), **where** (joint, E19-E20), **what kind** (joint or robot-wide tier, E22) and **how fast** (rate, E23).
