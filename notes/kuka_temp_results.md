# E4T results: temperature covariate (explain-or-ratchet) on KUKA without the filter

Protocol and predictions: `notes/kuka_temp_protocol.md`, committed at 13:00 on 13 Dec, before any
result. Runs: `run_owa.py --dataset kuka --no-filter [--temp-covariate] --out E4T_kuka_owa_{plain,tempcov}`.
Evaluation: `scripts/e4t_eval.py` -> `results/metrics/E4T_per_run.csv`. 5 seeds.

| system | healthy stream cycles | FA / 1000 | leak alarms / seed | seeds detecting | mean delay (h) |
|---|---|---|---|---|---|
| one-way, filtered (E4, reference) | 3108 | 1.93 | 181 | 5/5 | 11.8 |
| one-way, no filter, plain | 3138 | 4.08 | 239 | 5/5 | 6.4 |
| **one-way, no filter, temperature covariate** | 3138 | **3.12** | 244 | **5/5** | 9.9 |
| frozen, no filter, plain -> covariate | 3138 | 5.29 -> 3.51 | 107 -> 78 | 5/5 | 4.9 -> 6.9 |
| symmetric, no filter, plain -> covariate | 3138 | 4.46 -> 3.19 | 214 -> 173 | 5/5 | 7.4 -> 10.9 |
| CUSUM, no filter, plain -> covariate | 3138 | 18.4 -> 17.6 | 856 -> 809 | 5/5 | 5.4 -> 8.4 |

Fitted temperature slopes (6 tasks x 3 indicators) are all <= 0 by construction; the current RMS
indicator (I1) has the largest effect (-0.002 to -0.017 per degree C), as expected from lubricant
viscosity.

## Predictions

- **Q1 (plain one-way > 5 FA/1000 without the filter): not confirmed** (4.08). Only 30 of the healthy
  stream cycles are cold fingerprints, so dropping the filter costs the one-way monitor little.
- **Q2 (covariate one-way <= 5 FA/1000 in 5/5 seeds and below plain): confirmed** (2.87-3.19 per seed,
  24% fewer false alarms than plain).
- **Q3 (covariate one-way detects the leak in 5/5 seeds, delay <= 24 h): confirmed** (5/5, 9.9 h).

## Reading

- The explain-or-ratchet step works on real data: a sign-constrained temperature term removes about a
  quarter of the false alarms of every reference type (one-way, frozen, symmetric) and keeps the leak
  detected in every seed. Because the slope may only be negative, heat produced by the fault itself can
  never explain the fault away.
- It is a model-based alternative to the authors' data filter: it keeps every fingerprint (no data is
  thrown away) at a modest false-alarm cost (3.1 vs 1.9 per 1000 with the filter).
- Caveat (disclosed in the protocol): the leak phase was already seen in E4; the new part of the data is
  the cold fingerprints, which are few in the stream.
