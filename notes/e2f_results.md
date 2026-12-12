# E2F results: friction-shaped ramps, short horizon (voraus-AD)

Streams: `run_e2.py --shape friction` (growing Coulomb friction on motor torque/current of
joints 1-6, output torque sensor untouched), onset at stream cycle 120, 212 cycles after
onset, slopes 0.001-0.02 training-std per cycle. Deep: AE, seeds 0-2. OWA: friction-power
indicators, frozen settings; its "seeds" only change the bootstrap seed of the threshold (the
stream is the same), so OWA seeds are nearly identical by construction.
Source: `results/metrics/E2F_ramp_per_run.csv` (`run_e2.py metrics --shape friction --out E2F_ramp`,
`compute_metrics.py --ref label0`). Delay = cycles from onset to the first post-onset alarm, mean
over detecting seeds ("-" = all 3 missed). FA = false alarms per 1000 pre-onset cycles.

## notask (clean comparison)

| detector | FA | missed (of 3) s=0.001 / 0.002 / 0.005 / 0.01 / 0.02 | delay s=0.001 / 0.002 / 0.005 / 0.01 / 0.02 |
|---|---|---|---|
| AE frozen | 11 | 1 / 0 / 0 / 0 / 0 | 201 / 159 / 72 / 34 / 16 |
| AE finetune | 11 | 3 / 3 / 0 / 0 / 0 | - / - / 186 / 34 / 16 |
| AE finetune_recal | 8 | 3 / 3 / 0 / 0 / 0 | - / - / 74 / 24 / 16 |
| AE adabn | 14 | 3 / 2 / 0 / 0 / 0 | - / 201 / 129 / 24 / 16 |
| AE adabn_recal | 11 | 3 / 3 / 1 / 0 / 0 | - / - / 182 / 29 / 16 |
| AE guard | 0 | 3 / 0 / 0 / 0 / 0 | - / 139 / 51 / 29 / 19 |
| OWA oneway | 0 | 0 / 0 / 0 / 0 / 0 | 60 / 41 / 23 / 15 / 9 |
| OWA frozen | 0 | 0 / 0 / 0 / 0 / 0 | 65 / 39 / 23 / 14 / 9 |
| OWA symmetric | 0 | 0 / 0 / 0 / 0 / 0 | 43 / 33 / 20 / 11 / 8 |
| OWA cusum | 0 | 0 / 0 / 0 / 0 / 0 | 71 / 42 / 24 / 16 / 10 |

AE masking score (1 - rise/rise_frozen, notask): finetune 0.87-0.92 and adabn 0.77-0.90 at
s >= 0.005 (values above 1 at s <= 0.002 are where frozen's own rise is small).

## tasks (3 simulated harmless tasks)

| detector | FA | missed (of 3) s=0.001 / 0.002 / 0.005 / 0.01 / 0.02 | delay s=0.001 / 0.002 / 0.005 / 0.01 / 0.02 |
|---|---|---|---|
| AE frozen | 667 | 0 / 0 / 0 / 0 / 0 | 40 / 40 / 40 / 34 / 16 |
| AE finetune | 667 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| AE finetune_recal | 667 | 0 / 0 / 0 / 0 / 0 | 40 / 33 / 33 / 19 / 16 |
| AE adabn | 667 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |
| AE adabn_recal | 333 | 0 / 0 / 0 / 0 / 0 | 40 / 40 / 40 / 36 / 17 |
| AE guard | 0 | 2 / 0 / 0 / 0 / 0 | 198 / 134 / 57 / 29 / 18 |
| OWA oneway | 0 | 0 / 0 / 0 / 0 / 0 | 62 / 49 / 23 / 15 / 9 |
| OWA frozen | 0 | 0 / 0 / 0 / 0 / 0 | 61 / 49 / 24 / 16 / 10 |
| OWA symmetric | 0 | 0 / 0 / 0 / 0 / 0 | 57 / 43 / 22 / 13 / 9 |
| OWA cusum | 0 | 0 / 0 / 0 / 0 / 0 | 68 / 57 / 30 / 20 / 13 |

With task changes every AE baseline except guard alarms on 333-667 of 1000 healthy cycles, so
its "detections" (delay 0 or 40 = the next task change) carry no information, as in E2.

## Verdict (5 lines)

1. Yes: the deep self-updating AE strategies mask friction ramps as they masked offset ramps. In notask, finetune, finetune_recal, adabn_recal miss 3/3 at s <= 0.002 where frozen AE detects (delay 159 at 0.002), and masking scores are 0.77-0.92.
2. Friction ramps are weaker for the AE than offset ramps: frozen AE needs 159 cycles at 0.002 (offset E2: 73) and 72 at 0.005 (offset: 19), so the masking region shifts to faster slopes (adabn_recal still misses 1/3 at 0.005).
3. OWA (all four reference modes) detects every friction ramp with 0 pre-onset false alarms in both conditions, 2-4x faster than frozen AE (e.g. 41 vs 159 cycles at 0.002, notask) and unaffected by task changes.
4. On this 212-cycle horizon OWA symmetric is not slower than oneway (it is slightly faster: 43 vs 60 at 0.001): the ramps are far above its masking boundary in indicator units, so E2F cannot separate one-way from symmetric references.
5. That separation needs slower ramps over a longer horizon (E2LF, notes/e2lf_results.md).
