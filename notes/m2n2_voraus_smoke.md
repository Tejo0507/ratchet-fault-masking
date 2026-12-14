# M2N2 on voraus friction ramps: smoke run (recovered 14 Dec 2026)

The run was made with `methods/m2n2/run_m2n2.py --dataset voraus` (logs in `methods/m2n2/smoke_slope0.00{1,5}.log`). Seed 0, ramp slopes 0.001 and 0.005, stream of 332 cycles. The metrics step crashed at the time because `results/metrics/smoke_voraus_m2n2/` did not exist, so no number was written down. The score CSVs survived in `results/csv/smoke_voraus_m2n2/`, and the AUROCs below are recomputed from them (sklearn `roc_auc_score`, labels from the run's `labels.csv`).

| slope | variant | AUROC | alarms on worn cycles | alarms on healthy cycles |
|---|---|---|---|---|
| 0.001 | m2n2 (full, test-time SGD + detrending) | **0.403** | 2 | 2 |
| 0.001 | m2n2_notrend | 0.601 | 4 | 2 |
| 0.001 | m2n2_static (no updates) | 0.480 | 3 | 3 |
| 0.005 | m2n2 (full) | **0.406** | 2 | 2 |
| 0.005 | m2n2_notrend | **0.939** | 181 | 2 |
| 0.005 | m2n2_static | 0.489 | 3 | 3 |

Reading:
- The full M2N2 scores worn voraus cycles as *more normal* than healthy ones (AUROC about 0.40 at both slopes).
- At slope 0.005, the variant without detrending finds the wear clearly (AUROC 0.94, 181 alarms). The full method misses it (2 alarms), so the trend-removal step absorbs the injected ramp.
- On ME-AD the SGD masked and the detrending did not (m2n2_e1_results.md). So M2N2 masks through different components on different data.
- **Status: smoke level.** One seed, a short stream, and the static detector is weak on voraus (AUROC about 0.48). Usable as supporting evidence; a 5-seed run is needed before it goes into a main table.
