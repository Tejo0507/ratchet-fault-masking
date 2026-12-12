# two_level design (protocol written 2026-12-12, before any two_level run and before any ME-AD run)

Code: `src/fmask/strategies/two_level.py` (strategy `two_level`). Selection: `scripts/tune_two_level.py`.

## Idea
- **Level 1 (proposer):** finetune_recal, library defaults. Fast on sharp changes, but fires on every task change and learns slow wear away.
- **Level 2 (evidence):** the anchor guard, library defaults. Its per-task CUSUM statistic S_t is invariant to task steps and grows with persistent drift.
- **Rule:** `alarm_t = guard_alarm_t OR ( level-1 alarm in cycles t-w+1..t AND S_t >= h_c )`. The guard confirms a level-1 proposal once it holds partial trend evidence (h_c below the guard's own h = 10), and raises alarms alone when its evidence is complete.

Both levels are the unchanged library strategies with the same seed, so two_level's alarms are a deterministic function of the finetune_recal alarms and the guard scores/alarms on the same stream. Selection is therefore done offline on existing score CSVs.

## Selection protocol (fixed before the sweep)
- **Data: voraus-AD only.** `results/csv/E2_ramp` (332-cycle stream) and `results/csv/E2L_ramp` (1320-cycle stream, 1200 cycles after onset): finetune_recal + guard CSVs, conditions tasks/notask, slopes 0.02-0.001, detectors ae and iforest, seeds 0-4. No ME-AD data of any kind is used.
- **Grid:** h_c in {0.5, 1, 1.5, 2, 3, 4, 5, 6, 8}; w in {1, 5, 10, 20}.
- **Feasible:** zero pre-onset alarms in every voraus run (E2 and E2L) **at h_c / 1.5** with the same w. This is a safety margin: the pre-onset window has only 120 cycles, so plain "0 alarms" is a weak bound.
- **Objective:** mean E2L detection delay over all runs (ae + iforest, tasks + notask, 5 slopes, 5 seeds), with a miss counted as 1200 cycles.
- **Ties:** larger h_c, then smaller w.
- After selection the values are written below and frozen as the defaults in `two_level.py`. Then two_level is run once on the ME-AD family-2 stream (held-out test) and once on family 1 (secondary, seen before).

## Sweep result and amendment 1 (2026-12-12, voraus only, before any ME-AD run)
- Sweep data: 100 E2 runs + 100 E2L runs (finetune_recal + guard). Output: `results/tuning_two_level/sweep.csv`.
- **No grid point was feasible.** At every h_c ≤ 8, two_level gives pre-onset alarms at h_c / 1.5 (at h_c = 8 it has 0 alarms itself, but 60-180 at h_c / 1.5 = 5.3). The guard's healthy CUSUM often reaches 5-6 sigma before onset, and under task changes level 1 fires on 2/3 of healthy cycles, so any low h_c confirms task alarms.
- **Amendment (written before the extended sweep was read for selection):** extend the grid with h_c in {10, 12, 15, 20}. Keep the same feasibility rule, objective and ties. This is still voraus-only.
- Extended result: every h_c ≥ 10 is feasible. The best setting is **h_c = 10, w = 20**, with E2L objective 33.3 cycles (E2: 33.3), 0 misses, and 0 pre-onset alarms, also at h_c / 1.5. For comparison, the guard alone scores 36.2 on the same E2L runs.

## Selected hyperparameters (FROZEN 2026-12-12)
- `h_c = 10`, `w = 20`. Level 1 is finetune_recal with library defaults; level 2 is the guard with library defaults (h = 10, k = 0.5, MK α = 0.01, K = 10, Kb = 20).

What this means: h_c equals the guard's own h. So two_level is "the guard, but a CUSUM crossing alone (without Mann-Kendall agreement) is enough if finetune_recal alarmed within the last 20 cycles". On voraus the gain over the guard is small, about 3 cycles of mean delay. The low-h_c "fast confirmation" idea did not survive the voraus false-alarm check.

**Expectation stated before ME-AD.** two_level has a delay at most the guard's and false alarms at least the guard's, close to guard_nomk wherever finetune_recal alarms often. Expect a small change from guard, not a large one.
