# guard_v2 design (FROZEN 2026-12-12, before any ME-AD fault-phase run)

Code: `src/fmask/strategies/guard_v2.py` (strategy name `guard_v2`). Selection: `scripts/tune_guard_v2.py`.

## Idea
1. **Anchors (same as guard).** Each task gets one frozen snapshot of the detector: R for the training task, and an AdaBN copy frozen after the task's first K=10 cycles for every other task. The monitored signal is m_t, the z-scored anchor score.
2. **Conformal p-values per task.** p_t is the conservative rank of m_t within that task's bag of the first Kb=20 monitored anchor scores, which form a burn-in hold. For healthy exchangeable data p_t is super-uniform, in every task.
3. **Pooled e-detector.** All tasks' p-values feed ONE Shiryaev-Roberts e-detector, in stream order: R ← (R + 1)·(1 + λ(1 − 2p)), with λ = 1. It alarms when R ≥ c = 1e5 and then resets R to 0. Wear affects every task, so pooling uses all tasks' evidence. The score is log10(1 + R).

Under exchangeability with independent p-values, the average run length to a false alarm is at least c. The fixed bag makes the p-values dependent, so this is approximate. On real ME-AD healthy data the nominal bound does not hold (see below), so c works as a sensitivity setting.

## Frozen hyperparameters
lams=(1.0,), kappas=() (no jump calibrator), c=1e5, pool=True, bag="fixed", K=10, Kb=20, adapt_mode="adabn" (finetune/refit for iforest, inherited from guard).

## How they were chosen (voraus-AD only + ME-AD healthy FA check)
- **Data.**
  - Anchor signals were cached for all `run_e2.py` streams: tasks/notask × 5 slopes × {ae, iforest} × 5 seeds.
  - They were also cached for the ME-AD f1 stream restricted to time_key < 0.80 (AE, seeds 0-4). These are healthy cycles only, used as a false-alarm check; no fault cycle was loaded.
- **Rule, fixed before the sweep.**
  - Feasible means 0 voraus false alarms in every run, AND a mean ME-AD healthy alarm rate of at most 3 per 1000 monitored cycles (the guard's E1 f1 level).
  - The objective is the mean voraus delay, with a miss counted as 212. Ties are broken by AUROC.
- **Round 1** (56 settings; `results/tuning_guardv2/sweep_round1.csv`).
  - Every trend-bet setting at c ≤ 1e3 had 6-55 healthy ME-AD alarms/1000, so real healthy data are not exchangeable.
  - Only jump-only settings were feasible. The best had voraus delay 59, worse than guard (36.2).
- **Round 2** (`sweep_round2.csv`; same data and rule; c up to 1e6, bets 0.1-1, jump κ 0.1/0.3).
  - Selected setting: voraus max FA 0, mean delay 36.4, AUROC 0.910, ME-AD healthy FA 2.6/1000 (per seed 2.7, 8.0, 0.3, 0.4, 1.7).
  - Guard reference on the same streams: max FA 0, delay 36.2, AUROC 0.966, ME-AD healthy 1.5-1.8/1000.
  - Per slope (AE, tasks), guard_v2 vs guard: s=0.001: 93 vs 126; s=0.002: 51 vs 59; s=0.005: 32 vs 24; s=0.02: 20 vs 9. So guard_v2 is faster on slow ramps and slower on fast ones.
- **Expectation stated before the ME-AD run.** On voraus, guard_v2 ties the guard on delay, has a lower AUROC and a slightly higher healthy FA. It is not a clear improvement, and the ME-AD run is a test, not a confirmation.

## ME-AD run (once, after this note)
E1 settings: f1 AE seeds 0-4, then all16 for ae, vae and iforest seeds 0-4. Results go to `results/csv/E1_guardv2/{f1,all16}_mid/` and voraus to `results/csv/E2_guardv2/`.
