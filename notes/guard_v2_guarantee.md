# guard_v2: what false-alarm guarantee can we honestly claim? (12 Dec 2026)

Script: `scripts/guarantee_check.py`. It reproduces every number in this note, uses fixed seeds and prints a summary. It writes:
- tables to `results/guarantee_check/*.csv`;
- the figure `notes/guard_v2_guarantee.png` (300 dpi).

Run it with `FMASK_DEVICE=cpu python scripts/guarantee_check.py`. It takes about 5.5 min on 4 CPU workers.

Nothing in `src/` was changed. The frozen guard_v2 p-values and e-detector come from the library (`GuardV2Strategy.pvalues_from_signal`, `edetect`, `trend_e`). The two new variants below exist only in the script. The synthetic simulation is a vectorised copy of the library code. A check at the start of the script (step 0) asserts that it gives bit-identical p-values, alarm counts and first-alarm times to the library on 3 × 20 000 i.i.d. cycles at c = 1e2 and 1e3.

No ME-AD fault data were used. ME-AD enters only through the existing cached anchor signals of the f1 healthy segment (time_key < 0.80; `results/tuning_guardv2/cache/mead_f1_healthy__ae__seed*.npz`). That is exactly what the design note used.

## 1. Plain-English summary
- **What the e-detector can guarantee.** The Shiryaev-Roberts (SR) e-detector in guard_v2 has a real, simple guarantee: *at most T/c false alarms are expected in any T monitored cycles*, so the average run length to a false alarm (ARL) is at least c. The guarantee needs one condition: **given everything seen so far, each new p-value must have mean at least 1/2.**
- **The frozen guard_v2 does not meet that condition, even on perfect i.i.d. data.** Its p-values all use one fixed bag of 20 burn-in scores per task. If that bag happens to be "low", every later p-value tends to be small.
  - This happens to **35.0% of bags** (exact).
  - In our simulation with i.i.d. scores, the frozen design makes **25 times** more false alarms than the bound allows at c = 1e5 (Table 2).
  - So the frozen guard_v2 has **no** ARL ≥ c guarantee, even under ideal assumptions.
- **A correct fix exists: calibration-conditional p-values** (Bates et al. 2023). Map each p-value up by a fixed function h before betting. Then, with probability at least 1 − δ over the burn-in bags, the conditional guarantee holds: E[#false alarms in T cycles | bags] ≤ T/c, so ARL ≥ c.
  - The price, with only 20 bag scores, is less evidence per cycle. The voraus mean delay rises from 36.4 to 45.3 cycles with our cheaper "shift" version, and to 65.7 with the Simes version.
- **On real healthy robot data, no version has a guarantee, because the data are not exchangeable.** On ME-AD f1 healthy cycles the anchor scores are autocorrelated (median lag-1 correlation 0.39) and trend within 95% of tasks.
  - The mean p-value is 0.43, below the required 1/2. So the e-values have average 1.15 instead of ≤ 1, and every variant whose bets are not extremely conservative breaks the bound by a large factor.
  - This includes the "growing bag" variant, which is valid under exchangeability. So the failure on real data is caused by the data, not by the bag.

## 2. Theory

### 2.1 Set-up and notation
- **The guard_v2 pipeline.** For each task j, the first Kb = 20 monitored anchor scores form the bag B_j. For each later monitored cycle t of task j:
  p_t = (1 + #{i ∈ B_j : B_i > m_t}) / (Kb + 1) ∈ {1/21, …, 21/21}.
  This is `conformal_p` with u = 1, for continuous scores (ties have probability 0).
- **One pooled SR e-detector** runs over all tasks in stream order:
  e_t = 1 + λ(1 − 2 p_t), with λ = 1;  R_t = (R_{t−1} + 1)·e_t;  alarm when R_t ≥ c, then R_t := 0.
- **Notation.** F_{t−1} is everything observed before cycle t. A_T is the number of alarms in the first T monitored cycles. N is the cycle of the first alarm.

### 2.2 Result A: SR e-detector with resets (the bound we want)
**Statement.** Suppose that for every t, e_t ≥ 0 and E[e_t | F_{t−1}] ≤ 1, i.e. the e_t are *sequential e-values* under the null. Then for every horizon T:
1. E[A_T] ≤ T / c. In particular, P(any false alarm in the first T cycles) ≤ T / c.
2. E[N] ≥ c, and the same holds for every inter-alarm time after a reset. This is the classic "ARL ≥ c".

**Why (short proof).**
- Before a possible reset, E[R_t | F_{t−1}] = (R_{t−1} + 1)·E[e_t | F_{t−1}] ≤ R_{t−1} + 1.
- An alarm means R_t ≥ c before it is set to 0, so (R_t after the reset) + c·1{alarm at t} ≤ R_t before the reset.
- Together, S_t = R_t + c·A_t − t is a supermartingale with S_0 = 0. Hence E[R_T] + c·E[A_T] ≤ T, which gives (1) because R_T ≥ 0.
- For (2), apply the same inequality at the bounded stopping time N ∧ T: c·P(N ≤ T) ≤ E[N ∧ T]. Let T → ∞. If P(N < ∞) = 1 this gives c ≤ E[N]; otherwise E[N] = ∞.

**Literature.** This is the ARL guarantee of the SR e-detector of Shin, Ramdas & Rinaldo:
- the e-detector is their Definition 2.2;
- the SR recursion M_n = L_n·(M_{n−1} + 1) is their Definition 2.11;
- the guarantee E[N*] ≥ 1/α for N* = inf{n : M_n ≥ 1/α} is their Theorem 2.4.

Result A(1) is the finite-horizon version with resets that guard_v2 actually runs. We derived it above and did not take it from the paper.

### 2.3 Result B: when is the trend bet an e-value?
For λ ∈ [0, 1], e = 1 + λ(1 − 2p) ≥ 0 for any p ∈ [0, 1], and

E[e_t | F_{t−1}] ≤ 1  ⇔  E[p_t | F_{t−1}] ≥ 1/2.

A conditionally super-uniform p-value, P(p_t ≤ u | F_{t−1}) ≤ u for all u, has E[p_t | F_{t−1}] = ∫ P(p_t > u | F_{t−1}) du ≥ 1/2. So **independent super-uniform p-values give ARL ≥ c**, and in fact only the conditional *mean* of p matters for this bet.

- **Growing bag** (`bag="grow"`): each new score is ranked against all earlier scores of its task. If the scores of each task are exchangeable and continuous, these ranks are independent and uniform (conformal test martingales: Vovk 2021; Volkhonskiy et al. 2017; Vovk et al. 2021). The conservative p-value (u = 1) is never smaller than the smoothed one, so E[e_t | F_{t−1}] ≤ 1 and Result A holds.
  - Pooling several tasks keeps this valid if the task sub-streams are independent of each other.
  - The cost is that the bag absorbs the drift. That is exactly the fault-masking effect this paper is about, which is why guard_v2 froze the bag.
- **Fixed bag (frozen guard_v2).** Given the bag, the later p-values are i.i.d. (for i.i.d. scores), with conditional mean
  E[p_t | bag] = (1 + S)/(Kb + 1),  where S = Σ_i F(B_i) is a sum of 20 i.i.d. U(0,1) variables.
  - Marginally, p_t is uniform on {1/21, …, 1} and E[e_t] = 20/21 = 0.952. That is the "approximately valid" argument in the design note.
  - But past p-values reveal the bag, so E[p_t | F_{t−1}] is not ≥ 1/2 in general. Whenever S < 9.5, E[e_t | bag] > 1, and R_t − t grows on average instead of shrinking.
  - P(S < 9.5) is the Irwin-Hall CDF at 9.5, which is exactly **0.3503**. **So about one bag in three makes the frozen detector's null drift positive.** Result A does not apply, and Section 3.1 shows that the bound is in fact violated.

### 2.4 Result C: calibration-conditional p-values (the fix)
**Bates et al. 2023, Section 3.**
- Let U_(1) ≤ … ≤ U_(n) be the order statistics of n i.i.d. U(0,1) variables. Choose b_1 ≤ … ≤ b_n with P(U_(1) ≤ b_1, …, U_(n) ≤ b_n) ≥ 1 − δ (their eq. 10).
- Set h(k/(n+1)) = b_k for k ≤ n and h(1) = 1 (their eq. 11). The adjusted p-value is p~ = h(p).
- Their Theorem 4: with probability ≥ 1 − δ over the calibration set, P(p~ ≤ u | calibration set) ≤ u for all u.
- Given the calibration set, different test points are independent (their Section 1.2). This needs **i.i.d.** test points that are independent of the calibration set; exchangeability alone is not enough.

**Consequence for guard_v2.** Assume the monitored scores within each task are i.i.d. and continuous, and that tasks are independent. Give each of the J task bags failure probability δ/J. Then with probability ≥ 1 − δ over the J burn-in bags, *conditionally on the bags*:
- the adjusted p-values are independent and super-uniform;
- E[e_t | F_{t−1}, bags] ≤ 1;
- so Result A holds conditionally: E[A_T | bags] ≤ T/c and E[N | bags] ≥ c.

In words: "with probability at least 1 − δ, the burn-in we actually got gives ARL ≥ c."

Two concrete choices of h were evaluated (Kb = n = 20):
1. **`ccv_simes`**: the Simes band of Bates et al., their Proposition 2 with k = n/2 = 10.
   b_{n+1−i} = 1 − δ^{1/k}·[i(i−1)⋯(i−k+1) / (n(n−1)⋯(n−k+1))]^{1/k}
   We checked eq. 10 for it with an exact dynamic-programming computation: the coverage is 0.9000 / 0.9667 / 0.9875 for δ = 0.1 / 0.0333 / 0.0125.
   - For δ = 0.1: b = 0.206, 0.259, 0.312, 0.366, 0.42, 0.474, 0.529, 0.584, 0.641, 0.7, 0.764, and **1 for the last 9 values**.
   - So any p ≥ 12/21 becomes p~ = 1, which gives e = 0 and wipes R.
   - This variant is valid for *any* calibrator, but it is very conservative for our bet.
2. **`ccv_shift` (ours, specific to the trend bet)**: p~ = min(1, p + a).
   - By Result B we only need E[p~ | bag] ≥ 1/2, not full super-uniformity.
   - Given the bag, the probabilities P(p = k/21 | bag) are the 21 spacings of 20 uniforms, which follow a Dirichlet(1, …, 1) distribution.
   - We choose a as the (1 − δ)-quantile of the smallest shift that makes E[min(1, p + a) | bag] ≥ 1/2. It is computed by seeded Monte Carlo with 2·10^6 draws. f(a) is piecewise linear, so it is solved exactly inside each sample.
   - The guarantee has the same form as Result C, but the 1 − δ level is accurate only up to Monte Carlo error (the standard error of the coverage is 2.1·10^-4 at δ = 0.1).

**Table 1: cost of the adjustment** (`theory_cost.csv`). "max e" is the largest e-value one cycle can give (the most evidence per cycle). "marginal E[e]" is the average e-value under the null: lower means a faster decay of R on healthy data, but also less sensitivity.

| Kb | δ per bag | fixed: min p / max e | Simes: b_1 / max e / marginal E[e] | shift: a / max e / marginal E[e] |
|---|---|---|---|---|
| 20 | 0.1 | 0.0476 / 1.9048 | 0.2057 / 1.5887 / 0.5473 | 0.0573 / 1.7902 / 0.8442 |
| 20 | 0.0333 (J = 3 tasks) | 0.0476 / 1.9048 | 0.2883 / 1.4234 / 0.4904 | 0.0926 / 1.7195 / 0.7802 |
| 20 | 0.0125 (J = 8 tasks) | 0.0476 / 1.9048 | 0.3548 / 1.2904 / 0.4446 | 0.1183 / 1.6682 / 0.7360 |
| 100 | 0.1 | 0.0099 / 1.9802 | 0.0450 / 1.9100 / 0.6241 | 0.0322 / 1.9158 / 0.9271 |
| 200 | 0.1 | 0.0050 / 1.9900 | 0.0228 / 1.9545 / 0.6342 | 0.0238 / 1.9424 / 0.9481 |

Rows for Kb > 20 use 2·10^5 Monte Carlo draws for a. With Kb = 20 the guaranteed version gives up a lot of evidence per cycle; with a bag of 100-200 the cost almost disappears. A larger bag means a longer burn-in hold, which we did not evaluate.

### 2.5 What exchangeability means for robot cycles
- **Definition.** A sequence of anchor scores is *exchangeable* if every reordering of it has the same joint distribution: the order of the cycles carries no information. i.i.d. cycles are the standard example. A Bates-type conditional guarantee needs i.i.d. scores; Result A with a growing bag needs only exchangeability.
- **Why healthy robot data break it:**
  1. **Slow normal changes.** Warm-up of motors and gearboxes changes friction and currents. Ambient temperature, lubricant state, sensor offsets and production campaigns also change. These create trends and level shifts, and a bag taken early in the task is then not representative of later healthy cycles.
  2. **Autocorrelation.** Consecutive cycles share thermal and mechanical state, so neighbouring scores are similar. Runs of small p-values then occur far more often than under independence, and SR is built to react to exactly such runs.
  3. **The anchor itself.** Each task's anchor is adapted on the first K = 10 cycles, and the bag is the next 20. Anything that changes after that window looks like evidence.
- **Note.** Wear is precisely a slow trend, so a test that flags non-exchangeability cannot tell healthy slow change from wear. This is the core difficulty of the paper's setting, not a bug in guard_v2.

## 3. Empirical checks

### 3.1 Synthetic i.i.d. scores (the ideal case)
- **Design.** 1000 independent runs (4 workers × 250, seeds [20261212, worker]), each with its own 20-score bag of U(0,1) scores, followed by T = 10^6 monitored i.i.d. cycles. All variants use the same scores; c ∈ {1e2, 1e3, 1e4, 1e5}, with reset after each alarm. δ = 0.1 (one task).
- **The growing bag** is simulated through its exact law: independent ranks, uniform on {1..n_t}/n_t.
- **Column meanings.**
  - "alarms per c cycles" = c·A_T/T, pooled over runs. **Result A says it is ≤ 1 when it applies.**
  - "bad bags" = runs whose bag gives E[e | bag] > 1, computed exactly from the bag.

**Table 2** (`synthetic_summary.csv`):

| variant | c | alarms per c cycles (bound ≤ 1) | cycles per alarm | runs with first alarm ≤ c | bad bags | alarms per c, good bags | alarms per c, bad bags |
|---|---|---|---|---|---|---|---|
| fixed (frozen) | 1e2 | 0.82 | 122 | 0.415 | 0.355 | 0.26 | 1.84 |
| fixed (frozen) | 1e3 | **1.78** | 561 | 0.407 | 0.355 | 0.15 | 4.74 |
| fixed (frozen) | 1e4 | **5.89** | 1 697 | 0.382 | 0.355 | 0.10 | 16.41 |
| fixed (frozen) | 1e5 | **25.16** | 3 975 | 0.382 | 0.355 | 0.08 | 70.72 |
| ccv_simes | 1e2 | 0.0057 | 1.75·10^4 | 0.005 | 0.000 | 0.0057 | – |
| ccv_simes | 1e3 | 0.0010 | 1.01·10^6 | 0.001 | 0.000 | 0.0010 | – |
| ccv_simes | 1e4 | 0.0003 | 3.57·10^7 | 0.000 | 0.000 | 0.0003 | – |
| ccv_simes | 1e5 | 0 (0 alarms in 10^9 cycles) | – | 0.000 | 0.000 | 0 | – |
| ccv_shift | 1e2 | 0.28 | 362 | 0.189 | 0.103 | 0.15 | 1.35 |
| ccv_shift | 1e3 | 0.33 | 3 039 | 0.145 | 0.103 | 0.08 | 2.48 |
| ccv_shift | 1e4 | 0.65 | 1.54·10^4 | 0.138 | 0.103 | 0.05 | 5.82 |
| ccv_shift | 1e5 | **1.81** | 5.54·10^4 | 0.124 | 0.103 | 0.04 | 17.20 |
| grow | 1e2 | 0.79 | 127 | 0.455 | – | – | – |
| grow | 1e3 | 0.79 | 1 260 | 0.511 | – | – | – |
| grow | 1e4 | 0.79 | 1.27·10^4 | 0.535 | – | – | – |
| grow | 1e5 | 0.79 | 1.26·10^5 | 0.543 | – | – | – |

**Reading Table 2:**
- **Frozen fixed bag.** The unconditional bound fails from c = 1e3 upward, and by a factor of 25 at c = 1e5. All the excess comes from the 35.5% of bad bags (the exact value is 35.0%), whose rates are 2-71 times the bound. Good bags stay under the bound.
  - The median first-alarm time at c = 1e5 is 822 682.5 cycles, but 38% of runs alarm within the first c cycles.
- **Growing bag** (valid under exchangeability). 0.79 alarms per c cycles at every c, so the bound holds with some slack.
- **ccv_shift.** Bad bags are 10.3% of runs, matching δ = 0.1: 1000 runs give a standard error of 0.009. In the good bags (≥ 1 − δ of runs) the rate is far below the bound, 0.04-0.15, so the *conditional* guarantee holds.
  - The *unconditional* rate is not guaranteed and does exceed 1 at c = 1e5 (1.81), because of the remaining ~10% of bad bags. That is exactly what "with probability 1 − δ" means.
  - The fraction of runs with more than T/c alarms is 0.075-0.096, all ≤ δ.
- **ccv_simes.** It never had a bad bag and is far below the bound (0 alarms at c = 1e5), but it pays a large delay cost (Section 3.4).

### 3.2 Real healthy streams: false alarms vs c
- **Healthy streams.** All variants use the frozen anchors and the library p-values, at δ = 0.1 in total, i.e. δ/J per task bag.
- **voraus.** The E2 stream (332 cycles) and the E2L stream (1320 cycles; after cycle 332 it is a seeded resample with replacement of the 332) with **slope 0, so no ramp and every cycle healthy**. Anchors are fitted through the library for seeds 0-4, AE and Isolation Forest, under the tasks/notask conditions (cache: `results/guarantee_check/cache/`).
- **ME-AD f1 healthy.** AE, seeds 0-4: 60 740 monitored cycles, 8 tasks.
- **Sanity check.** The frozen variant at c = 1e5 reproduces the design note's ME-AD per-seed rates: 2.7, 8.0, 0.3, 0.4, 1.6 per 1000. The note lists the last one as 1.7; the exact value is 20 alarms / 12 148 cycles = 1.646.

**Table 3: ME-AD f1 healthy, false alarms per 1000 monitored cycles** (5 seeds pooled; bound = 1000/c). Entries in **bold** exceed the bound.

| c | bound | fixed (frozen) | ccv_simes | ccv_shift | grow |
|---|---|---|---|---|---|
| 1e2 | 10 | **20.96** | 0.43 | 5.75 | **23.36** |
| 1e3 | 1 | **7.71** | 0.10 | **1.58** | **9.19** |
| 1e4 | 0.1 | **4.07** | 0.016 (1 alarm) | **0.89** | **5.29** |
| 1e5 | 0.01 | **2.62** | 0 | **0.43** | **3.57** |
| 1e6 | 0.001 | **1.93** | 0 | **0.30** | **2.67** |

- At c = 1e5 the frozen guard_v2 exceeds its nominal bound by a factor of 262, and the growing bag by 357. Even ccv_shift is 43 times over.
- Only ccv_simes stays below the bound here. It has 0 alarms in 60 740 cycles at c ≥ 1e5, which is also consistent with the bound simply because the horizon is short. **But the conditions behind the guarantee do not hold on these data (Section 3.3), so this is an empirical observation, not a guarantee.**

**Table 4: voraus healthy streams, total false alarms (5 seeds pooled) at c = 1e2 / 1e3 / 1e4 / 1e5.** Monitored cycles are given per set.

| stream (cycles) | fixed (frozen) | ccv_simes | ccv_shift | grow |
|---|---|---|---|---|
| E2 tasks, AE (1260) | 2 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 5 / 1 / 0 / 0 |
| E2 tasks, iforest (1260) | 17 / 4 / 3 / **1** | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 18 / 5 / 2 / 0 |
| E2 notask, AE (1560) | 7 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 14 / 1 / 0 / 0 |
| E2 notask, iforest (1560) | 36 / 12 / 8 / **5** | 0 / 0 / 0 / 0 | 14 / 4 / 2 / 0 | 33 / 10 / 7 / **5** |
| E2L tasks, AE (6200) | 32 / 3 / 0 / 0 | 0 / 0 / 0 / 0 | 2 / 0 / 0 / 0 | 39 / 3 / 0 / 0 |
| E2L tasks, iforest (6200) | 71 / 15 / 3 / **1** | 0 / 0 / 0 / 0 | 8 / 0 / 0 / 0 | 49 / 6 / 2 / 0 |
| E2L notask, AE (6500) | 36 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 3 / 0 / 0 / 0 | 47 / 3 / 0 / 0 |
| E2L notask, iforest (6500) | 121 / 30 / 12 / **5** | 0 / 0 / 0 / 0 | 42 / 4 / 2 / 0 | 62 / 10 / 7 / **5** |

**Reading Table 4.**
- **The bound.** With N monitored cycles the expected number of alarms is at most N/c (column `bound_alarms` in `real_summary.csv`): for example 12.6 / 1.26 / 0.126 / 0.013 for E2 tasks.
- **voraus AE streams** are consistent with the bound for every variant.
- **Isolation Forest streams** are not. The frozen guard_v2 has 5 alarms at c = 1e5 in 1560 E2 notask cycles, against an expected bound of 0.016 (4 of 5 seeds alarm), and 5 alarms in 6500 E2L notask cycles. The growing bag behaves the same.
- **Earlier report.** The design note's "0 voraus false alarms" referred to the 120 pre-onset cycles of the ramp streams. On the full healthy no-ramp streams, the frozen guard_v2 does make false alarms with Isolation Forest.

### 3.3 How badly is exchangeability violated?
Per (run, task), on the monitored (non-hold) anchor scores:
- lag-1 autocorrelation ρ1;
- Kendall's τ of score against time, a rank test for trend, which is exact under exchangeability;
- the mean fixed-bag p-value, which **must be ≥ 0.5** for the bet to be an e-value;
- the share of p = 1/21, i.e. the new score is above the whole bag (1/21 = 0.048 if exchangeable);
- the mean e-value (ideal 20/21 = 0.952; **> 1 means R drifts upward on healthy data**).

**Table 5** (`exchangeability_summary.csv`):

| set | tasks | median n | median ρ1 | trend p < 0.05 | median abs τ | mean p | share p = 1/21 | mean e | tasks with mean e > 1 |
|---|---|---|---|---|---|---|---|---|---|
| ME-AD f1 healthy (AE) | 40 | 1536 | **0.394** | **0.950** | 0.271 | **0.426** | **0.213** | **1.149** | 0.675 |
| voraus E2 tasks (AE) | 15 | 110 | −0.026 | 0.000 | 0.040 | 0.541 | 0.003 | 0.919 | 0.267 |
| voraus E2 tasks (iforest) | 15 | 110 | −0.026 | 0.333 | 0.070 | 0.500 | 0.040 | 1.000 | 0.533 |
| voraus E2 notask (AE) | 5 | 332 | 0.024 | 0.000 | 0.022 | 0.522 | 0.022 | 0.957 | 0.000 |
| voraus E2 notask (iforest) | 5 | 332 | 0.017 | **1.000** | 0.128 | **0.458** | 0.097 | **1.084** | 1.000 |
| voraus E2L tasks (AE) | 15 | 430 | 0.048 | 0.000 | 0.019 | 0.538 | 0.008 | 0.923 | 0.333 |
| voraus E2L tasks (iforest) | 15 | 430 | 0.018 | 0.133 | 0.031 | 0.511 | 0.041 | 0.978 | 0.667 |
| voraus E2L notask (AE) | 5 | 1320 | 0.041 | 0.000 | 0.017 | 0.518 | 0.022 | 0.965 | 0.000 |
| voraus E2L notask (iforest) | 5 | 1320 | 0.046 | 0.000 | 0.007 | **0.460** | 0.095 | **1.080** | 1.000 |

**Reference.** On i.i.d. N(0,1) scores (200 tasks × 1500), median ρ1 = 0.001 and the trend test rejects for 0.065 of tasks.

- **ME-AD healthy data are clearly not exchangeable.**
  - The scores are strongly autocorrelated and trend in 95% of tasks.
  - A new healthy score beats the whole 20-cycle bag 21% of the time instead of 4.8%.
  - The average e-value is 1.15, so the SR statistic *grows* on healthy data.
  - Under these conditions no conformal construction (fixed, growing or calibration-conditional) can give the nominal ARL. That explains why, in the design note's round-1 sweep, every trend-bet setting at c ≤ 1e3 gave 6-55 alarms/1000.
- **voraus AE scores look exchangeable.** Isolation Forest scores are mildly non-exchangeable: mean p 0.46, mean e 1.08 on notask. This is likely because the anchors are refits on few cycles (see guard_v2_results.md); we did not test this.

### 3.4 Delay cost of the guaranteed variants (voraus E2 ramps, tuning data)
The setting is c = 1e5 on the existing cached anchor signals (`results/tuning_guardv2/cache`): 2 conditions × 5 slopes × {AE, iforest} × 5 seeds = 100 runs. A miss counts as 212 cycles. These are the data guard_v2 was tuned on, so the fixed-bag numbers are optimistic.

**Table 6** (`delay_summary.csv`, `delay_runs.csv`):

| variant | max FA/1000 (pre-onset) | mean delay | missed | mean AUROC |
|---|---|---|---|---|
| fixed (frozen guard_v2) | 0 | 36.4 | 0 / 100 | 0.910 |
| ccv_shift | 0 | 45.3 | 0 / 100 | 0.935 |
| ccv_simes | 0 | 65.7 | 0 / 100 | 0.946 |

AE, tasks condition, mean delay per slope:

| variant | s = 0.001 | 0.002 | 0.005 | 0.01 | 0.02 |
|---|---|---|---|---|---|
| fixed (frozen guard_v2) | 93.0 | 51.2 | 31.8 | 24.2 | 19.6 |
| ccv_shift | 107.4 | 61.4 | 36.0 | 28.4 | 23.2 |
| ccv_simes | 144.8 | 81.8 | 47.4 | 39.6 | 33.8 |

- The fixed-bag run reproduces the design note: delay 36.4, AUROC 0.910.
- The guaranteed variants miss nothing but are slower: mean delay × 1.245 for ccv_shift and × 1.803 for ccv_simes (printed as `delay_vs_fixed`), i.e. +24% and +80%.
- The AUROC is higher for both. The upward shift of p makes R decay faster on healthy cycles, so the pre-onset scores are lower. We did not investigate this further.
- They were **not** run on ME-AD fault data, as required.

## 4. What we can and cannot claim (paragraph for the paper)
> guard_v2 converts per-task conformal p-values into a pooled Shiryaev-Roberts e-detector. If, conditionally on the past, every p-value has mean at least 1/2, then the e-detector with resets satisfies E[#false alarms in T cycles] ≤ T/c, so the average run length to a false alarm is at least c (Shin, Ramdas & Rinaldo, 2023, Thm. 2.4; resets by the same supermartingale argument).
>
> The frozen guard_v2 computes all p-values of a task against one fixed bag of 20 burn-in scores. This makes them dependent, and the condition fails with probability 0.35 over the burn-in, even for i.i.d. healthy data. In simulation with i.i.d. scores it exceeds the nominal false-alarm bound by a factor of 25 at c = 10^5, so we do **not** claim ARL ≥ c for it; c is a sensitivity setting.
>
> Replacing p by a calibration-conditional p-value (Bates et al., 2023) restores a guarantee of the form "with probability at least 1 − δ over the burn-in, ARL ≥ c". This holds under the assumption that healthy cycles are i.i.d. within each task and independent across tasks. The price, with a 20-cycle bag, is a 24-80% longer detection delay on our voraus benchmark.
>
> Real healthy robot data violate the assumption. On ME-AD healthy cycles the anchor scores are autocorrelated (median lag-1 correlation 0.39) and trend in 95% of tasks, and the mean p-value is 0.43 < 1/2. Every variant except the very conservative Simes adjustment then exceeds the nominal false-alarm bound by factors of 43-357 at c = 10^5, the growing-bag variant included. We therefore report empirical false-alarm rates on held-out healthy data as the operative evidence, and treat the e-detector bound as a guarantee only for exchangeable (resp. i.i.d.) healthy data.

**Do not claim:**
- that guard_v2's false-alarm rate is controlled by c on real robots;
- that the frozen guard_v2 is "approximately valid" (the i.i.d. simulation shows it is not, for c ≥ 1e3);
- that ccv_simes' 0 alarms on ME-AD healthy data is a guarantee.

## 5. Caveats
- **Monte Carlo calibration.** The ccv_shift level is calibrated by Monte Carlo (2·10^6 draws for Kb = 20), not exactly. The Simes band is exact and checked by exact dynamic programming.
- **Short voraus streams.** The real-data horizons on voraus are short (1260-6500 monitored cycles per set), so "0 alarms" at c ≥ 1e4 says little.
- **E2L resampling.** The E2L stream after cycle 332 is resampled with replacement, so it is closer to i.i.d. by construction.
- **Union bound.** The δ/J split is conservative. With J = 8 ME-AD tasks it already costs a lot (Table 1).
- **Assumptions.** The conditional guarantee needs i.i.d. healthy cycles within each task (Bates et al. assume i.i.d.) and independent tasks. Neither is checked or plausible on real data (Section 3.3).
- **Scope.** Only the frozen trend bet (λ = 1, no jump calibrator) was analysed.

## References (verified 12 Dec 2026)
- **Shin, J., Ramdas, A., Rinaldo, A. (2023).** E-detectors: a nonparametric framework for sequential change detection. *The New England Journal of Statistics in Data Science*, pp. 229-260. DOI 10.51387/23-nejsds51; arXiv:2203.03532.
  - Verified via the arXiv abstract page and the Crossref record. Definitions 2.2, 2.6 and 2.11 and Theorem 2.4 were checked on the ar5iv HTML of arXiv:2203.03532.
  - The volume and issue were not shown in the Crossref answer: **[volume/issue UNVERIFIED]**.
- **Bates, S., Candès, E., Lei, L., Romano, Y., Sesia, M. (2023).** Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1), 149-178. DOI 10.1214/22-AOS2244; arXiv:2104.08279.
  - Verified via the arXiv abstract page and Crossref. Section 3 (eqs. 10-13, Theorem 4, Proposition 2) was checked on the ar5iv HTML.
- **Vovk, V. (2021).** Testing randomness online. *Statistical Science*, 36(4), 595-611. DOI 10.1214/20-STS817.
  - Verified via Crossref (bibliographic record only; the text was not read).
- **Volkhonskiy, D., Burnaev, E., Nouretdinov, I., Gammerman, A., Vovk, V. (2017).** Inductive conformal martingales for change-point detection. *Proc. COPA 2017*, PMLR 60:132-153. arXiv:1706.03415.
  - Verified via the PMLR page (bibliographic record only).
- **Vovk, V., Petej, I., Nouretdinov, I., Ahlberg, E., Carlsson, L., Gammerman, A. (2021).** Retrain or not retrain: conformal test martingales for change-point detection. *Proc. COPA 2021*, PMLR 152:191-210. arXiv:2102.10439.
  - Verified via the PMLR page (bibliographic record only).
- **Our reading of the conformal-martingale papers.** The statement that conformal ranks against a growing bag are independent and uniform under exchangeability is the standard result of this literature. We cite it from these works but did not check theorem numbers: **[theorem location UNVERIFIED]**.
- **Ville's inequality** is not needed: Result A is proved directly above.
