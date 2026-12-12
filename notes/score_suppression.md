# Score suppression: adaptive vs frozen anomaly score across datasets

## Pre-specified definition

Written on 12 Dec 2026, **before** `scripts/score_suppression.py` existed and before any number below was computed. Only the folder listings, labels.csv files, strategy source code and existing notes were read to write it. Nothing is trained or tuned; only saved per-run score CSVs are used.

### Data (decided from metadata only)

| dataset | folders | reference (healthy) | slow phase | final phase |
|---|---|---|---|---|
| ME-AD gearbox f1 | `E1f1_mid` (ae, vae, iforest), `E1f1_mvtflow` (mvtflow), `E1f1_m2n2` (mlp) | label 0 (time_key 0.50-0.80), as `compute_metrics --ref label0` | time_key >= 0.80 and < 1.01, label != 1, as `--slow-time 0.80 1.01` | label 1 (final 50 files) |
| voraus injected ramp | `E2_ramp`, `E2L_ramp` (slopes 0.001-0.02), `E2B_boundary`, `E2BS_boundary` (slopes 0.0012-0.0055); condition `notask` | label 0 (the 120 pre-onset cycles) | first half (by order) of the label-1 cycles | second half of the label-1 cycles |
| NASA IMS bearings | `BR_S1B3`, `BR_S1B4`, `BR_S2B1`, `BR_S3B3` | label 0 | label -1 | label 1 (last 50 files), as in `bearing_test.py` |
| NIST (E3) | `E3_nist` | segment 0 (training condition) | - | - |

Decisions taken from metadata, before computing:
- **voraus `tasks_*` conditions** are left out of the main test: task changes are a second, non-wear change that frozen scores react to and adaptive models are built to absorb, so D would mix the two. They are reported as a secondary table only.
- voraus has no slow/final split in its labels (the ramp is linear from the onset). "Slow" = early half and "final" = late half of the ramp, fixed by order.
- `E2Z_zero` / `E2LZ_zero` contain only frozen runs, so they cannot serve as an adaptive negative control and are not used.
- **NIST has only healthy data** (all 1098 cycles label 0; 16 operating-condition segments). It is used only as a negative control (below).
- `E3_nist_notemp`, `*_baselines`, `*_guardv2`, `BRP_*` (bearing probe runs), `E1f1_mid_ref0xx` and the pilots are not part of the listed scope and are not used.
- **Strategies included in the test:** those whose saved `score` is the (possibly self-updated) detector's own anomaly score: `finetune`, `finetune_recal`, `adabn`, `adabn_recal`, `taad`, MVT-Flow `finetune`, M2N2 `m2n2`, `m2n2_notrend`, `m2n2_static`. Families: **finetune\*** (finetune, finetune_recal, MVT-Flow finetune), **adabn\*** (adabn, adabn_recal), **TTA (M2N2)** (m2n2, m2n2_notrend, m2n2_static), **other** (taad).
- **Strategies not included, with the reason from the code:** `conformal`, `conformal_adaptive` change only the threshold; their saved score is the frozen score (D = 0 by identity; checked and reported, not used as evidence). `guard*`, `guard_v2`, `two_level`: the saved score is a CUSUM / Mann-Kendall / e-detector statistic on frozen-anchor scores, not a detector score, so z-scoring it with the frozen detector's statistics is meaningless.
- Pairing: each adaptive run is paired with the `frozen` run of the same folder, method, detector and seed (M2N2: strategy `frozen`). Cycles are matched by `cycle_id` after joining labels.csv.

### Per-run quantities

For each adaptive run and its paired frozen run, with mu_F, sd_F = mean and SD (ddof 1) of the **frozen** score over the reference cycles:
- z_F = (frozen score - mu_F) / sd_F, z_A = (adaptive score - mu_F) / sd_F.
- **D(phase) = median z_F - median z_A over the phase cycles** (phase = slow, final). D > 0 means the adaptive score is suppressed relative to frozen.
- rise_X(phase) = median z_X(phase) - median z_X(reference), X = F, A.
- **S(phase) = 1 - rise_A / rise_F**, only if rise_F > 1 (one frozen reference SD); else NaN.
- Secondary, shift-corrected **Dc(phase) = rise_F - rise_A = D(phase) - D(reference)**. It removes a constant level offset between the adaptive and frozen healthy scores (an adaptive model that simply scores everything lower would give D > 0 even without wear).

### Pooling and tests

- One value per (dataset setting, detector, strategy, phase) = **median over seeds** (5 seeds everywhere). 95% CI = percentile bootstrap over seeds (10 000 resamples, numpy seed 0). S is pooled over seeds with a finite S; group S is NaN if no seed has one. A voraus "dataset setting" = one (experiment, slope).
- **Main test:** over all included adaptive groups (ME-AD + voraus `notask` + bearings), per phase, one-sided Wilcoxon signed-rank test of D > 0, and the fraction of groups with D > 0. The same for Dc as secondary.
- **Balance check** (voraus has 120 of the 160 groups): the same test with each voraus (experiment, detector, strategy) collapsed to the median over its slopes.
- Simple per-dataset summary (no mixed model): number of groups, median D, fraction D > 0, Wilcoxon p, per phase; also per strategy family.

### Controls and the expectations stated now

- **(a) Negative control, healthy only.** Per run, split the reference cycles by order into an early half R1 and a late half R2; normalise with the frozen mean/SD on R1; D_ctrl = median z_F - median z_A on R2, and Dc_ctrl = D_ctrl - (median z_F - median z_A on R1). Done for ME-AD, voraus and bearings, and for NIST segment 0. For NIST also a "benign condition change" variant: normalise on all of segment 0, evaluate on segments 1-15 (healthy, new operating conditions).
  - Expectation: Dc_ctrl near 0 (|median| well below the fault-phase values). D_ctrl may differ from 0 if adaptive and frozen healthy score levels differ; that is why Dc is reported. For the NIST condition-change variant D > 0 is expected (adaptation to a benign change is suppression too); it shows that D measures adaptation in general, not wear specifically.
- **(b) Frozen-anchor strategies.** As explained above, the guard's saved score is not a detector score, so D cannot be computed for it from saved runs. The only frozen-anchor scores available as saved detector scores are `conformal` / `conformal_adaptive`, where D = 0 by construction. The script checks this identity (max |score difference| to frozen) and reports it; it is a pipeline check, not evidence.
- **(c) D vs drift slope on voraus.** Per (experiment, detector, strategy), Spearman rho of the group value against slope (5 or 6 slopes), summarised by the median rho and the count of positive rho.
  - Expectation for **S** (relative suppression): S rises as drift slows (rho(S, slope) < 0), from the boundary model (the adaptive model sees only about s·L of the drift while frozen sees all of it, so the share hidden is larger for small s).
  - Expectation for **D** (absolute, in z units): the same model predicts D **grows** with slope (for the AE, G(d) ≈ 0.5 d², so D ≈ G(frozen drift) - G(s·L) grows with s). So rho(D, slope) > 0 is expected; "D rises as drift slows" is expected only for the relative form S.
  - At slow ramps rise_F may stay below 1 SD, so S may be NaN there; this is stated now and not changed afterwards.
- **Main expectation:** D > 0 in most adaptive groups in both phases, with the Wilcoxon test significant at 0.05; bearings and ME-AD slow phase showing the clearest suppression (from the existing masking scores).

Nothing is excluded after seeing results.

## Results (written after running; every number is printed by `python -I scripts/score_suppression.py`)

Outputs: `results/metrics/score_suppression_{runs,groups,tests,family,slope,identity,voraus_balanced}.csv`, `paper/figures/fig_score_suppression.{png,pdf}`. 1130 adaptive runs, 160 adaptive groups per phase in the main test (ME-AD 16, voraus `notask` 120, bearings 24).

### In plain English

- **The adaptive score is suppressed relative to frozen almost everywhere**, in both phases and on all three wear datasets. The pre-specified main test is strongly positive.
- **But the negative control is not clean, and on ME-AD it explains most of the slow-phase effect.**
  - On ME-AD the raw D is as large on healthy data (control) as in the slow phase for finetune, TAAD, M2N2 and MVT-Flow. Those models simply score healthy data lower than frozen does. So for ME-AD, raw D is mostly a level offset and not wear-specific.
  - The shift-corrected Dc removes that offset. It is still positive on ME-AD slow, but small (median 0.30 z), and the healthy control Dc is not 0 either (median 0.09 z, 12/16 positive).
  - On every dataset the healthy control Dc is small but **systematically positive** (voraus 0.11, bearings 0.33, NIST 0.38). Adaptive models keep drifting lower on healthy data too. The control fails the "near 0" expectation in sign, but it is much smaller than the fault-phase Dc on voraus and bearings.
- **adabn on ME-AD shows no slow-phase suppression** (D −0.03, 0/4 groups positive), consistent with the existing masking score slow of about 0.
- **Drift speed (voraus):** D grows with slope (18/22 positive rho), as the boundary model predicts for the absolute form. The relative form S does **not** rise clearly as drift slows (median rho −0.20 slow, 0.00 final), so that expectation is not supported, except for Isolation Forest (rho −1 everywhere).
- **The `*_recal` strategies have exactly the same scores as their base strategy** (only the threshold differs; max |difference| = 0 over 550 run pairs). The pre-specified test counts them twice; dropping them changes nothing material (below).

### Main test (one-sided Wilcoxon, D > 0)

| test | phase | n groups | median D | fraction D > 0 | p |
|---|---|---|---|---|---|
| main: all groups | slow | 160 | 2.69 | 0.969 | 7.76e-28 |
| main: all groups | final | 160 | 15.4 | 0.994 | 3.6e-28 |
| balance: voraus collapsed over slopes | slow | 62 | 2.17 | 0.919 | 1.94e-11 |
| balance: voraus collapsed over slopes | final | 62 | 3.23 | 0.984 | 7.83e-12 |
| sensitivity: *_recal dropped | slow | 83 | 2.69 | 0.964 | 3.45e-15 |
| sensitivity: *_recal dropped | final | 83 | 12.7 | 0.988 | 1.74e-15 |

Shift-corrected Dc, all groups: slow median 3.27, final 15.2, fraction > 0 = 1 in both, p 2.62e-28.

### Per dataset

| dataset | phase | n | median D | frac D > 0 | p (D) | median Dc | frac Dc > 0 | p (Dc) |
|---|---|---|---|---|---|---|---|---|
| ME-AD | slow | 16 | 1.68 | 0.688 | 0.00483 | 0.298 | 1 | 0.000216 |
| ME-AD | final | 16 | 3.23 | 0.938 | 0.000556 | 0.764 | 1 | 0.000216 |
| voraus | slow | 120 | 3.01 | 1 | 9.84e-22 | 4.07 | 1 | 9.84e-22 |
| voraus | final | 120 | 61.1 | 1 | 9.84e-22 | 61.1 | 1 | 9.84e-22 |
| bearings | slow | 24 | 1.41 | 1 | 9e-06 | 1.31 | 1 | 9e-06 |
| bearings | final | 24 | 1.6 | 1 | 9e-06 | 1.38 | 1 | 9e-06 |
| voraus-tasks (secondary) | slow | 60 | 1.14 | 1 | 8.11e-12 | 0.615 | 0.9 | 8.59e-10 |
| voraus-tasks (secondary) | final | 60 | 2.46 | 1 | 8.11e-12 | 1.92 | 0.933 | 2.97e-11 |

D is in frozen-reference SD units, so it is huge where the frozen score explodes (voraus AE, bearing S2B1/S3B3 AE final: D up to about 2900). The medians, signs and tests are what matter; the size is not comparable across datasets.

### Per strategy family (median over groups; S = median of finite group S)

| dataset | family | phase | n | median D | frac D > 0 | median Dc | median S (n finite) |
|---|---|---|---|---|---|---|---|
| ME-AD | finetune* | slow | 7 | 2.80 | 1.00 | 0.36 | NaN (0) |
| ME-AD | finetune* | final | 7 | 3.24 | 1.00 | 1.29 | 0.87 (5) |
| ME-AD | finetune* | control | 7 | 2.64 | 1.00 | 0.14 | - |
| ME-AD | adabn* | slow | 4 | -0.03 | 0.00 | 0.02 | NaN (0) |
| ME-AD | adabn* | final | 4 | 0.09 | 1.00 | 0.11 | 0.07 (2) |
| ME-AD | TTA (M2N2) | slow | 3 | 1.18 | 0.67 | 0.51 | NaN (0) |
| ME-AD | TTA (M2N2) | final | 3 | 1.80 | 0.67 | 0.93 | 0.22 (3) |
| ME-AD | other (taad) | slow | 2 | 3.51 | 1.00 | 0.19 | NaN (0) |
| ME-AD | other (taad) | control | 2 | 3.47 | 1.00 | 0.03 | - |
| bearings | finetune* | slow | 16 | 1.73 | 1.00 | 1.63 | 0.88 (12) |
| bearings | finetune* | final | 16 | 1.60 | 1.00 | 1.38 | 0.48 (12) |
| bearings | adabn* | slow | 8 | 0.78 | 1.00 | 0.80 | 0.90 (4) |
| bearings | adabn* | final | 8 | 966.60 | 1.00 | 966.64 | 0.98 (4) |
| voraus | finetune* | slow | 76 | 2.62 | 1.00 | 3.61 | 0.72 (72) |
| voraus | finetune* | final | 76 | 10.43 | 1.00 | 10.31 | 0.86 (76) |
| voraus | adabn* | slow | 44 | 21.52 | 1.00 | 21.55 | 0.98 (40) |
| voraus | adabn* | final | 44 | 222.82 | 1.00 | 222.93 | 0.98 (44) |

Notes:
- The one ME-AD TTA group with D < 0 is `m2n2_static` (detrend only, no weight update): D −1.27 slow, −1.32 final and −1.95 on the healthy control, i.e. it scores everything higher than frozen. Its Dc is still positive (0.46 slow).
- On ME-AD slow, S is NaN for every group, because no frozen slow rise reaches 1 SD (the largest group rise_F is 0.59, M2N2). This was anticipated in the definition.

### Controls

(a) Healthy-only control (normalise on the early half of the reference, evaluate on the late half):

| dataset | n | median D | frac D > 0 | two-sided p (D) | median Dc | frac Dc > 0 | two-sided p (Dc) |
|---|---|---|---|---|---|---|---|
| ME-AD | 16 | 1.39 | 0.688 | 0.0112 | 0.0908 | 0.75 | 0.00375 |
| voraus | 120 | -0.0261 | 0.367 | 0.0638 | 0.109 | 1 | 1.2e-21 |
| bearings | 24 | -0.13 | 0.417 | 0.511 | 0.326 | 1 | 1.8e-05 |
| NIST (segment 0) | 6 | 0.39 | 1 | 0.0312 | 0.383 | 1 | 0.0312 |
| NIST condition change (segments 1-15) | 6 | 46.9 | 1 | 0.0312 | 46.4 | 1 | 0.0312 |

- Raw D on healthy data is near 0 for voraus and bearings, but **not for ME-AD** (median 1.39).
  - The largest control values are finetune AE 3.44, TAAD AE 3.95 and MVT-Flow 11.63. These are close to the same groups' slow-phase D (3.54, 3.92, 12.85).
  - So for those ME-AD groups the slow-phase D is mostly a healthy level offset.
- Dc on healthy data is small but positive in every dataset.
  - The voraus p-value is overstated. The pre-onset stream is the same for every slope, and `*_recal` duplicates its base strategy, so the 120 control groups hold only 5 distinct Dc values.
- NIST:
  - On segment 0 the control is small (0.39 z) but positive.
  - Under a benign operating-condition change, D is 46.9: **adaptation suppresses any change, not just wear**.
  - D alone cannot tell masking of wear from desired adaptation; that needs the fault label.
- Post-hoc (not pre-specified; added after seeing the control): fault-phase Dc minus the same group's control Dc.
  - ME-AD: slow median 0.181 (16/16 > 0, p 0.000216), final 0.61.
  - voraus: slow 3.59, final 61.
  - bearings: slow 0.806 (fraction 0.75, p 0.0139), final 0.764 (fraction 0.667, p 0.0129).
  - So suppression beyond the healthy drift remains, but on ME-AD slow it is only about 0.2 z.

(b) Frozen-anchor strategies:
- The `conformal` and `conformal_adaptive` scores equal the frozen score exactly (450 runs, max |difference| 0), so D = 0 by identity. This is only a pipeline check.
- The guard's saved score is a test statistic, so control (b) could not be tested empirically from saved runs, as stated in the definition.

(c) D vs slope on voraus (Spearman per experiment × detector × strategy, 22 per phase):

| phase | median rho(D, slope) | rho(D) > 0 | median rho(S, slope) | rho(S) < 0 |
|---|---|---|---|---|
| slow | 1.00 | 18/22 | -0.20 | 12/22 |
| final | 1.00 | 18/22 | 0.00 | 10/22 |

- D grows with slope, as expected for the absolute form. The 4 exceptions are Isolation Forest on the long streams (E2B, E2L, rho −0.66 to −1).
- S:
  - Isolation Forest has rho −1 in all 12 of its rows: more relative masking at slow drift, as the boundary model says.
  - For the AE, rho(S) is mixed or positive (E2L adabn +1.00, E2B adabn slow +0.94).
  - **The "S rises as drift slows" expectation is not supported overall.**
  - S is finite for 112/120 voraus slow groups and 120/120 final groups.

### Mandatory checks (step 3)

1. **Hand re-derivation of D for 3 random runs.** This used independent pandas code in a scratch script that does not import the script. All three match the script to 1e-9:
   - E1f1_mid iforest finetune_recal seed 2 slow: D = 1.007635;
   - E2B/notask_s0.0018 ae adabn seed 1 slow: D = 37.865701;
   - BR_S1B3 ae finetune seed 4 final: D = 0.128175.
2. **ME-AD S vs existing `masking_score_slow`** (`results/metrics/E1f1_mid_per_run.csv`):
   - The existing values are reproduced exactly from the same CSVs with `fmask.metrics.masking_score(..., ref="label0", slow=("time_key", 0.80, 1.01))` (max abs error 0.0, 60 runs).
   - My S is NaN for all 60 slow-phase runs, because the frozen slow rise is below the pre-specified 1 SD gate (the largest existing rise_slow_frozen is 0.841). So there is no slow-phase overlap to compare. The ungated median/frozen-SD ratio has Spearman 0.912 with the existing masking_score_slow.
   - The final phase is where the definitions overlap (35 runs with finite S): Spearman 0.56, median existing masking_score 0.172 against 0.66 for S.
   - That difference comes almost entirely from **the SD used for the adaptive z-score**.
     - The existing metric uses each run's own reference SD; a mean/own-SD recomputation reproduces it to 1e-15. S uses the frozen SD.
     - For finetune and TAAD (AE, VAE), the healthy SD of the adaptive score is 0.10-0.49 of frozen's, so own-SD scaling inflates the adaptive rise.
     - Medians instead of means matter little. The all-run medians are 0.172 (mean, own SD), 0.132 (median, own SD), 0.629 (mean, frozen SD) and 0.662 (median, frozen SD). Example: VAE TAAD gives −1.52 existing against 0.75 with the frozen SD.
3. **Fresh re-run:** all output files were deleted and the script re-run. The printed output was byte-identical to the previous run, and the numbers in this note were copied from it.

### Bottom line for the paper

- Score suppression is a robust, cross-dataset effect for self-updating detectors on voraus ramps and on real bearing wear.
- On ME-AD it is real but small once the adaptive models' lower healthy score level is removed (Dc about 0.2-0.3 z in the slow phase), and adabn shows none.
- The healthy-data control is not exactly 0: adaptive models keep drifting slightly lower on healthy data.
- Under a benign condition change (NIST), adaptation suppresses the score just as strongly. So suppression means "change absorbed", not "wear hidden", unless the change is known to be a fault.
