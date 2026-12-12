# Bearing protocol: masking model on real run-to-failure wear (NASA IMS)

**Fixed 2026-12-12 21:57:22 (+0530; file save time), before any detector run on bearing data (first run: 21:57:38).** Changes after that time are only wording corrections and are marked "(corrected later)". At that time no folder `results/csv/BR_*` or `results/csv/BRP_*` existed. The only things computed on the data before this was written are the raw-signal health indicator (snapshot RMS, kurtosis), the onset rule below and the RMS-feature drift speeds. No detector had been fitted or scored on bearing data. Nothing below is tuned on any detector outcome.

## 1. Data (Phase 0)

**Why IMS and not FEMTO.** FEMTO/PRONOSTIA was the first choice. I could not reach an official copy on 12 Dec 2026:
- the NASA PCoE repository link `https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip` answers 403 Access Denied (so do the other links in that bucket, e.g. `3.+Milling.zip`);
- the FEMTO-ST challenge page (`femto-st.fr/.../IEEE-PHM-2012-Data-challenge.php`) now redirects to the DATA-PHM group page, which has no data link;
- the GitHub copies I know of are personal mirrors that the data owners do not point to.

So I used the fallback, NASA IMS.

| item | value |
|---|---|
| dataset | IMS Bearings (NSF I/UCR Center for Intelligent Maintenance Systems, Univ. of Cincinnati, with Rexnord); listed by NASA PCoE |
| catalog entry | `https://data.nasa.gov/dataset/ims-bearings` (data.nasa.gov CKAN API, publisher "PCoE", issued/modified 2023-11-02) |
| download URL | `https://data.nasa.gov/docs/legacy/IMS.zip` (302 redirect to the data.nasa.gov S3 bucket `data-nasa-bucket-production/legacy/IMS.zip`) |
| downloaded | 2026-12-12, finished 16:19:52 UTC |
| file | `IMS.zip`, 1,061,902,801 bytes, SHA-256 `6cb42c263b0281c725abf99f4b9fcf49915c949f31dbd2333877dc2e06ce9ec2` |
| contents | `1st_test.rar` (366,567,310 B), `2nd_test.rar` (85,581,092 B), `3rd_test.rar` (609,047,134 B), `Readme Document for IMS Bearing Data.pdf` (400,443 B) |
| licence / terms | data.nasa.gov metadata: licence `https://www.usa.gov/government-works` (U.S. Government Works), CKAN licence field "other-license-specified". The readme asks users to cite Qiu, Lee, Lin, "Wavelet filter-based weak signature detection method and its application on roller bearing prognostics", J. Sound Vib. 289 (2006) 1066–1090. |
| local copy | `D:\Robot_Anomaly_Detection\data\bearing_raw\nasa_ims\` (outside the repo, not committed): `IMS.zip`, `zip_out\IMS\` (archive contents), `extracted\{1st_test, 2nd_test, 4th_test\txt}` (RAR contents, 9,464 ASCII files, 6.2 GB) |

Handling: the archives were unpacked with the Windows `tar.exe` (libarchive). Nothing shipped with the data was executed. Only the ASCII snapshot files are parsed, with `pandas.read_csv` (C engine), in `python -I`. Parsed features are cached as `.npz` (no pickle) in `D:\Robot_Anomaly_Detection\.cache\fmask\bearing_ims\`.

**Readme facts used.**
- Shaft at 2000 rpm, 6000 lbs radial load, Rexnord ZA-2115 double-row bearings.
- One file = a 1-s snapshot, 20,480 points at 20 kHz, taken every 10 min (test 1: the first 43 files every 5 min).
- Test 1: 8 channels (2 per bearing). At the end, bearing 3 had an inner-race defect and bearing 4 a roller-element defect.
- Test 2: 4 channels; bearing 1 outer-race failure at the end.
- Test 3: 4 channels; bearing 3 outer-race failure at the end.

**Discrepancy (test 3).** The readme says 4,448 files ending 4 April 2004. The archive (`3rd_test.rar`, dated 2017) unpacks to `4th_test/txt` with 6,324 files ending 18 April 2004. I use all 6,324 files as shipped and take "the end of the test" to be the last file. Because of this ambiguity S3B3 is reported, but flagged as the least reliable stream.

## 2. Bearings and streams

The four bearings with a documented failure are used. These are all run-to-failure streams in the archive.

| id | test | channels (1-based) | documented failure |
|---|---|---|---|
| S1B3 | 1 | 5, 6 (x, y) | inner race |
| S1B4 | 1 | 7, 8 (x, y) | roller element |
| S2B1 | 2 | 1 | outer race |
| S3B3 | 3 | 3 | outer race (see discrepancy) |

**Split by time, per bearing:**
- train = first 30 % of the files;
- calib = next 15 %;
- stream = the remaining 55 %.

The training and calibration snapshots come before every onset found by the rule below, so they are healthy by that rule.

## 3. Representation (one snapshot = one Cycle)

Script: `scripts/bearing_data.py`.
- **Sub-windows.** Each channel's snapshot, minus its own mean, is cut into 20 consecutive sub-windows of 1024 samples. One sub-window is 51.2 ms, about 1.7 shaft turns.
- **Features.** For each sub-window and channel I compute the four standard time-domain condition indicators for rolling bearings: RMS, kurtosis (m4/m2²), skewness and crest factor (peak / RMS).
- **Cycle.** `signals` is a (20 × 4·n_channels) float32 array: 20 "time steps" × 4 (S2B1, S3B3) or 8 (S1B3, S1B4) channels. `task_id = 0` and `cycle_id = order = file index`.
- **Metadata.** `meta` holds the file name, `time_key = file index / (n − 1)` and the snapshot RMS.

**Why this representation.** RMS, kurtosis, skewness and crest factor are the most widely used time-domain bearing indicators. Computing them on short sub-windows keeps a small (time × channel) matrix, which is what the library's detectors expect: the AE resamples it to 256 steps, and Isolation Forest takes per-channel summaries. No other representation was tried.

## 4. Degradation onset and phases (detector independent)

**Health indicator (HI).** The snapshot RMS of the raw signal, averaged over the bearing's channels. RMS is the standard bearing HI.

**Onset rule.** I use the 3σ-interval rule for the first predicting time (FPT) from Li, Lei, Lin, Ding, "An improved exponential model for predicting remaining useful life of rolling element bearings", IEEE Trans. Ind. Electron. 62(12):7762–7773, 2015 (doi 10.1109/TIE.2015.2455055). The abstract confirms the FPT is selected "based on the 3σ interval". I could not check from the abstract which HI and persistence they use, so the rest is my own fixed choice:
- μ and σ are the mean and standard deviation (ddof 1) of the HI over the train+calib files (the first 45 % of life).
- The degradation onset **t_d** is the first stream file that starts a run of **5 consecutive files** with HI > μ + 3σ. The 5-file persistence (50 minutes) removes single spikes.

**Phases.** The final failure phase is fixed from the documentation ("failure at the end of the test"), mirroring ME-AD's final-50 files.

| label | stream files | phase |
|---|---|---|
| 0 | stream start ≤ file < t_d | healthy reference |
| −1 | t_d ≤ file < n − 50 | slow degradation |
| 1 | the last 50 files (n − 50 ≤ file), about 8.3 h | final failure phase |

If t_d does not occur, or falls inside the last 50 files, there is no slow phase. That did not happen.

**Result of the rule** (output of `python -I scripts/bearing_data.py labels`):

| bearing | files | train / calib | μ / σ of HI (g) | 3σ level | t_d | stream cycles: ref / slow / final |
|---|---|---|---|---|---|---|
| S1B3 | 2156 | 647 / 323 | 0.1100 / 0.0068 | 0.1305 | 2006 | 1036 / 100 / 50 |
| S1B4 | 2156 | 647 / 323 | 0.0762 / 0.0054 | 0.0924 | 1512 | 542 / 594 / 50 |
| S2B1 | 984 | 295 / 148 | 0.0772 / 0.0011 | 0.0803 | 532 | 89 / 402 / 50 |
| S3B3 | 6324 | 1897 / 949 | 0.0662 / 0.0015 | 0.0706 | 5359 | 2513 / 915 / 50 |

Known oddities, kept as they are:
- In the last few files of S2B1 and S3B3 the RMS drops to about 1e-3 g, which looks like a sensor dropout at the very end.
- S1B4's kurtosis spikes (around file 1450) shortly before its RMS onset.
- S1B3's kurtosis becomes erratic from about file 1800, before its RMS onset at 2006.

## 5. Detectors, strategies, seeds

- **Detectors** (library defaults, nothing tuned):
  - `ae` (main);
  - `iforest`;
  - `vae` is not run, to save time (it was optional).
- **Strategies** (library defaults):
  - ae: frozen, finetune, finetune_recal, adabn, adabn_recal, guard;
  - iforest: frozen, finetune, finetune_recal, guard (no BatchNorm, so no adabn).
- **Seeds:** 0–4.
- **Run mechanics.** Runs go through the library's `make_strategy` + `Strategy.fit(train, calib, seed)` + `Strategy.run(stream)`, the same calls as `fmask.stream.run_one`. One saving: the detector is trained once per (bearing, detector, seed) and deep-copied into each strategy. Every strategy trains the same seeded model, so this does not change the result. The guard's own fit (calibration statistics and noise floor σ₀) runs as usual.
- **Guard on these streams.** Every stream cycle has `task_id = 0`, which is the training task. So the guard's anchor is the original detector R, which never adapts, and its monitored signal is R's z-scored score. In this setting the guard is a frozen trend detector (CUSUM + Mann-Kendall).

## 6. Outcome definitions (fixed now)

- **Detected in a phase** = at least one alarm in that phase (slow: labels −1; final: label 1). **Missed** = no alarm in that phase.
- Group call: at least 3 of 5 seeds.
- **Metrics (Phase 3)**: `fmask.metrics.compute_experiment(exp_dir, ref="label0", slow=("time_key", time_key(t_d), None))`. This is the same as E1's `compute_metrics.py --ref label0 --slow-time LO 1.01`, with LO = the time key of the first slow cycle of that bearing.
  - Delay / missed in `compute_metrics` refer to the final phase (onset = first label-1 cycle).
  - Slow-phase detection is read as `alarm_rate_slow > 0`.
  - masking_score (final) and masking_score_slow are computed against frozen of the same detector and seed.

## 7. Prediction 1: masking model from frozen runs only

Per (bearing, detector, seed), from the frozen run on the real stream:
- **thr0**: the frozen calibration threshold (read from the strategy object, written to `_frozen_meta.csv`).
- **Margin** m = thr0 − median frozen score over the label-0 reference.
- **Drift rates** k_slow and k_final: least-squares slopes of the frozen score against stream order in each phase. This is exactly as in the ME-AD check.
- **L_max** per strategy: from the code through `scripts/masking_boundary.py` (`memory_settings`, `lag_range`): adabn 34.5, finetune (ae) 77.4, finetune (iforest) 69.5 cycles.

Two calls are made from these inputs.

**1a, ratio rule (ME-AD check).** A phase is predicted missed iff k·L_max/m < 1. If m ≤ 0, frozen's healthy scores already reach the threshold, so the call is "detected". The recal variants get the same call as their plain variant: the model says recal can only miss more, and the ratio rule cannot separate them.

**1, replay (primary; the score-unit analogue of the E2 replay).**
1. Trend: T(t) = centred rolling median (21 cycles) of the frozen score.
2. Absorbable excess: D(t) = max(0, T(t) − ref median).
3. Absorbed level: R(t) = `reference_path(D, strategy memory)`, the same update-schedule replay as in `masking_boundary.py`.
4. Predicted adaptive score: ŝ(t) = f(t) − R(t), where f is the frozen score with its real noise.
5. Alarm rule:
   - fixed threshold: ŝ > thr0;
   - recal: ŝ > thr0 + R(t).
6. Outcome: predicted missed in a phase = no predicted alarm in it.
7. The predicted masking scores (slow, final) are `fmask.metrics.masking_score` of ŝ against f. Their **sign** is the predicted sign of masking.

**Guard.** The guard's anchor is R itself (section 5), so its output is a deterministic function of the frozen score. Prediction 1 for the guard is therefore a replay of the guard's CUSUM + Mann-Kendall loop on z = (f − μ_calib)/sd_calib. It uses the guard's own fitted μ, sd and σ₀ and the library defaults (Kb 20, k 0.5, h 10, MK window 50, min 20, α 0.01). This is close to exact, not a model test.

## 8. Prediction 2: masking stress test (healthy data + synthetic drift only)

**Probe stream for each bearing:**
1. Start from the label-0 stream cycles (healthy by the rule), in order.
2. Extend them with `voraus.extend_stream` (seeded resampling with replacement, seed 2026, as in E2L) to the real stream length n.
3. Add a linear ramp `voraus.inject_ramp` on the **RMS channels** (every channel's RMS feature) from order n_ref. That is the position where the real slow phase starts.
4. The ramp is in training std per cycle, with std = `channel_std(train)`.

Train and calib are unchanged.

**Slopes.** 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3 (training std per cycle). The grid was chosen after measuring the real speeds below, which are detector independent, so that it brackets them. It was not chosen from any detector outcome.

**Runs.** All strategies (frozen included), both detectors, seeds 0–4.

**Probe windows.** Each probe run is scored in two windows that copy the real phases: the slow window (the n_slow cycles after n_ref) and the final window (the last 50 cycles).

**Boundary.** **s\*_probe(window)** is the geometric mean of the largest slope with ≥ 3/5 seeds missed and the next slope on the grid, as in `masking_boundary.boundary`. It is "none" if no slope reaches 3/5, and "all" if every positive slope does.

**Real speed, measured without any detector.**
- y(t) = the mean over the RMS channels and the 20 sub-windows of (feature − train mean) / train std. These are exactly the units in which `inject_ramp` adds `slope · k`.
- s_slow and s_final are the least-squares slopes of y over each real phase.

| bearing | s_slow | s_final | y: mean ref / end of slow / end of final |
|---|---|---|---|
| S1B3 | 0.00242 | 0.487 | 0.81 / 2.79 / 31.7 |
| S1B4 | 0.00720 | 0.0894 | 0.47 / 6.59 / 11.7 |
| S2B1 | 0.0546 | 1.425 | 0.10 / 27.8 / 68.3 |
| S3B3 | 0.0256 | 1.243 | 0.75 / 65.7 / 115.6 |

**Prediction 2.** A real phase is predicted missed iff its real speed is below s\*_probe of that window. With "none" the call is detected, and with "all" it is missed.

**(corrected later, about 22:44, after the probe and before any real adaptive run)** The probe showed recal variants missing *more* at *faster* ramps. The "missed iff s_real < s\*" rule cannot express this. Prediction 2 is therefore the probe's missed fraction at the real speed (log-interpolated on the grid, clamped at its ends), called missed iff ≥ 0.5. See `notes/bearing_prediction.md`.

## 9. Order of work

1. Frozen runs on the real streams, and the probe runs (healthy + synthetic only).
2. Both prediction tables, written to `notes/bearing_prediction.md` with the time. STOP; the user commits them.
3. Only after the user's go: adaptive strategies on the real streams, metrics, comparison.

Everything runs through `scripts/bearing_test.py` with `python -I`.
