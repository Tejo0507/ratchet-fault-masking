# Draft: Materials and Methods, Results

*Working title: Self-Updating Machine Learning Anomaly Detection for Industrial Robot Health Monitoring and the Risk of Missing Gradual Wear*

*Drafting notes (delete before submission). Markers of the form [REF NEEDED: ...] flag standard methods that have no entry in Literature_Survey.md; a verified reference must be added or the sentence reworded. Tables 1-4 are `paper/tables/e1_family1`, `e2_summary`, `e3_summary` and `ablation`. Figures 1-5 follow `paper/figures/CAPTIONS.md`.*

---

## 2 Materials and Methods

### 2.1 Datasets

We used three public robot datasets. Each one answers a different question: ME-AD tests whether self-updating hides real wear, voraus-AD tests detection delay against controlled drift speeds, and the NIST UR5 recordings test false alarms when nothing is wrong. All splits are by time or by recording, never random. Per-channel normalisation statistics are fitted on the training cycles only and are never refitted on the stream.

**ME-AD (experiment E1).** ME-AD records a Mitsubishi RV-7FM arm whose joint-3 gearbox slowly loses grease (Giacomuzzo et al., 2026a; 2026b). It contains 16 operations (ops) in three families. We read only the raw CSV files: one file is one recorded cycle, with 36 columns sampled at about 281 Hz. We use the 24 channels documented with the dataset (joint positions, velocities, accelerations and measured motor torques of the six joints). We re-implemented the cleaning step of the dataset scripts (dropping the edge rows and every row within 49 samples of an acceleration spike) and dropped 18 abnormal recordings, none of which falls in the healthy or faulty parts defined by the dataset.

The file names carry a loop counter that is shared by all ops of one measurement campaign. Campaign A holds family 1 (ops 1050-1053 and 1100-1103); campaign B holds families 2 and 3 (ops 2000-2500, 3000 and 3100). From the counters, the ops of a campaign were run interleaved, round-robin. We therefore defined a time key, the file's final counter value divided by the largest value in its campaign, and ordered the cycles by it. In the 16-op stream the task identifier (the op) changes at almost every cycle.

Each op is split by file index $j$: training $j<20$, calibration $20 \le j < 45$, and stream $j \ge 45$. The first 25 stream files of each op (files 45-69) are healthy by the dataset definition. This gives 320 training cycles, 400 calibration cycles and 28,086 stream cycles for the 16-op stream ("all16"). Family 1 alone ("f1") has 15,580 stream cycles.

We used three label schemes. None of them depends on detector output.

- **`dataset_mid` (primary).** Stream cycles with time key in $[0.50, 0.80)$ are label 0 and form the healthy reference window. The last 50 files of each op are label 1 (faulty); they start at time key 0.966-0.976. All other stream cycles (the stream head, time key below 0.50, and the part between 0.80 and the start of the final 50 files) get label $-1$: they stay in the stream but are left out of AUROC and AUPRC. We fixed these labels from the time axis and from the joint-3 torque, which is flat until roughly the last 3-4% of the counter range. The reference window starts at 0.50 because self-updating models have not yet settled at the stream head, which would inflate their head scores.
- **`dataset` (sensitivity).** The healthy stream head (25 files per op) is label 0 and the last 50 files are label 1.
- **`changepoint` (sensitivity).** One mean-shift change point is fitted to block medians of the per-op z-scored joint-3 torque RMS. It falls at time key 0.979 and gives 586 positive cycles in all16 and 335 in f1.

**voraus-AD (experiment E2).** voraus-AD contains pick-and-place cycles of a six-axis robot recorded at 100 Hz (Brockmann et al., 2024). We used only the normal variant PRE_A and took the sample index as time order, because the data have no timestamp across samples. The split is 474 training, 142 calibration and 332 stream cycles, with 36 channels: target position, velocity and acceleration, motor torque, motor current and torque-sensor reading for each axis.

Two transformations turn the healthy stream into a controlled test. First, a linear drift is added to the 18 torque and current channels,
$$x_{t,c} \leftarrow x_{t,c} + s\,(t - t_0)\,\sigma_c \quad \text{for } t \ge t_0,$$
where $t$ is the stream position, $t_0 = 120$ is the onset, $\sigma_c$ is the training standard deviation of channel $c$, and $s$ is the slope in standard deviations per cycle. We used $s \in \{0.02, 0.01, 0.005, 0.002, 0.001\}$, so the drift reaches one standard deviation after 50, 100, 200, 500 and 1000 cycles. Cycles at or after the onset are label 1 and the 120 earlier cycles are label 0. Only 212 cycles follow the onset, so by the end of the stream the drift reaches 4.2, 2.1, 1.06, 0.42 and 0.21 standard deviations.

Second, in the `tasks` condition we simulated harmless task changes. The stream is cut into segments of 40 cycles that cycle through three tasks. Task 0 is unchanged; each other task applies its own fixed time warp (cycle duration changed by up to ±10%) and a constant offset on the effort channels (drawn with standard deviation 0.5 training standard deviations). Every task appears once before the onset, and the onset falls at the start of a task-0 segment. The `notask` condition has no task changes.

**NIST UR5 (experiment E3).** The NIST degradation study records a UR5 arm at 125 Hz under six conditions: full or half speed, a 1.6 lb or 4.5 lb payload, and two cold-start runs, with three repetitions each (National Institute of Standards and Technology, n.d.). No fault was introduced, so every cycle is label 0 and every alarm is a false alarm. The recordings contain only a few motion periods each, so we cut them into fixed 1 s windows (125 ticks). Training uses repetition 1 of the full-speed, 1.6 lb condition (136 windows, stride 63). Calibration uses repetition 2 of the same condition, cut with stride 25 into 267 overlapping windows; with non-overlapping windows there would be only 27, too few for a 99th-percentile threshold. The stream is repetition 3 of the training condition (55 windows) followed by repetitions 1, 2 and 3 of the five other conditions: 1098 non-overlapping windows in total. The task identifier is the condition. The main set uses 60 channels (target and actual joint positions, velocities and currents, target accelerations and torques, control currents and joint temperatures). A sensitivity set drops the six joint-temperature channels (54 channels).

### 2.2 Detectors

All detectors produce one score per cycle, higher meaning more anomalous.

**Autoencoder (AE).** Each cycle is scaled with the training statistics and linearly resampled to $L = 256$ time steps. The network is a one-dimensional convolutional autoencoder. An input BatchNorm layer without affine parameters normalises each channel; the encoder has three blocks of convolution (kernel 5, stride 2), BatchNorm and ReLU with 32 hidden channels, followed by a $1\times1$ convolution to a 16-channel latent sequence of length $L/8$. The decoder mirrors this with upsampling and convolution instead of transposed convolution, so GPU runs are deterministic. The AE reconstructs the output of the input BatchNorm layer, and the score is the mean squared reconstruction error over channels and time. Because the score is computed after the input BatchNorm, re-estimating the BatchNorm statistics can absorb per-channel offset and scale changes. This is what makes AdaBN meaningful here, and it is also a route by which slow wear can be learned away. Training uses Adam with learning rate $10^{-3}$, batch size 32 and 40 epochs.

**Variational autoencoder (VAE).** The VAE uses the same network with a mean and log-variance in the latent layer (Kingma and Welling, 2013). Its loss is the reconstruction error plus $\beta$ times the KL term, with $\beta = 10^{-3}$. Scores are decoded from the posterior mean, so scoring is deterministic.

**Isolation Forest (IF).** The Isolation Forest (Liu, Ting and Zhou, 2008) works on five summary features per channel of the scaled cycle (mean, standard deviation, minimum, maximum and RMS), with 200 trees. The score is the negative of scikit-learn's `score_samples`. The Isolation Forest has no BatchNorm, so its only update is a refit of the forest on recent cycles; the scaler stays the training one.

Hyperparameters were set once and not tuned on any test fault. The seed controls weight initialisation, minibatch order and the forest's randomness.

### 2.3 Updating strategies

A strategy wraps a detector, is fitted on the training and calibration cycles, and then processes the stream in order. Every stream cycle is scored before any update that uses it. Unless stated otherwise, the alarm threshold is the 99th percentile of the calibration scores of the model as first fitted, $\tau = Q_{0.99}(\{s(x): x \in \mathcal{C}\})$, held fixed for the whole stream (split-conformal style at $\alpha = 0.01$). Updates use unlabelled stream cycles only.

- **frozen.** The detector never changes.
- **finetune.** Every 20 cycles, all weights are trained for 3 epochs (Adam, learning rate $10^{-4}$) on the most recent 100 stream cycles, with BatchNorm in training mode. For the Isolation Forest the forest is refitted on the same window.
- **AdaBN.** Every 10 cycles, all BatchNorm running statistics, including the input layer, are reset and re-estimated on the last 50 cycles; the weights do not change (Li et al., 2016).
- **TAAD-style.** Following the idea of Sun et al. (2024), the AE (or VAE) gets an adapter that sees only the control channels (positions, velocities and accelerations, never torque or current) and adds a correction to the reconstruction. The adapter is two convolutions without bias terms, the second initialised at zero, trained jointly with the AE. Every 10 cycles, on the last 50 cycles, the strategy runs AdaBN and then trains only the adapter for 5 epochs (Adam, learning rate $10^{-3}$) with BatchNorm, encoder and decoder frozen. This is our re-implementation of the idea, not the authors' code.
- **finetune_recal and AdaBN_recal.** The same updates as finetune and AdaBN, but after each update the threshold is re-estimated as the 99th percentile of the updated model's scores on the fixed held-out calibration cycles. Stream cycles are never used for the threshold. The scores are identical to those of the parent strategy; only the alarms differ.
- **Split conformal.** The frozen detector with threshold equal to the $\lceil (n+1)(1-\alpha) \rceil$-th smallest of the $n$ calibration scores, $\alpha = 0.01$, held fixed. This is the split-conformal rule (Vovk, Gammerman and Shafer, 2022; Angelopoulos and Bates, 2023). Ward et al. (2026) set robot alarm limits in a similar way, from a fixed quantile of held-out healthy data.
- **Adaptive conformal.** The same quantile rule, applied to a rolling window of the last $W = 100$ scores: calibration scores first, then stream scores as they arrive, excluding the current cycle. With $W = 100$ and $\alpha = 0.01$ the threshold is the largest of the last 100 scores. The threshold follows the score level, as in adaptive conformal methods (Gibbs and Candès, 2021), so a slow drift raises it too. Scores equal those of frozen.

TAAD-style and AdaBN need BatchNorm, so they were not run with the Isolation Forest.

### 2.4 The anchor guard

The guard keeps frozen copies of the detector ("anchors") next to an updating copy and alarms when the anchor scores grow steadily over many cycles. It replaces a per-cycle threshold with a trend test. The difficulty is that a harmless task change makes a frozen model's score jump as a step. Two design choices make the statistic insensitive to such steps: each task gets its own anchor, and each task's anchor score is referenced to its own healthy level. All state is kept per task and each task is monitored on its own sub-stream, so the guard behaves the same whether tasks come in long segments (voraus-AD, NIST) or interleaved cycle by cycle (ME-AD).

**Anchors.** Let $R$ be the detector fitted on the training data, and $\mu$, $\sigma$ the mean and standard deviation of its calibration scores. Every copy is standardised on this common scale, $z_A(x) = (s_A(x) - \mu)/\sigma$. The anchor of the training task is $R$ itself. For every other task $j$, an updating copy $U$ is adapted (AdaBN; a refit for the Isolation Forest) on the first $K = 10$ cycles of task $j$, and a frozen snapshot of $U$ becomes the anchor $A_j$. A task is adapted once only; revisits reuse its anchor. The $K$ adaptation cycles are a hold: they raise no alarm and do not enter the statistics. The monitored signal of cycle $t$ with task $j(t)$ is
$$m_t = z_{A_{j(t)}}(x_t).$$

**Per-task reference.** The next $K_b = 20$ monitored cycles of task $j$ are also a hold and give the reference $\beta_j = \operatorname{mean}(m)$ and $\sigma_j = \max(\operatorname{sd}(m), \sigma_0)$. The noise floor $\sigma_0$ comes from calibration data only: the calibration set is split in time into halves $C_1$ and $C_2$, a copy of $R$ is adapted on the last $K$ cycles of $C_1$, and $\sigma_0$ is the standard deviation of that copy's standardised scores on $C_2$, with a floor of 0.05. The standardised deviation is
$$d_t = \frac{m_t - \beta_{j}}{\sigma_{j}}.$$

**CUSUM.** A one-sided CUSUM (Page, 1954) runs per task,
$$S_{j} \leftarrow \max\left(0,\; S_{j} + d_t - k\right), \qquad k = 0.5.$$

**Mann-Kendall test.** The Mann-Kendall trend test (Mann, 1945; Kendall, 1938), computed with pymannkendall (Hussain and Mahmud, 2019), is applied to the last $W_{mk} = 50$ values of $d$ of task $j$, once at least 20 are available. It flags the task when the trend is increasing with $p < 0.01$.

**Alarm.** The guard alarms when both tests agree,
$$a_t = \mathbb{1}\left[S_{j} > h\right] \cdot \mathbb{1}\left[\text{MK flag of } j\right], \qquad h = 10.$$
After an alarm, task $j$'s CUSUM is set to zero and its Mann-Kendall buffer is cleared, so alarms are events rather than a latched state. The reported score is $S_j$ before the reset. Because these scores are CUSUM statistics, the masking score (Section 2.5) is not reported for the guard. All guard settings were fixed before any test run.

**Ablations.** Five variants remove one part at a time: `guard_nocusum` (alarm on the Mann-Kendall flag alone), `guard_nomk` (alarm on $S_j > h$ alone), `guard_noreset` (one global reference $\beta$, $\sigma$ from the first $K_b$ monitored cycles of the stream, whatever their task), `guard_noupdate` (no adaptation, so every anchor is $R$) and `guard_gap`. The gap variant monitors $m_t = z_R(x_t) - z_{U_j}(x_t)$, the gap between the original detector and a per-task updating copy. This gap grows only when $U$ re-adapts to more worn data, so it cannot see wear that builds up within one task segment or in a stream without task changes.

**guard_v2.** The variant `guard_v2` keeps the same anchors and signal $m_t$ but replaces the per-task CUSUM and Mann-Kendall tests with one pooled detector built on conformal p-values. For each task, the first $K_b = 20$ monitored anchor scores form a fixed "bag" $B_j$ (a burn-in hold). Each later cycle gets the conservative conformal p-value (Vovk, Gammerman and Shafer, 2022; Angelopoulos and Bates, 2023)
$$p_t = \frac{\left|\{\, i \in B_{j} \cup \{t\} : m_i \ge m_t \,\}\right|}{|B_{j}| + 1},$$
so $p_t \ge 1/21$. The p-values of all tasks feed a single Shiryaev-Roberts e-detector (Shiryaev, 1963; Roberts, 1966; Shin, Ramdas and Rinaldo, 2023) in stream order,
$$R_t = (R_{t-1} + 1)\,\bigl(1 + \lambda\,(1 - 2p_t)\bigr), \qquad \lambda = 1,$$
which alarms when $R_t \ge c = 10^5$ and then resets $R_t$ to 0. The score is $\log_{10}(1 + R_t)$. Pooling is meant to use the fact that wear affects every task at once. Under exchangeable healthy scores with independent p-values, the average run length to a false alarm would be at least $c$. The fixed bag makes the p-values dependent, so this bound is only approximate.

The guard_v2 settings were chosen by a sweep on two sources and then frozen before any ME-AD fault-phase cycle was loaded: the voraus-AD E2 streams, and the healthy part (time key below 0.80) of the ME-AD f1 stream with the AE. The selection rule, fixed before the sweep, required zero voraus false alarms in every run and at most 3 healthy ME-AD alarms per 1000 monitored cycles, and then minimised the mean voraus delay. Two consequences follow. The voraus-AD results for guard_v2 are on tuning data and are not a fair test. The healthy ME-AD segment used for selection overlaps the f1 reference window, so the f1 false-alarm rate of guard_v2 is not fully independent of its selection.

### 2.5 Metrics

Each run yields one score and one alarm per stream cycle. Metrics are computed by joining these with the labels.

- **Detection delay.** The onset $t_0$ is the stream position of the first label-1 cycle. The delay is $t_a - t_0$, where $t_a$ is the position of the first alarm at or after the onset. On ME-AD the onset is the first label-1 cycle of any op, and delay is counted in cycles of the interleaved stream (16 stream cycles correspond to about one cycle per op in all16, and 8 in f1). Delays are averaged over the seeds that detected the fault.
- **Missed detection.** A run is missed if no alarm occurs at or after the onset. We report the number of missed seeds out of five.
- **False alarms per 1000 cycles.** Alarms on reference cycles divided by the number of reference cycles, times 1000. The reference is the label-0 window $[0.50, 0.80)$ on ME-AD, the pre-onset cycles on voraus-AD, and all cycles on NIST (all healthy). The nominal rate at $\alpha = 0.01$ is 10 per 1000.
- **AUROC and AUPRC.** Computed on the raw scores, label 0 against label 1; label $-1$ cycles are excluded.
- **Masking score.** Scores of each run are standardised with that run's mean and standard deviation over the reference cycles, $z_t = (s_t - \bar{s}_{\text{ref}})/\operatorname{sd}_{\text{ref}}$. The rise is the mean $z$ over the faulty cycles minus the mean $z$ over the reference cycles,
$$\text{rise} = \bar{z}_{\text{fault}} - \bar{z}_{\text{ref}},$$
and the masking score compares an updating strategy with the frozen detector of the same detector type and seed,
$$M = 1 - \frac{\text{rise}_{\text{strategy}}}{\text{rise}_{\text{frozen}}}.$$
$M = 0$ means no masking, $M = 1$ means the rise is fully hidden, $M > 1$ means the score falls where the frozen score rises, and $M < 0$ means the strategy is more sensitive than frozen. The ratio is unstable when $\text{rise}_{\text{frozen}}$ is close to zero, so we read it only where the frozen rise is clearly positive.
- **Slow-phase masking and alarm rate.** On ME-AD the slow phase runs from time key 0.80 to the start of each op's final 50 files (label-1 cycles excluded). The slow-phase masking score uses the same formula over these cycles, and the slow-phase alarm rate is the share of slow-phase cycles that alarm. We report the frozen and updated slow-phase rises alongside the ratio.

The pooled metrics on all16 standardise and threshold all 16 ops together. As a supplementary analysis, we also standardised each op on its own label-0 window and averaged rises and AUROC over ops.

### 2.6 Experiments

**E1 (ME-AD).** All16 was run with the AE, VAE and Isolation Forest, and f1 with the AE only (the estimated runtime for the other detectors on f1 exceeded 4 h). Strategies were frozen, split conformal, adaptive conformal, AdaBN, AdaBN_recal, TAAD-style, finetune, finetune_recal and the guard, with the five guard ablations for the AE only. The protocol, including labels, phases and metrics, was written after a pilot run and before the full runs were seen. In total 215 runs were made, none failed.

**E2 (voraus-AD).** Both task conditions and all five slopes were run with the AE (frozen, finetune, finetune_recal, AdaBN, AdaBN_recal, split conformal, adaptive conformal, guard and the five ablations) and with the Isolation Forest (the same without AdaBN and the ablations): 950 runs, none failed. The guard was given the simulated task identifier.

**E3 (NIST UR5).** The AE (eight strategies: frozen, finetune, finetune_recal, AdaBN, AdaBN_recal, split conformal, adaptive conformal and guard) and the Isolation Forest (six strategies, without AdaBN) were run on the main set and on the set without temperature channels: 70 runs per set, none failed.

**guard_v2.** guard_v2 was run once on E1 (f1 with the AE; all16 with the AE, VAE and Isolation Forest) and on the E2 streams, after its settings were frozen.

**Statistics.** Every combination was run with seeds 0-4. Thresholds based on percentiles use the 99th percentile of the calibration scores ($\alpha = 0.01$); the guard and guard_v2 use their own alarm rules. We report the mean over seeds with a 95% t-interval, $\bar{x} \pm t_{0.975,\,n-1}\, s/\sqrt{n}$, where $n$ is the number of seeds (for delay, the number of seeds that detected the fault). With five seeds these intervals are wide and should be read as a rough guide.

**Hardware and software.** Runs used a laptop with an Intel Core i5-13420H CPU, 16 GB RAM and an NVIDIA RTX 4050 GPU (6 GB). E1, E2 and guard_v2 ran on the CPU because the GPU was busy (E1: 2 workers, about 5.8 h wall time; E2: 4 workers with 2 PyTorch threads each, 75 min). E3 ran on the GPU (2 workers, 134 s for the main set). CPU and GPU runs can differ in the last digits. Software: Python 3.11.9, PyTorch 2.11.0 (CUDA 12.8 build), NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, scikit-learn 1.7.2, pymannkendall 1.4.3 and PyArrow 26.0.1 (Paszke et al., 2019; Pedregosa et al., 2011). The code, configuration and score files will be released in a public repository.

---

## 3 Results

### 3.1 E1: real gearbox wear on ME-AD

**Family 1 alone.** Table 1 gives the protocol metrics for the AE on f1. The frozen AE detected the wear in every seed with a delay of 1 ± 1 cycles, at 76.9 ± 24.3 false alarms per 1000 reference cycles and AUROC 0.85 ± 0.04. Plain finetune missed the fault in all five seeds. Its slow-phase masking score was 2.16 ± 0.26 and its final-phase masking score 0.20 ± 0.12. A slow-phase score above 1 means that the finetuned score fell during the slow phase while the frozen score rose; the frozen pooled slow rise on f1 was 0.23 z. Its AUROC stayed at 0.85 ± 0.02.

With per-op standardisation, the finetuned final rise on f1 was 4.5 z against 10.4 z for frozen (masking 0.56), and its slow rise was −0.85 z against +1.34 z. Figure 1 shows the same pattern over time: in the final files the frozen score reaches about $z = 2.0$, while finetune reaches about $z = 1.5$.

finetune_recal has exactly the scores of finetune and therefore the same masking scores. It detected the fault in all seeds (delay 1 ± 1, 10.2 ± 1.6 false alarms per 1000, AUROC 0.85 ± 0.02). Its final-phase alarm rate was 22%, against 53% for frozen and 0% for finetune.

AdaBN detected quickly (2 ± 1 cycles) but had the highest false-alarm rate, 117.9 ± 13.4 per 1000, and the lowest AUROC (0.80 ± 0.04). Its masking scores were small on f1 (0.18 ± 0.01 final, 0.05 ± 0.12 slow). TAAD-style adaptation had the highest AUROC (0.91 ± 0.02) but missed 2 of 5 seeds; the three detected seeds had a delay of 406. Its final masking score was negative (−0.42 ± 0.10), so it amplified the end-stage rise, while its slow-phase score was 0.69 ± 0.12.

Adaptive conformal thresholds left the scores unchanged but cut the false alarms to 11.6 ± 0.6 per 1000. The delay rose to 32 ± 84, and the final-phase alarm rate fell from 53% to 2%. The guard detected the fault in every seed with a delay of 36 ± 26 cycles, 2.7 ± 0.8 false alarms per 1000 and AUROC 0.78 ± 0.09.

**The 16-op stream.** On all16 the pooled metrics were weak for every method. The frozen AE had AUROC 0.66 ± 0.01, delay 80 ± 7 and 49 ± 7 false alarms per 1000; the frozen VAE and Isolation Forest had AUROC 0.63 ± 0.01 and 0.73 ± 0.02. The pooled frozen slow rise was only 0.01 z for the AE and −0.01 z for the VAE, so the slow-phase masking scores on all16 (for example 6.9 ± 22 for AE finetune) are ratios of noise and are not interpreted. Two features of the data explain much of this. Campaign B shows almost no slow wear (frozen per-op slow rise −0.06 z, per-op AUROC about 0.69). And the single pooled threshold sits above campaign A's scores: in all16 the frozen AE alarmed on only 1% of campaign-A final cycles, against 53% when f1 was run alone. Delay and missed counts on all16 therefore mostly reflect campaign B and threshold pooling.

The final-phase masking scores on all16 were positive for every self-updating strategy except TAAD-style: 0.38 ± 0.04 for AE finetune, 0.49 ± 0.14 for VAE finetune, 0.80 ± 0.02 for Isolation Forest finetune, and 0.18 ± 0.03 and 0.12 ± 0.09 for AE and VAE AdaBN. VAE finetune missed 4 of 5 seeds, while AE finetune detected late in all five (483 ± 233). With per-op standardisation, the campaign-A slow-phase masking of finetune was 1.88 ± 0.17 (AE) and 2.23 ± 0.32 (VAE); Isolation Forest finetune fell to a per-op AUROC of 0.37 on campaign A, below chance. The guard had the fewest false alarms (about 1 per 1000 for the AE and VAE, 4 ± 1 for the Isolation Forest) but long delays for the neural detectors: 346 ± 120 for the AE and 388 ± 140 for the VAE, against 52 ± 14 for the Isolation Forest.

**Label sensitivity.** With `changepoint` labels the conclusions did not change, but masking looked stronger: AE finetune on f1 missed 5 of 5 seeds with AUROC 0.68 and final masking 0.81. The reason is that the reference period now includes the stream head, where the adaptive models have not settled. The `dataset` scheme shows this effect in extreme form (finetune AUROC 0.14, AdaBN 310 false alarms per 1000).

### 3.2 E2: drift speed on voraus-AD

Table 2 and Figure 2 give delay and missed detections against ramp speed for the AE.

**With task changes.** Every baseline raised false alarms on the two foreign tasks before the onset (Figure 3). Frozen, finetune, finetune_recal, AdaBN and split conformal had 667 ± 0 false alarms per 1000 pre-onset cycles, AdaBN_recal 333 ± 0 and adaptive conformal 37 ± 6. Their delays therefore measure task alarms, not drift detection: 0 cycles for finetune and AdaBN, and 40 cycles for frozen and split conformal at the slow speeds, which is where the next foreign-task segment starts. At the slow speeds the AUROC of these baselines fell to 0.35-0.63. The guard was the only method with zero false alarms in every run. It detected every ramp, with delays of 9 ± 0, 16 ± 0, 24 ± 1, 59 ± 4 and 126 ± 9 cycles from the fastest to the slowest ramp, and AUROC between 0.882 ± 0.019 and 0.995 ± 0.000. The Isolation Forest gave a similar picture: frozen had 653 ± 24 false alarms per 1000, the guard 0 ± 0.

**Without task changes.** At $s = 0.02$ and $s = 0.01$ every AE strategy detected every ramp, with delays of 7-11 and 16-18 cycles. At slower ramps the self-updating models missed the drift: AdaBN missed 5/5 at $s \le 0.002$, AdaBN_recal missed 2/5 already at $s = 0.005$, finetune_recal missed 2/5 at $s = 0.002$, and finetune and finetune_recal both missed 5/5 at $s = 0.001$. The AE masking scores were 0.83-0.92 for finetune and 0.95-0.98 for AdaBN across all speeds, so even where these strategies still caught a fast ramp, their score rise was much smaller than frozen's. At $s = 0.001$ the AUROC was 0.794 ± 0.021 for frozen, 0.558 ± 0.020 for finetune, 0.524 ± 0.014 for AdaBN and 0.834 ± 0.012 for the guard.

The guard was faster than frozen at the two slowest speeds (54 ± 5 against 73 ± 2 at $s = 0.002$, 93 ± 8 against 138 ± 22 at $s = 0.001$) and 2-4 cycles slower at the fast speeds. With the Isolation Forest the guard's delay at $s = 0.001$ was 64 ± 10. The frozen Isolation Forest's delay of 19 at slow speeds is a chance alarm on stream cycle 139, when the drift is only 0.02 standard deviations, and cannot be told apart from its healthy false-alarm rate of 8 per 1000.

Two caveats apply. The horizon is short: the two slowest ramps reach only 0.42 and 0.21 standard deviations by the end of the stream, so they are only partly developed. And under task changes at $s \le 0.002$ the masking ratios are unstable (for example 2.61 ± 0.43 and 12.69 ± 7.19 for finetune, −5.59 ± 3.65 for AdaBN at $s = 0.001$), because frozen's rise is tiny next to the score spread caused by the tasks.

### 3.3 E3: harmless condition changes on NIST UR5

Table 3 and Figure 4 give false alarms per 1000 cycles on a stream with no fault.

With all 60 channels, the frozen AE alarmed on 802 ± 1 per 1000 cycles. Every updating or threshold-adapting strategy reduced this: finetune to 8 ± 1, adaptive conformal to 24 ± 2, AdaBN_recal to 29 ± 5, AdaBN to 60 ± 2 and finetune_recal to 70 ± 1. Split conformal stayed at 802 ± 1. The guard had 33 ± 1.

Most of the frozen AE's false alarms come from the joint temperatures. These channels barely move during the training recording, so their scaler standard deviation is tiny and any later temperature difference looks large; the largest train-to-calibration shift, in the joint-2 temperature, is 44 training standard deviations. Without the six temperature channels, the frozen AE had 4 ± 0 false alarms per 1000 and no strategy improved on it (finetune 3 ± 1, adaptive conformal 11 ± 1, guard 2 ± 1). This sensitivity set was added after the main results showed the temperature effect; it was not part of the original design.

The Isolation Forest is less affected by temperature. Its frozen rate was 124 ± 60 (79 ± 35 without temperature). Refitting alone did not help (98 ± 13; 90 ± 23 without temperature). finetune_recal reduced the rate to 62 ± 11 (23 ± 4) and adaptive conformal to 13 ± 1 (15 ± 4). The guard with the Isolation Forest raised no alarm in either set.

Two of the re-calibrated AE results are degenerate. After the first fine-tuning step, the finetune_recal threshold re-estimated on the calibration set fell from 375 to 23, and to 1.7 after three updates. The updated model fits the calibration recording better than the stream it was trained on, and it alarmed on 65.5% of the training-condition windows. Without temperature channels this disappears (18 per 1000 on the training condition). AdaBN_recal inflated the calibration threshold to about $6 \times 10^4$, because the batch statistics of near-constant channels are tiny. It still raised few alarms, but for a degenerate reason. The AE results are also nearly identical across seeds (intervals close to zero), because the temperature-dominated scores make the alarm decisions seed-independent.

### 3.4 Guard ablations

Table 4 and Figure 5 compare the guard with its ablations for the AE.

On f1, removing the Mann-Kendall test made the guard much faster (3 ± 7 cycles against 36 ± 26) but raised false alarms from 2.7 ± 0.8 to 21.1 ± 12.0 per 1000. Removing the CUSUM raised false alarms to 7.8 ± 1.4 with a similar delay (41 ± 31). Without the per-task reference, the delay grew to 86 ± 73 and the AUROC fell to 0.50. Without adaptation, every anchor is the original detector; this variant had a delay of 37 ± 37, 0.1 ± 0.1 false alarms per 1000 and the highest AUROC of all variants (0.99). The gap variant was the slowest (191 ± 114).

On all16 the ordering was similar. guard_nocusum (92 ± 39, 6 ± 1 false alarms per 1000) and guard_nomk (58 ± 24, 20 ± 7) were faster than the guard but alarmed more. guard_noreset had AUROC 0.41 ± 0.04. guard_noupdate had the best AUROC (0.83 ± 0.01) but the longest delay (613 ± 15). guard_gap missed all five seeds.

On voraus-AD without task changes, guard_noreset and guard_noupdate were identical to the guard, as expected, and guard_gap never alarmed (AUROC 0.5). guard_nocusum was slightly faster at the slowest speed (85 ± 14 against 93 ± 8) but raised 5 ± 6 false alarms per 1000. With task changes, all variants had zero false alarms; guard_noreset and guard_noupdate lost AUROC at $s = 0.001$ (0.79 and 0.76 against 0.88 for the guard).

### 3.5 guard_v2

**Family 1.** guard_v2 did not improve on the guard on f1 (Table 1). Its mean delay was 53 ± 93 against 36 ± 26, its false-alarm rate 3.2 ± 5.4 against 2.7 ± 0.8, and its AUROC 0.80 ± 0.10 against 0.78 ± 0.09. Per seed, the delays were 3, 30, 34, 185 and 13 cycles: faster than the guard in four seeds, but one seed was very late. One seed had 10.6 false alarms per 1000. finetune_recal (delay 1 ± 1, 10.2 ± 1.6 false alarms per 1000, AUROC 0.85 ± 0.02) remained the better trade-off on f1 among the low-alarm strategies.

**The 16-op stream.** For the AE and VAE, guard_v2 was much faster than the guard (47 ± 29 against 346 ± 120 for the AE; 82 ± 105 against 388 ± 140 for the VAE) and had a higher AUROC (0.75 ± 0.18 against 0.58 ± 0.03; 0.73 ± 0.13 against 0.58 ± 0.04). The cost was more false alarms: 6.6 ± 12.4 and 5.6 ± 7.4 per 1000 against 0.8 ± 0.4 and 0.6 ± 0.4 for the guard, driven mostly by single seeds (24 per 1000 for AE seed 1, 15 for VAE seed 2). With the Isolation Forest guard_v2 failed: 38.2 ± 1.1 false alarms per 1000 and AUROC 0.51 ± 0.01. The caveats on pooled all16 metrics from Section 3.1 apply here too.

**voraus-AD (tuning data).** guard_v2 raised no false alarms. It was faster than the guard on the slowest ramps (93 ± 7 against 126 ± 9 with task changes at $s = 0.001$) and slower on fast ramps (20 ± 1 against 9 ± 0 at $s = 0.02$), with a lower AUROC averaged over slopes (0.922 ± 0.012 against 0.962 ± 0.005 with task changes; 0.870 ± 0.020 against 0.938 ± 0.006 without). Because the fixed bag bounds each p-value below by 1/21, a single extreme cycle cannot produce much evidence, which is consistent with the slower response to fast ramps.

**False-alarm control.** The nominal bound of the e-detector, at most $1000/c = 0.01$ false alarms per 1000 cycles, did not hold on real data. During selection, every trend-bet setting with $c \le 10^3$ gave 6-55 false alarms per 1000 on the healthy ME-AD segment, and $c$ had to be raised to $10^5$ to reach about 2-3 per 1000. The healthy ME-AD scores drift and are autocorrelated, so they are not exchangeable, and $c$ acts as a sensitivity setting rather than a guarantee.
