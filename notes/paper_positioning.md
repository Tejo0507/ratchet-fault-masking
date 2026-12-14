# Paper positioning after the related-work check (12 Dec 2026)

Inputs: `notes/related_work_check.md` (verified prior work), `notes/masking_boundary.md`, `notes/guard_v2_guarantee.md`, `notes/e1_results.md`, `notes/e2_results.md`, `notes/e2l_results.md`, `notes/mvtflow_e1_results.md`, `notes/m2n2_e1_results.md`. Every number below is copied from those notes; nothing new was computed here.

## 1. What changes

The related-work check showed that "adaptive monitors can follow and hide slow faults" has been known in process monitoring for about 25 years:
- recursive PCA does not update on alarming samples (Li et al. 2000);
- moving-window PCA uses an N-step-ahead model to expose slow drifts (Wang, Kruger & Irwin 2005, doi:10.1021/ie048873f);
- a 2015 review states the risk directly (De Ketelaere, Hubert & Schmitt 2015, doi:10.1080/00224065.2015.11918137);
- slow "boiling frog" poisoning of retrained detectors is known in security (Rubinstein et al. 2009, doi:10.1145/1644893.1644895).

I checked all three DOIs in Crossref on 12 Dec: the titles, authors, journals and years match.

So the paper must **not** claim to discover or name masking. It is an **empirical and diagnostic** paper. That is a legitimate Original Research paper for Frontiers, but only if the novelty is stated precisely and every claim is scoped to the evidence.

## 2. Contributions, as we can defend them

1. **First measurement of masking for modern self-updating deep detectors and test-time adaptation (TTA) on real robot wear.**
   - Updated AE and VAE miss the ME-AD family-1 wear in 5/5 seeds, and their scores fall while the wear grows (`e1_results.md`).
   - MVT-Flow, the voraus-AD authors' model, does the same when fine-tuned: 5/5 missed, AUROC 0.31, slow-phase score −1.06 z against +0.22 z for frozen (`mvtflow_e1_results.md`).
   - M2N2, a published TTA method that updates only on predicted-normal points, catches the final, faster wear (0/5 missed). Its test-time SGD masks the slow wear: masking score slow 0.76, slow-phase alarm rate 0.001 against 0.337 for its frozen variant. Detrending alone does not mask (masking score slow 0.00) (`m2n2_e1_results.md`, addendum).
   - On ME-AD, every self-updating variant that "catches" the wear catches only the final phase. AE finetune_recal also has masking score slow 2.16 and a slow alarm rate of 0.013 (`label_sensitivity.md`).
   - The other published methods come from Track B (Varshini).
2. **A simple predictive model of when a self-updating detector misses a slow drift.** The memory lag L comes straight from the update rule. The prediction was frozen before new drift speeds were run, and it called 60/60 groups correctly (`masking_boundary.md`).
   - **Scope after the bearing test (`bearing_results.md`):** the model works for injected ramps on real robot data (voraus). On real run-to-failure bearing wear (NASA IMS, prediction committed in 331fc64 before any adaptive run), it does **not** beat the trivial "adaptive detects whenever frozen does" call: 0.84 and 0.76 hit rate, against 0.92.
   - **What did generalise:** masking itself. On all four bearings the adaptive AE and Isolation Forest scores are strongly suppressed: median masking score 0.90 in the slow phase and 0.56 in the final phase, with AE near 0.97. Detection still survives, because the real wear ends in a very large, fast rise of 30–115 training SD that crosses any threshold.
   - **So the paper says:** masking of the anomaly score is a robust effect across robot gearbox and bearing wear. Whether it turns into a *missed* fault depends on how abrupt the end of the wear is, and our simple model predicts that only for ramp-like drifts.
   - Present it as a formalisation of Wang et al.'s lagged-reference idea, not as a new theory.
   - Add the design rule in Section 4 below; that rule is the practical part.
3. **An honest evaluation of a safety layer built from known parts** (frozen per-task anchors, CUSUM, Mann-Kendall, conformal p-values, a Shiryaev-Roberts e-detector).
   - The guard is the only method with very few false alarms (2.7/1000 on ME-AD f1 AE) that never missed the ME-AD wear. With task changes it is the only one with 0 false alarms on voraus.
   - It alarms later than frozen: 36 cycles against 1.
   - The guarantee analysis says exactly what can be claimed: the frozen guard_v2 has no ARL ≥ c guarantee, a calibration-conditional variant does, and real healthy robot data are not exchangeable (`guard_v2_guarantee.md`).

## 3. Claims to drop or soften (checklist for writing)

- [ ] Drop "we identify / introduce / name fault masking". Say instead that we measure a known risk in a new class of detectors on real robot wear.
- [ ] Drop "risks are named but never measured" as a general statement. It is true only for ML/TTA and robot work.
- [ ] Call the boundary a "simple predictive model", not a theory or a law. Cite Wang et al. (2005) as the origin of the lagged-reference idea.
- [ ] Do not call MVT-Flow or MOMENT "TTA methods". They are a static flow model and a foundation model, which we also run with self-updating.
- [ ] Do not present guard_v2 as a new detector. It is an application of conformal Shiryaev-Roberts / CUSUM (Vovk et al. 2021). Bhattacharyya & Ramdas (2026) argue that fixed-bet e-detectors are slow; check this preprint before citing it.
- [ ] **Do not claim "recalibration makes masking worse" in general.** It holds on voraus ramps, where the recal variants miss up to faster ramps (s* 0.0022 against 0.0013 for finetune, 0.0043 against 0.0027 for adabn, 212-cycle stream). It is **reversed** on ME-AD, where finetune misses 5/5 and finetune_recal catches 5/5, through a score-scale effect the model leaves out. State both.
- [ ] **Cross-dataset score suppression (`score_suppression.md`): report the shift-corrected Dc, not the raw D.**
  - Raw D > 0 in 155/160 slow groups, but on ME-AD most of the raw gap is a level offset that is also there on healthy data.
  - Dc (the slow phase) is about 0.3 z on ME-AD, against 4.1 on voraus and 1.3 on the bearings.
  - On NIST benign condition changes D is 46.9, so suppression means "change absorbed", not "wear hidden".
  - Frame it as the core trade-off: an adaptive detector cannot tell a benign change from slow wear, which is exactly why it cuts false alarms and why it hides wear.
- [ ] **Do not claim the boundary model was validated on real wear.** It failed the bearing test (protocol fixed before the runs) (`bearing_results.md`); report it, with the reason (abrupt end of real wear, heavy-tailed scores, and recal behaviour on healthy data not carrying over).
- [ ] **Do not call the 0.80 cut a verified wear-onset time.** Describe it as the late-campaign period with a slow torque rise (`torque_labels.md`).
- [ ] **The boundary predicts missing, not masking.** On long streams the fixed-threshold variants "detect" only through chance healthy alarms, while their masking score is 0.99-1.00 (`masking_boundary.md`, limit 6). The paper must say this plainly.
- [ ] Add one sentence on why gating (M2N2, or recursive PCA's "no update on alarm") does not stop masking: every step of a slow ramp stays below the threshold, so every step is accepted as normal.

## 4. Design rule (from the boundary; back-of-envelope, fixed threshold)

A self-updating detector with memory lag L cycles sees only about s·L of a drift growing at s per cycle. It alarms only if that seen drift is larger than d*, the drift needed to cross its alarm margin (d* = G⁻¹(m), measured on the frozen detector). So:

- **to see wear of speed s, the memory must be at least L ≥ d* / s cycles;**
- equivalently, a detector with memory L will miss every wear slower than s0 = d* / L.

Example with our voraus AE numbers (`masking_boundary.md`, tables T1 and T2):
- **Drift needed:** d* = 0.176 std.
- **Required memory:** wear that takes 1000 cycles to reach 1 std (s = 0.001) needs L ≥ 176 cycles.
- **Actual memories:** finetune remembers L ≈ 58-77 cycles and AdaBN 25-35. Both are too short, so both are predicted to miss. They do miss on the 212-cycle stream: the finetune and AdaBN boundaries s* are 0.0013 and 0.0027, both above 0.001.
- **Noise:** chance closeness to the threshold roughly halves the boundary (s* ≈ s0/2, table T3). So the rule is conservative for missing and says nothing about masking strength.

Caveats for the paper: the rule assumes that the updated model's healthy score level equals frozen's. That is false on ME-AD, and it does not cover task changes. The rule says how slowly a detector must update to keep slow wear visible. It does not say whether this is compatible with the false-alarm rate. That trade-off is exactly what the guard addresses.

## 5. Open items before writing

1. **Wang et al. (2005): resolved without the full text** (`wang2005_check.md`). There is no conflict. Our memory lag L is Wang's N-step-ahead horizon, not the window length. A long window that contains the drift absorbs it into its variance, and z levels off at √3 (`scripts/window_absorption_sim.py`). Cite Wang et al. only for the N-step-ahead idea, and De Ketelaere et al. (2015, §6.2, read directly) for "longer windows are less sensitive".
2. **He & Yang (2011)**, on update period versus slow ramp faults. It may be very close to our boundary and is not yet found. Ask the library, or drop it.
3. **Track B:** W1-ACAS, MOMENT and CANDI (Varshini).

Done since this note was first written:
- **M2N2 masking score:** done (addendum in `m2n2_e1_results.md`).
- **Baselines** (`baselines_results.md`):
  - A fairly calibrated EWMA alarms on 87-95% of healthy ME-AD cycles.
  - The literal threshold re-check collapses, and the re-check on all recent scores masks like conformal_adaptive.
  - The EWMA is faster than the guard on voraus, at 9-115 false alarms per 1000.
- **Label sensitivity** (`label_sensitivity.md`): no conclusion changes at cuts 0.75 and 0.85.
