# Related work check: is "self-updating detectors miss slow wear" old news?

Date: 12 Dec 2026. Reading only, no experiments. This note does not repeat papers already in `Literature_Survey.md` (voraus-AD, ME-AD, Grambow, Sun et al. 2024, M2N2, CANDI, Ward, W1-ACAS, Gama et al. 2014, AdaBN, MOMENT and others). M2N2 and CANDI come up again only for one new point about them.

How things were checked:
- **Crossref** means the DOI, authors, year, venue and pages were matched in the Crossref API (`api.crossref.org/works`).
- **OpenAlex abstract** means I read the abstract from the OpenAlex record for that DOI.
- **Full text** means I opened the PDF or HTML and read the passage myself.
- Anything I could not check in a primary source is listed in Section 4.

---

## 1. Verdict (written as a critical reviewer would)

**Contribution 1: self-updating detectors learn slow wear as normal ("masking").**
**The concept is already known. Our evidence for it is new.**
- Process monitoring has known this for about 25 years:
  - Recursive PCA does not update on samples that raise an alarm (Li et al. 2000, as described by De Ketelaere et al. 2015).
  - Wang, Kruger and Irwin (2005) added an N-step-ahead horizon specifically so that slowly developing drifts can still be detected.
  - The 2015 review by De Ketelaere, Hubert and Schmitt says outright that an adaptive model can adapt so fast that it ignores faults, and that some errors build up slowly enough to pass as normal.
- Security research has a name for the deliberate version: the "Boiling Frog" attack (Rubinstein et al. 2009) slowly poisons a retrained PCA anomaly detector.
- SPC knows the same issue for self-starting charts.
- M2N2 already updates only on predicted-normal points, because it knows that adapting on anomalies is harmful.

So we must not claim that we *discover* or *name* masking. What is new:
- (a) we measure masking for modern deep self-updating detectors and test-time adaptation (TTA) style updates (fine-tuning, AdaBN, TAAD-style, and recalibrating variants);
- (b) we do it on real, progressive robot gearbox wear (ME-AD) and on controlled ramps (voraus-AD);
- (c) we show that the published TTA anomaly detectors are exposed to it.

As far as I could find, no paper has measured this for time-series TTA anomaly detectors on robot wear. That empirical claim stands, but it has to be stated as "known risk, first measurement in this setting".
- **Wording fix needed:** MVT-Flow (from the voraus-AD paper) and MOMENT are not TTA methods. Do not list them as "published TTA methods". Call them "frozen or self-updated baselines" instead.

**Contribution 2: the masking boundary (a miss happens when s x L stays under the alarm margin).**
**Partly known.**
- The core idea is already there:
  - a model that lags behind the data sees a ramp of slope s as an offset of about s x (lag);
  - so a monitor that deliberately uses an older model sees more of a slow drift.
- This idea is the whole point of Wang et al.'s (2005) N-step-ahead horizon.
- He and Yang (2011, not verified) reportedly choose how often to update the model when slow ramp faults are present.
- Classic SPC computed run lengths of CUSUM and Shewhart charts under a linear trend (Bissell 1984), but only for charts with fixed parameters.
- A reviewer could call the s x L rule "elementary".

What I did not find anywhere:
- (a) an explicit, fit-free boundary that takes L straight from the update rule of a modern detector (BatchNorm momentum, retraining window, update period);
- (b) a prediction that was frozen before the runs and then tested out of sample on new drift speeds;
- (c) the result that recalibrating the threshold makes masking *worse*, because the threshold rises by about G(R). I think (c) is the most original single finding in the paper.
- **Soften:** call it a "simple predictive model" that formalises a known intuition, not a "theory" or a "law".
- **Must check:** the De Ketelaere review paraphrases Wang et al. as saying that a longer window makes detection *less* sensitive to slowly accumulating errors. That sounds opposite to our s x L logic, where a longer memory means more visible drift. We need to read Wang et al. (2005) in full and explain the difference (probably a different meaning of "window" and "horizon").

**Contribution 3: anchor guard and guard_v2 (conformal p-values plus a Shiryaev-Roberts e-detector).**
**Mostly known as parts. New only as a combination and application, plus our honest guarantee analysis.**
- Each part already exists:
  - never update on out-of-control data, or keep a frozen reference: Li et al. 2000; cautious, delayed parameter learning in Capizzi and Masarotto 2020;
  - conformal CUSUM and Shiryaev-Roberts change detectors: Vovk et al. 2021; Volkhonskiy et al. 2017;
  - e-detectors: Shin et al. 2023;
  - calibration-conditional p-values: Bates et al. 2023.
- A brand-new preprint (Bhattacharyya and Ramdas 2026) argues that standard conformal e-detectors with fixed bets have provably slow detection. guard_v2 uses exactly that (a fixed bet, lambda = 1).
- Our honest guarantee note is a real plus: it shows the frozen guard_v2 has no ARL guarantee and that real data break exchangeability. But it is not a methods novelty.
- **Position the guard as** "a known-ingredient safety layer, evaluated honestly", not as a new detector.

**Overall.** The paper is publishable as an empirical and diagnostic study. It is not a discovery paper. Its novelty is:
- (i) the first measurement of masking for modern self-updating and TTA detectors on real robot wear;
- (ii) a predictive boundary, with the protocol fixed before the runs, derived from the update rule, including the recalibration effect;
- (iii) an honest safety-layer evaluation.

If the introduction keeps saying "self-updating detectors may learn faults as normal, a risk that has been named but never measured", a reviewer who knows process monitoring will reject it. The survey's Theme 5.2 ("risks are named, not measured") is only true for the ML/TTA literature, not for process monitoring.

---

## 2. Verified prior work

### a) Process monitoring: recursive, moving-window and adaptive PCA/PLS

1. **Li, W., Yue, H.H., Valle-Cervantes, S. and Qin, S.J. (2000).** Recursive PCA for adaptive process monitoring. *Journal of Process Control*, 10(5), 471-486. https://doi.org/10.1016/S0959-1524(00)00022-6
   - *Verified:* Crossref. No abstract was available. The content was checked through the full text of De Ketelaere et al. (2015), item 4, which describes it.
   - *What it shows:* Recursive PCA updates the mean, covariance and model to follow normal slow changes. The model is not updated when T² or Q exceeds its limit.
   - *Difference:* This is already an "update only when no fault is detected" remedy. Our point is that such gating does not help against a slow ramp, because each step stays inside the limits. Li et al. did not study that case quantitatively; we do. Cite Li et al. as the origin of gated updating.

2. **Wang, X., Kruger, U. and Irwin, G.W. (2005).** Process monitoring approach using fast moving window PCA. *Industrial & Engineering Chemistry Research*, 44(15), 5691-5702. https://doi.org/10.1021/ie048873f
   - *Verified:* Crossref and OpenAlex abstract.
   - *What it shows:* Fast moving-window PCA plus an N-step-ahead horizon: the model identified N steps earlier scores the current sample. The abstract says this improves the detection of slowly developing drifts.
   - *Difference:* **This is the most dangerous prior paper.** It already has our key mechanism: drift seen = drift built up over the lag, and more lag means more of the drift is visible. What we add:
     - deep and TTA detectors;
     - an explicit miss/detect boundary with L derived from the update code;
     - an out-of-sample test;
     - the recalibration effect.
   - We must cite it and say plainly that our boundary formalises its horizon idea.

3. **Choi, S.W., Martin, E.B., Morris, A.J. and Lee, I.-B. (2006).** Adaptive multivariate statistical process control for monitoring time-varying processes. *Industrial & Engineering Chemistry Research*, 45(9), 3108-3118. https://doi.org/10.1021/ie050391w
   - *Verified:* Crossref and OpenAlex abstract.
   - *What it shows:* Recursive updating of the mean and covariance with time-varying forgetting factors. The control limits are updated too, so it is a "recalibrating" scheme. It is made robust to outliers, and it is claimed to work whether process changes are fast or slow.
   - *Difference:* Like our recal variants, it adapts both the model and the threshold. It treats slow change as normal, to be followed. It does not analyse slow *faults* being followed. Our result that recalibration increases masking is a direct counterpoint.

4. **De Ketelaere, B., Hubert, M. and Schmitt, E. (2015).** Overview of PCA-based statistical process-monitoring methods for time-dependent, high-dimensional data. *Journal of Quality Technology*, 47(4), 318-335. https://doi.org/10.1080/00224065.2015.11918137
   - *Verified:* Crossref, plus full text (preprint PDF from the KU Leuven repository).
   - *What it shows:*
     - It describes the V-step-ahead model of Wang et al. as a way to stop the model "from adapting so quickly that it ignores faults".
     - It says this lets the monitor detect errors that build up slowly enough to pass as normal observations.
     - It notes that recursive PCA is not updated on out-of-control samples.
     - It cites He and Yang (2011) on update intervals for slow ramp faults, and Jin et al. (2006) on stopping adaptation to anticipated disturbances.
     - It also says that a longer window makes detection less sensitive to slowly accumulating errors (see the "must check" in Section 1).
   - *Difference:* This peer-reviewed review states our masking concept in plain words. We cannot claim the concept. We can claim the measurement on deep/TTA detectors and robot wear, and the predictive boundary.

5. **He, X.B. and Yang, Y.P. (2008).** Variable MWPCA for adaptive process monitoring. *Industrial & Engineering Chemistry Research*, 47(2), 419-427. https://doi.org/10.1021/ie070712z
   - *Verified:* Crossref (online 2007, issue 2008). The content comes from the description in De Ketelaere et al. (2015).
   - *What it shows:* The window length changes to match how fast the process changes.
   - *Difference:* An adaptive memory length, i.e. L chosen online. Relevant to our "choose L" discussion. It gives no masking boundary.

6. **Jin, H.D., Lee, Y.-H., Lee, G. and Han, C. (2006).** Robust recursive principal component analysis modeling for adaptive monitoring. *Industrial & Engineering Chemistry Research*, 45(2), 696-703. https://doi.org/10.1021/ie050850t
   - *Verified:* Crossref. The content comes from De Ketelaere et al. (2015).
   - *What it shows:* It chooses when to update, and uses process knowledge to avoid adapting to anticipated disturbances.
   - *Difference:* Another prior remedy of the "update selectively" type.

7. **Qin, S.J. (1998).** Recursive PLS algorithms for adaptive data modeling. *Computers & Chemical Engineering*, 22(4-5), 503-514. https://doi.org/10.1016/S0098-1354(97)00262-7. **Dayal, B.S. and MacGregor, J.F. (1997).** Recursive exponentially weighted PLS and its applications to adaptive control and prediction. *Journal of Process Control*, 7(3), 169-179. https://doi.org/10.1016/S0959-1524(97)80001-7
   - *Verified:* Crossref, existence and metadata only.
   - Use both only as background for "recursive updating with forgetting has a long history". I did not read what they say about faults.

8. **Ge, Z., Song, Z. and Gao, F. (2013).** Review of recent research on data-based process monitoring. *Industrial & Engineering Chemistry Research*, 52(10), 3543-3562. https://doi.org/10.1021/ie302069q
   - *Verified:* Crossref and OpenAlex abstract.
   - A general review that covers time-varying processes. It is useful as the "reviews of adaptive process monitoring" citation. I did not check for a specific masking statement.

9. **Portnoy, I., Melendez, K., Pinzon, H. and Sanjuan, M. (2016).** An improved weighted recursive PCA algorithm for adaptive fault detection. *Control Engineering Practice*, 50, 69-83. https://doi.org/10.1016/j.conengprac.2016.02.010. There is also a published comment on it: **Quiñones-Grueiro, M. and Verde, C. (2017).** *Control Engineering Practice*, 58, 254-255. https://doi.org/10.1016/j.conengprac.2016.10.015
   - *Verified:* Crossref only.
   - Shows that adaptive fault detection is still an active topic. I did not read what the comment criticises (see Section 4).

### b) Concept drift, streaming anomaly detection, poisoning

10. **Rubinstein, B.I.P., Nelson, B., Huang, L., Joseph, A.D., Lau, S., Rao, S., Taft, N. and Tygar, J.D. (2009).** ANTIDOTE: understanding and defending against poisoning of anomaly detectors. *Proc. 9th ACM SIGCOMM Internet Measurement Conference (IMC '09)*, 1-14. https://doi.org/10.1145/1644893.1644895
    - *Verified:* Crossref (first six authors and pages), OpenAlex abstract, and the full text, author version from berkeley.edu, where I read the "Boiling Frog" sections. The last two authors are from the PDF; Crossref lists only six.
    - *What it shows:* A PCA-subspace anomaly detector that is retrained weekly can be poisoned slowly ("Boiling Frog"). Small, gradually growing amounts of chaff shift the model, so later attacks are missed. Robust PCA is proposed as the defence.
    - *Difference:* It is the same mechanism (slow change absorbed by retraining) but caused by an adversary on network traffic. Ours is natural physical wear with no adversary, on robots, with a boundary that predicts the miss. A reviewer could cite this as "known", so we should cite it ourselves.

11. **Kloft, M. and Laskov, P. (2012).** Security analysis of online centroid anomaly detection. *Journal of Machine Learning Research*, 13, 3681-3724. https://jmlr.org/papers/v13/kloft12b.html
    - *Verified:* the JMLR page (no DOI).
    - *What it shows:* Poisoning bounds for an online centroid detector. Without constraints the attack works. A bounded false-positive rate and other constraints limit how much the attacker can gain.
    - *Difference:* This is a formal analysis of how far an online detector's normal model can be dragged, which is close in spirit to a boundary. It assumes an adversary and a centroid detector. We use natural ramps and predict from the update rule and alarm margin. Worth citing as theory that already exists for the adversarial case.

12. **Ahmad, S., Lavin, A., Purdy, S. and Agha, Z. (2017).** Unsupervised real-time anomaly detection for streaming data. *Neurocomputing*, 262, 134-147. https://doi.org/10.1016/j.neucom.2017.04.070. Also **Lavin, A. and Ahmad, S. (2015).** Evaluating real-time anomaly detection algorithms: the Numenta Anomaly Benchmark. *Proc. IEEE ICMLA 2015*, 38-44. https://doi.org/10.1109/ICMLA.2015.141
    - *Verified:* Crossref, plus the OpenAlex abstract for Ahmad et al.
    - *What it shows:* It argues that streams drift, so detectors should learn continuously (HTM), and it introduces NAB.
    - *Difference:* This is the "continual learning is good" view that we test against. Their abstract does not discuss slow anomalies being absorbed. Cite it as the motivation for self-updating detectors.

13. **Ding, Z. and Fei, M. (2013).** An anomaly detection approach based on isolation forest algorithm for streaming data using sliding window. *IFAC Proceedings Volumes*, 46(20), 12-17. https://doi.org/10.3182/20130902-3-CN-3020.00044
    - *Verified:* Crossref. The mechanism is only known from secondary descriptions (see Section 4).
    - *What it shows:* iForestASD, a sliding-window Isolation Forest that is retrained on the latest window.
    - *Difference:* This is exactly our "finetune (iforest)" strategy. It is a streaming baseline we should name.

14. **Salehi, M. and Rashidi, L. (2018).** A survey on anomaly detection in evolving data. *ACM SIGKDD Explorations Newsletter*, 20(1), 13-23. https://doi.org/10.1145/3229329.3229332
    - *Verified:* Crossref and OpenAlex abstract.
    - *What it shows:* A review of unsupervised adaptive anomaly detection for evolving data.
    - *Difference:* It is background. The abstract does not mention masking.

15. **Park, J., Chiang, F. and Milani, M. (2025, revised 2026).** Adaptive anomaly detection in the presence of concept drift (AnDri). arXiv:2506.15831.
    - *Verified:* the arXiv abstract page. It is a preprint, not peer reviewed.
    - *What it shows:* It says that telling concept drift apart from anomalies is critical, and that existing work treats the two separately.
    - *Difference:* It supports our framing that drift and anomaly get confused. It works on general streams, not on slow wear, and gives no boundary.

16. **Hawkins, D.M. (1987).** Self-starting cusum charts for location and scale. *The Statistician*, 36(4), 299-315. https://doi.org/10.2307/2348827. **Hawkins, D.M., Qiu, P. and Kang, C.W. (2003).** The changepoint model for statistical process control. *Journal of Quality Technology*, 35(4), 355-366. https://doi.org/10.1080/00224065.2003.11980233
    - *Verified:* Crossref, the OpenAlex abstract for Hawkins (1987), and the full text of Hawkins et al. (2003).
    - *What they show:* Self-starting charts estimate the in-control mean and SD from all data since start-up. Hawkins et al. (2003) show that how well a shift is detected depends on how much in-control history comes before it.
    - *Difference:* Because the estimates use all data so far, a shift that is not detected gets blended into the estimates. This is the SPC version of masking. I did not find this stated in Hawkins's own words (see Section 4), so present it as our reasoning, not as their claim.

17. **Capizzi, G. and Masarotto, G. (2020).** Guaranteed in-control control chart performance with cautious parameter learning. *Journal of Quality Technology*, 52(4), 385-403. https://doi.org/10.1080/00224065.2019.1640096 (online 2019). Follow-up: **Huberts, L.C.E., Goedhart, R. and Does, R.J.M.M. (2022).** Improved control chart performance using cautious parameter learning. *Computers & Industrial Engineering*, 169, 108185. https://doi.org/10.1016/j.cie.2022.108185
    - *Verified:* Crossref for both. The content comes from the CRAN "CautiousLearning" package description and search-result abstract snippets only.
    - *What it shows:* Parameter estimates are updated with a delay ("cautious learning"), and Huberts et al. update only when there is enough evidence that the process is in control.
    - *Difference:* This is a principled SPC remedy that is very close to our anchor-guard idea: keep a slow or frozen reference so that faults are not learned. We should cite it as the closest SPC analogue of our guard and compare in words.

### c) Test-time adaptation for anomaly detection

18. **M2N2 (Kim, Park and Choo 2024; already in the survey).** *New point, checked in the full text, arXiv:2312.11976v2:*
    - The update loss is masked by (1 - predicted label), so M2N2 updates only on samples it predicts are normal. The authors say plainly that adapting on anomalies can hurt.
    - Their limitations section admits it is hard to separate anomalies from normal data under shift. They do not analyse slow drift being absorbed.
    - *Implication:* M2N2 already has "gated" updating, and it still masks slow wear in our runs. That is a strong point for us, because it shows gating does not stop masking. Say this explicitly.

19. **CANDI (Kim et al. 2026; already in the survey).**
    - The arXiv abstract (2604.01845) says it adapts selectively to potential false positives (False Positive Mining). That is another curated-update remedy.
    - I did not find a statement in the abstract that slow anomalies can be absorbed.

20. **Mao, J., Zhu, M., Pei, Y., Li, L. and Zhu, H. (2026).** When normal-only updates are not enough: test-time adaptation in reconstruction-based time-series anomaly detection. arXiv:2611.23761 (18 Nov 2026).
    - *Verified:* the arXiv abstract page. It is a preprint.
    - *What it shows:* In 180 TTA settings, updating only on benchmark-labelled normal samples did not reliably improve detection (63 showed a clear gain, 90 did not). Lower reconstruction loss did not mean better anomaly ranking.
    - *Difference:* It is the closest recent TTA failure-mode study. It is about sample selection on benchmark datasets, not slow drift being absorbed, and it gives no boundary. It supports our claim that "even with perfect normal-only gating, TTA can fail". Cite it. Because it is very recent, reviewers may know it.

21. I found no paper (searched 12 Dec 2026) that reports a time-series TTA anomaly detector absorbing a *gradual* fault, or that gives a boundary for it. This gap is real, but my search was not exhaustive.

### d) Prognostics and condition monitoring

22. **Letzgus, S. (2020).** Change-point detection in wind turbine SCADA data for robust condition monitoring with normal behaviour models. *Wind Energy Science*, 5(4), 1375-1397. https://doi.org/10.5194/wes-5-1375-2020
    - *Verified:* Crossref and the publisher full text (HTML).
    - *What it shows:*
      - Normal behaviour models trained on data that contain change points end up fitted to several states, possibly including faulty ones.
      - Gradual bearing-temperature drift from normal wear was flagged.
      - The paper also says this drift shows the need for periodic retraining.
    - *Difference:* It shows the tension clearly: in wind condition monitoring, retraining is recommended *and* fault data in the training set is known to be harmful. It does not quantify when retraining hides wear. We do, on robots.

23. **Vallachira, S., Orkisz, M., Norrlöf, M. and Butail, S. (2020).** Data-driven gearbox failure detection in industrial robots. *IEEE Transactions on Industrial Informatics*, 16(1), 193-201. https://doi.org/10.1109/TII.2019.2912809
    - *Verified:* Crossref and OpenAlex abstract.
    - *What it shows:* Gearbox failure detection on field data from 26 industrial robots. Task variability is the main obstacle, handled by preprocessing (differencing and others).
    - *Difference:* Robot gearbox monitoring with static models. It does not study self-updating. It is a good robot-specific citation for "task variability motivates adaptation", which is the reason people adapt and therefore the reason masking matters.

24. **Bittencourt, A.C., Saarinen, K., Sander-Tavallaey, S., Gunnarsson, S. and Norrlöf, M. (2014).** A data-driven approach to diagnostics of repetitive processes in the distribution domain: applications to gearbox diagnostics in industrial robots and rotating machines. *Mechatronics*, 24(8), 1032-1041. https://doi.org/10.1016/j.mechatronics.2014.01.013
    - *Verified:* Crossref only, no abstract read.
    - Robot gearbox wear diagnostics (the survey cites a different Bittencourt paper). Content unchecked.

25. **Robot-specific online-learning health monitoring.** Beyond Sun et al. (2024) and AWARE (Beddow et al. 2026), both already in the survey, I found no peer-reviewed robot paper that studies masking by online updates. (Vendor pages claim "self-learning" robot health monitoring with no validation. Do not cite them.)

### e) Sequential change detection theory

26. **Bissell, A.F. (1984).** The performance of control charts and cusums under linear trend. *Applied Statistics*, 33(2), 145-151 (the end page is from the printed article; Crossref gives only the first page). Corrigendum: *Applied Statistics*, 35(2), 214 (1986). https://doi.org/10.2307/2347439
    - *Verified:* Crossref and OpenAlex abstract.
    - *What it shows:* Run lengths of Shewhart charts and CUSUMs when the out-of-control signal is a gradual linear trend rather than a step.
    - *Difference:* It is the classic reference for detecting ramps with *fixed* charts. Our boundary is about what happens when the detector's reference moves with the ramp. Cite it to show that ramp detection itself is well studied.

27. **Lorden, G. (1971).** Procedures for reacting to a change in distribution. *Annals of Mathematical Statistics*, 42(6), 1897-1908. https://doi.org/10.1214/aoms/1177693055. **Moustakides, G.V. (1986).** Optimal stopping times for detecting changes in distributions. *Annals of Statistics*, 14(4), 1379-1387. https://doi.org/10.1214/aos/1176350164. **Tartakovsky, A., Nikiforov, I. and Basseville, M. (2014).** *Sequential Analysis: Hypothesis Testing and Changepoint Detection*. CRC Press. https://doi.org/10.1201/b17279
    - *Verified:* Crossref for all three.
    - Standard theory: CUSUM is optimal for a step change, and the delay scales like log(ARL) divided by the KL divergence. None of them gives our "adaptive memory versus ramp" boundary.

28. **Vovk, V., Petej, I., Nouretdinov, I., Ahlberg, E., Carlsson, L. and Gammerman, A. (2021).** Retrain or not retrain: conformal test martingales for change-point detection. *Proc. COPA 2021*, PMLR 152, 191-210. https://proceedings.mlr.press/v152/vovk21b.html, arXiv:2102.10439
    - *Verified:* the PMLR page via search. The author list differs between arXiv (six authors) and the COPA PDF (three), so check the PMLR page before citing.
    - *What it shows:* Conformal versions of the CUSUM and Shiryaev-Roberts procedures, with the explicit purpose of deciding when to retrain.
    - *Difference:* **This is the direct prior work for guard_v2** (conformal p-values plus an SR detector). guard_v2 is an application of this idea with per-task anchors. We must cite it next to Shin et al. (2023).

29. **Volkhonskiy, D., Burnaev, E., Nouretdinov, I., Gammerman, A. and Vovk, V. (2017).** Inductive conformal martingales for change-point detection. *Proc. COPA 2017*, PMLR 60, 132-153. https://proceedings.mlr.press/v60/volkhonskiy17a.html, arXiv:1706.03415
    - *Verified:* PMLR and dblp via search.
    - Earlier inductive (split) conformal martingale change detection that assumes i.i.d. data. It is prior work for guard_v2's use of one fixed calibration bag.

30. **Vovk, V. (2021).** Testing randomness online. *Statistical Science*, 36(4), 595-611. https://doi.org/10.1214/20-STS817
    - *Verified:* Crossref.
    - Background on conformal test martingales.

31. **Bates, S., Candès, E., Lei, L., Romano, Y. and Sesia, M. (2023).** Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1), 149-178. https://doi.org/10.1214/22-AOS2244
    - *Verified:* Crossref.
    - The source of the calibration-conditional fix that is already used in `notes/guard_v2_guarantee.md`. Make sure the paper cites it.

32. **Bhattacharyya, S. and Ramdas, A. (2026).** Optimal distribution-free sequential change detection with conformal martingales. arXiv:2609.27179 (v2, 4 Nov 2026).
    - *Verified:* the arXiv abstract page.
    - *What it shows:* Standard conformal test martingales and e-detectors can have provably poor delays. It proposes conformal e-processes with learned scores. It also develops theory for conformal p-values under non-exchangeable data.
    - *Difference:* guard_v2 uses a fixed bet (lambda = 1), which is exactly the kind of method they call suboptimal. A statistics-minded reviewer may raise this. Acknowledge it as a limitation and future work.

**Nothing found that states our exact boundary.** The closest are:
- Wang et al. (2005) and De Ketelaere et al. (2015): the lagged model reveals slow drift;
- Kloft and Laskov (2012): formal bounds on dragging an online centroid detector;
- Bissell (1984): ramps against fixed charts.

---

## 3. Recommended positioning (draft text for the introduction)

> That adaptive monitors can follow, and thereby hide, slowly developing faults has been recognised in process monitoring for over two decades, where recursive and moving-window PCA are not updated on alarming samples and lagged models are used to expose slow drifts (Li et al., 2000; Wang et al., 2005; De Ketelaere et al., 2015), and it is exploited deliberately in slow "boiling frog" poisoning of retrained detectors (Rubinstein et al., 2009). What has not been measured is whether the self-updating deep detectors and test-time adaptation methods now proposed for time-series and robot anomaly detection, which already restrict updates to predicted-normal data (Kim et al., 2024), are exposed to the same failure on real progressive wear. We show on real gearbox wear (ME-AD) and controlled drifts (voraus-AD) that they are, and that recalibrating the alarm threshold, a common fix for false alarms, makes the problem worse. We then turn the known lagged-reference intuition into a simple, fit-free predictive rule, with the memory length taken directly from each detector's update rule, and test it on drift speeds fixed before the runs. Finally, we evaluate a safety layer built from established tools (frozen anchors, CUSUM, Mann-Kendall, conformal p-values and a Shiryaev-Roberts e-detector; Vovk et al., 2021; Shin et al., 2023) and report honestly where its false-alarm guarantee holds and where it does not.

**Claims to soften or drop:**
- Drop "we identify / introduce / name fault masking". Say instead that we measure a known risk in a new class of detectors and on real robot wear.
- Drop "risks are named but never measured" as a general statement. It is only true for the ML/TTA and robot literature.
- Call the boundary a "simple predictive model that formalises the lagged-reference intuition of Wang et al. (2005)". Do not call it a new theory.
- Do not present guard_v2 as a new detector. It is an application of conformal SR/CUSUM (Vovk et al. 2021) with per-task anchors. Its frozen version has no ARL guarantee (our own analysis).
- Remove MVT-Flow and MOMENT from the list of "published TTA methods". They are a static detector and a foundation model.
- Add a sentence on why gating (M2N2-style, or recursive PCA's "no update on alarm") does not prevent masking: every step of a slow ramp stays below the threshold. This is the real link between our boundary and the classic remedy.

---

## 4. Unverified leads (do not cite until checked)

- **He, X.B. and Yang, Y.P. (2011)** on waiting for M samples before updating the PCA model when slow ramp faults are present. Known only from De Ketelaere et al. (2015). I could not find it in Crossref (journal, title and DOI unknown). It may be very close to our boundary (update period versus ramp). **High priority to find.**
- **Wang et al. (2005), full text:** what they actually say about window length and sensitivity to slowly accumulating errors. The De Ketelaere paraphrase seems to contradict our s x L logic. **High priority.**
- **Self-starting charts absorbing undetected shifts:** secondary sources (ResearchGate pages, a paper on recurrent shifts) say a shift may be "permanently missed" if not detected quickly. I did not find this in Hawkins (1987) or Hawkins and Olwell (1998, *Cumulative Sum Charts and Charting for Quality Improvement*, Springer), and I did not open the book.
- **Kadlec, P., Grbić, R. and Gabrys, B. (2011).** Review of adaptation mechanisms for data-driven soft sensors. *Computers & Chemical Engineering*, 35(1), 1-24. https://doi.org/10.1016/j.compchemeng.2010.07.034. Existence is verified in Crossref. I did not read its discussion of moving-window, recursive and just-in-time adaptation or of faults being adapted to. It is likely useful for "two-model" and just-in-time schemes.
- **Jeng, J.-C. (2010).** Adaptive process monitoring using efficient recursive PCA and moving window PCA algorithms. *J. Taiwan Inst. Chem. Eng.*, 41(4), 475-481. https://doi.org/10.1016/j.jtice.2010.03.015. Existence verified in Crossref. Its content is only known from the review.
- **Elshenawy, L.M., Yin, S., Naik, A.S. and Ding, S.X. (2010).** Efficient recursive PCA algorithms for process monitoring. *Ind. Eng. Chem. Res.*, 49(1), 252-259. https://doi.org/10.1021/ie900720w. Existence verified in Crossref. Content not read.
- **Quiñones-Grueiro and Verde (2017):** a comment on the weighted recursive PCA paper. What it criticises is unknown, and it could be about adapting to faults.
- **Quiñones-Grueiro, M., Prieto-Moreno, A., Verde, C. and Llanes-Santiago, O. (2019).** Data-driven monitoring of multimode continuous processes: a review. *Chemometr. Intell. Lab. Syst.*, 189, 56-71. https://doi.org/10.1016/j.chemolab.2019.03.012. Existence verified. I did not check for a statement about adaptive methods following slow faults.
- **Lu, J., Liu, A., Dong, F., Gu, F., Gama, J. and Zhang, G. (2019).** Learning under concept drift: a review. *IEEE TKDE*, 31(12), 2346-2363. https://doi.org/10.1109/TKDE.2018.2876857. Existence verified (Crossref shows the 2018 early-access version). Its content on gradual versus incremental drift was not read.
- **iForestASD details** (retraining when the anomaly rate in the window exceeds a threshold u) come from secondary sources (a survey of isolation methods, an MDPI comparison paper). The original paper was not read.
- **Nelson and Joseph (2006),** the infinite-window version of centroid poisoning. It is cited in Kloft and Laskov, but I could not find it in Crossref.
- **Guha et al. (2016),** Robust Random Cut Forest (ICML, PMLR 48), and **Tan, Ting and Liu (2011),** HS-Trees (IJCAI). Not verified in this session. They are streaming anomaly detection baselines with sliding windows.
- **Wind-turbine normal-behaviour-model overview (Wind Energy Science 8:893, 2023):** from a search snippet, which says unhealthy training data degrades these models. Authors and DOI not checked.
- **Classic remark that adaptive thresholds increase detection time** for incipient faults (from an "adaptive threshold PCA" ResearchGate item). Source not identified.
