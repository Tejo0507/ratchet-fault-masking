# Check of Wang, Kruger and Irwin (2005) and the De Ketelaere et al. (2015) paraphrase

Date of check: 12 Dec 2026. Reading only. No piracy sites used.

Short version: I could NOT read the full text of Wang et al. (2005). It is paywalled and no legal open copy turned up. I did read the De Ketelaere et al. passage directly. The two statements do not really conflict with our rule, but the reason is partly my own reasoning (plus a tiny simulation), not something I read in Wang et al.

## 1. Sources found

| Source | URL | What I got |
|---|---|---|
| Wang, Kruger, Irwin 2005 (ACS) | https://pubs.acs.org/doi/10.1021/ie048873f (pp. 5691-5702, published 10 Jun 2005) | Page blocked (HTTP 403). Not read. |
| Queen's Univ. Belfast Pure record | https://pure.qub.ac.uk/en/publications/process-monitoring-approach-using-fast-moving-window-pca/ | Page blocked (403). Only seen through search-engine snippets. No full-text file seen. |
| Semantic Scholar record | api.semanticscholar.org, DOI 10.1021/ie048873f | Metadata only. Open-access status: CLOSED. Abstract field empty. |
| Bohrium and Bib-BVB catalogue records | https://www.bohrium.com/paper-details/process-monitoring-approach-using-fast-moving-window-pca/812271093778743297-4160 | Blocked or unreachable. Abstract seen only second-hand, as a search-tool summary. |
| ResearchGate public page | https://www.researchgate.net/publication/231372102_Process_Monitoring_Approach_Using_Fast_Moving_Window_PCA | Blocked (403). No public PDF seen. |
| Xun Wang's PhD thesis (QUB) | none found | Searched, nothing found. |
| De Ketelaere, Hubert, Schmitt (2015), open author copy | https://lirias.kuleuven.be/retrieve/c958885e-9eb9-4686-bdfc-abc2092e6e25 | FULL TEXT read directly (Section 6.2, "Choice of parameters", p. 17-18). This is the "green" open-access version. |
| Same review, earlier preprint (title "A review of PCA-based ...") | https://wis.kuleuven.be/stat/robust/papers/2013/deketelaere-review.pdf | FULL TEXT read directly. Same passage, same wording. |
| Related paper using the same "V-step-ahead" idea | https://pmc.ncbi.nlm.nih.gov/articles/PMC7746307 | Read via a summary tool. It cites Wang et al. only to say the V-step-ahead idea limits over-fitting. It does not analyse window length and slow drift. |

So for Wang et al. I have only the abstract-level facts (second-hand) below. The detailed text of the paper (equations, exact wording on window length) is NOT verified.

## 2. What Wang et al. state (second-hand, from abstract summaries only)

- The paper gives a fast recursive way to update the mean, variance and correlation matrix of a moving window, then redoes the PCA decomposition. It is said to be faster than the usual moving-window method when the window is longer than about 3 times the number of variables.
- Its second contribution is an "N-step-ahead horizon": the PCA model identified N steps earlier is used to analyse the current sample.
- Reason given: with the usual one-step-ahead monitoring the model keeps adapting, so a developing fault can be absorbed and go undetected.
- Reported example (simple 2-input 2-output case, ramp drift, window 500): one-step-ahead did not detect the drift, 500-step-ahead with T2 did. In a simulated fluid catalytic cracking unit, one-step-ahead handled the first drift but did not clearly detect the second. A horizon of 100 was said to be more sensitive to the second drift while still tolerating normal slow deterioration.
- These numbers come from search-tool summaries of the abstract, not from me reading the paper. Treat them as probable but unconfirmed.

I found nothing, even second-hand, that gives Wang et al.'s own wording about window length versus drift sensitivity.

## 3. What De Ketelaere et al. (2015) state (read directly)

Paraphrase of Section 6.2: Wang et al. update mean and covariance quickly when the window is longer than 3 times the number of variables, and use a V-step-ahead prediction so the model does not adapt so fast that it ignores faults. A model built at time t is used to judge the system at time t+V. The aim is to catch errors that build up too slowly to look abnormal at any single step. They then say that, as the authors point out, a longer window also makes detection less sensitive to slowly accumulating errors (the sentence is, nearly word for word: "using a longer window will also make the fault detection process less sensitive to slowly accumulating errors"). They add that V-step-ahead can work with a smaller data matrix than a longer window would need, so it is cheaper, but V must be chosen on top of the window length.

Note: De Ketelaere et al. do not give a page reference inside Wang et al. and show no equation or figure for this claim. It is a one-sentence paraphrase.

## 4. Do the two really conflict?

Short answer: no, if you separate two different things.

- Window length W: how many samples define the model. A long window averages over more data.
- Horizon or lag N (V in De Ketelaere): the gap between the samples used to build the model and the sample being judged. This is the thing that matches our "memory lag L".

Our rule (offset of about s*L for a drift of slope s) is about the lag. With a plain one-step-ahead moving window the model is built from the last W samples including the drift itself. Then two things happen: the window mean lags (offset about s*W/2), but the window variance also grows (about s*W/sqrt(12)) because the ramp is inside the data. A standardised statistic therefore stops growing: the drift sample sits only about sqrt(3), roughly 1.7 standard deviations, from the window mean, however long W gets. So a longer window "absorbs" a slow drift into its own spread and becomes less sensitive. This is my own derivation. I checked it with a small simulation (ramp slope 0.01 per sample, unit noise, z score of the current sample against the window):

Reproducible version: `python scripts/window_absorption_sim.py` (seed 0; 20 noise draws; median z over 2000 time steps after 2W). The table below is its output. The first, unsaved run gave the same picture, with values within 0.05.

| Window W | one-step-ahead (N=1), median z | horizon N=W, median z |
|---|---|---|
| 20 | 0.10 | 0.30 |
| 100 | 0.48 | 1.44 |
| 200 | 0.87 | 2.60 |
| 500 | 1.43 | 4.26 |
| 1000 | 1.64 | 4.91 |

Analytic limit of the one-step-ahead column: (s·W/2) / (s·W/√12) = √3 ≈ 1.73.

**Consequence for our own model.** AdaBN re-estimates both the BN mean and the BN variance on its recent window, so it also absorbs part of the drift into the variance. Our boundary model (`masking_boundary.md`) includes only the mean lag. That makes it, if anything, optimistic about detection for AdaBN. This should be listed as a limitation.

The one-step-ahead column levels off near 1.7 (the sqrt(3) limit). With the horizon, the model window ends N steps before the sample, so it contains less of the drift, the spread stays small, and the offset s*N keeps counting. This matches Wang's "horizon helps" claim and our "more lag shows more drift" rule. It also fits De Ketelaere's "longer window is less sensitive", but only in the one-step-ahead case, where the window contains the drift. It does not make sense as a general law about lag. The wording in De Ketelaere is loose; I cannot say whether Wang et al. meant exactly this, since I could not read them.

So: our "memory lag" is Wang's N, not Wang's window length. A longer lag shows more drift. A longer window with no extra lag dilutes the drift into the variance. In the simple case where lag is tied to window (lag about W/2), both effects act together and the net detectability levels off rather than growing without limit.

## 5. Suggested sentence for our paper

"We distinguish the memory lag L, the gap between the data that define the adaptive model and the sample being tested, from the window length; a drift of slope s appears as an offset of about s*L, whereas a long window that itself contains the drift absorbs it into its variance estimate, which is why Wang et al. (2005) use an N-step-ahead horizon and why De Ketelaere et al. (2015) note that longer windows are less sensitive to slowly accumulating errors."

Caveat for citing: cite Wang et al. (2005) only for the N-step-ahead idea and its motivation (abstract-level, confirmed by several summaries). For the "longer window = less sensitive" point, cite De Ketelaere et al. (2015, Section 6.2), which I read, or obtain the Wang paper through a library before attributing that statement to Wang directly.

## 6. To do if full certainty is needed

Get the PDF through a university library or the author (Kruger) and check the section that discusses window size and the N-step-ahead example. Also look at the Wang et al. figure showing one-step vs 500-step-ahead.
