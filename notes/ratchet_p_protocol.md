# E12: RATCHET-P, a peer-referenced one-way monitor (protocol)

Fixed and committed on 14 Dec 2026 before any code for it was run. The method has no tuned settings.

## Idea

Wear is usually local: one gearbox, one joint. ME-AD's wear is in the joint-3 gearbox, and KUKA's fault is a single gearbox leak. Many harmless changes are global: temperature, lubricant warm-up, payload, speed. They move every joint's friction indicator together.

So far every monitor compares each joint with its own past. Proposition 4 says no signal-only monitor of that kind can tell a harmless dip-then-return from wear, and on voraus all of them alarm on a harmless return in 10/10 streams. RATCHET-P compares each joint with the other joints of the same robot at the same cycle:

- z_j = (h_j − μ_{task,j}) / σ_{task,j}, using per-task calibration statistics (global ones for tasks not seen in calibration).
- d_j = z_j − median_{k≠j} z_k: the joint's peer contrast.
- The ordinary RATCHET monitor (oneway, unchanged settings) runs on the J contrasts instead of the J indicators.

## Properties to state in the paper (proofs go with the theory section)

- **Common-mode invariance.** A harmless change that adds the same amount a_t to every z_j leaves every d_j unchanged. So the dip-then-return case of Proposition 4 cannot cause an alarm when it is common-mode, and it cannot shift the reference either.
- **Local wear passes through.** Wear w_t on joint i adds w_t to d_i. With J ≥ 4 joints, the median over k ≠ j for any other joint j includes at most one worn joint, so it moves by at most the gap between neighbouring order statistics, not by w_t. Proposition 1 (no absorption) applies unchanged to d.
- **Limitation, stated in advance.** Wear that is identical on all joints is invisible to RATCHET-P by the same invariance. RATCHET-P is a monitor for local wear, not a replacement for RATCHET.

Fleet-level peer comparison between machines is published (Hendrickx et al. 2020, arXiv 1912.12941). What is new here is the comparison within one robot under a one-way reference, with the invariance result above.

## Code

- `fmask.oneway.PeerContrast` (fit on calibration indicators, transform the stream).
- `--peer` option in `scripts/run_owa_voraus.py` and `scripts/run_owa.py`. The strategy name gets the suffix `_peer`.
- `--wear-joints` (voraus: the friction ramp goes into these joints only; the default stays all 6).
- `--dip-jitter X` (voraus: each joint's dip is multiplied by a factor drawn uniformly from [1 − X, 1 + X], with the stream seed).

## Runs

Voraus replicated streams: stream seeds 0-9, notask, onset 120, horizon 1200, the same as E2LFR and E7R. Modes `oneway`, `frozen`, `oneway` + `--peer`.

| exp | content |
|---|---|
| E12_local | wear in joint j only, for each j = 1..6, slope 0.0005 |
| E12_zero | slope 0 |
| E12_return | common-mode 2-SD dip at cycle 20, undone at 600, no wear |
| E12_return_jit | the same, with dip jitter 0.5 |
| E12_dipwear | common-mode 2-SD dip at cycle 20, then wear in joint j only (j = 1..6), slope 0.0005 |
| E12_global | wear in all 6 joints, slope 0.0005 (the predicted limitation) |

Real data, 5 seeds:
- ME-AD family 1 physics indicators (as E1f1_owa_repro), with `--peer`.
- NIST UR5 (E3, harmless payload, speed and cold-start changes only), with `--peer`.

## Hypotheses

In what follows, P = RATCHET-P, R = RATCHET and F = frozen. A missed detection counts as an infinite delay.

- **P1 (local wear).** P detects the single-joint wear in at least 54 of the 60 E12_local runs. The pooled median delay of P is at most 1.3 times that of R.
- **P2 (harmless return).** P alarms in at most 2/10 E12_return streams (R and F: 10/10 in E7R).
- **P3 (non-uniform harmless return).** In E12_return_jit, P alarms in fewer streams than R.
- **P4 (dip then local wear).** In E12_dipwear, P's median delay is smaller than R's. The one-sided Wilcoxon signed-rank test on the 60 paired delays (R minus P) gives p < 0.05.
- **P5 (no wear).** P alarms in at most 2/10 E12_zero streams.
- **L1 (predicted limitation).** P misses the all-joint wear of E12_global in at least 8/10 streams.
- **P6 (real local wear).** P detects the ME-AD family-1 wear (joint-3 gearbox) in 5/5 seeds.
- **P7 (real healthy data, ME-AD).** P's false alarms per 1000 label-0 cycles are lower than R's (mean over seeds).
- **P8 (real harmless changes, NIST UR5).** P's false alarms per 1000 cycles are no higher than R's (mean over seeds).

Every result is reported, including the hypotheses that fail. If P6 fails, RATCHET-P is reported as a negative result.
