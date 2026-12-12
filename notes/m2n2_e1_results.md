# M2N2 on ME-AD family 1 (Track B, issue #11)

Run on 12 Dec 2026 on my laptop (RTX 5050, but M2N2 runs on the CPU because that is the runner's default), ME-AD family 1 stream (ops 1050-1053 and 1100-1103, `labels="dataset_mid"`, `n_stream_healthy=25`, `order="counter"`), so it is the same stream as the main E1f1 results. The loader printed `train 160 calib 200 stream 15580`. M2N2 is used with the default settings in `methods/m2n2/m2n2_cycle.py` (MLP autoencoder, window 8, latent 16, 30 epochs, gamma 0.99, test-time lr 1e-3) and its three default strategies, `m2n2` (detrend + online SGD), `m2n2_static` (detrend only) and `m2n2_notrend` (online SGD only), with seeds 0-4. Threshold = 99th percentile of the calibration scores. There were 15 runs and none failed. Seed 0 (all three strategies) took 12.0 min and seeds 1-4 took 149.3 min, so about 2.7 h in total. I did not change any setting or the batch size.

Command: `tools/run_trackb.ps1 -Method m2n2` (outside the repo). It calls `methods/m2n2/run_m2n2.py --dataset me_ad --dataset-kwargs ... --experiment E1f1_m2n2`. Metrics: copy `results/csv/E1f1_mid/labels.csv` into the experiment folder (it has the `time_key` column), then `scripts/compute_metrics.py --experiment E1f1_m2n2 --ref label0 --slow-time 0.80 1.01`.

| strategy | delay (cycles) | missed | FA / 1000 | AUROC | AUPRC | masking score |
|---|---|---|---|---|---|---|
| m2n2 | 21.4 ± 55.3 | 0/5 | 0.5 ± 0.1 | 0.910 ± 0.017 | 0.683 ± 0.016 | n/a |
| m2n2_static | 0 ± 0 | 0/5 | 32.5 ± 15.5 | 0.902 ± 0.034 | 0.643 ± 0.061 | n/a |
| m2n2_notrend | 0.6 ± 0.7 | 0/5 | 1.7 ± 0.7 | 0.930 ± 0.011 | 0.761 ± 0.018 | n/a |

(± = 95% t-interval over 5 seeds.)

Why the masking score is missing: `compute_metrics.py` takes the "no adaptation" reference from a strategy called `frozen` in the same method, or else from method `core`. M2N2 has no `frozen` strategy and there are no `core` runs in this experiment, so `rise_frozen` is empty and the masking score comes out as NaN. I did not change `src/fmask/` to work around this. `m2n2_static` is the closest thing to frozen (no weight updates), but it still removes the slow trend, so it is not a true frozen baseline.

What it shows:
- M2N2 catches the wear in every seed (0/5 missed) and full M2N2 has very few false alarms (0.5 per 1000 cycles). The large delay interval comes from one seed: seeds 0-3 alarm after 1-2 cycles, seed 4 only after 101 cycles (median 2).
- The online SGD step is what removes the false alarms. With detrending only (`m2n2_static`) the false-alarm rate is 32.5 per 1000; adding SGD brings it to 0.5 (`m2n2`) or 1.7 (`m2n2_notrend`). AUROC stays around 0.90-0.93 for all three.
- Over the whole stream the anomaly score still rises a lot for all three strategies (`rise_adaptive` about 3.1 z for m2n2, 2.9 z for static, 3.6 z for notrend), so the abrupt wear is not masked here.
- Slow-wear phase (time key 0.80 to 1.01): here adaptation does flatten the score. `rise_slow_adaptive` is +0.51 z for `m2n2_static` (seed range 0.45 to 0.64), +0.12 z for `m2n2` (0.08 to 0.17) and -0.04 z for `m2n2_notrend` (-0.06 to -0.01). `rise_slow_frozen` is empty for the reason above. Slow-phase alarm rate: static 0.160, m2n2 0.001, notrend 0.020. So the SGD versions almost stop alarming during slow wear, which looks like masking, but without a frozen reference I cannot give a masking score for it.

## Addendum (Tejo, 12 Dec): frozen reference and reproduction on a second machine

**What was added.** A true frozen variant, `"frozen": (False, False)` in `STRATEGIES` (`methods/m2n2/m2n2_cycle.py`): no detrending and no test-time update, same model and training. It is the reference that `compute_metrics.py` needs for the masking score. All four strategies were then re-run with seeds 0-4 on Tejo's laptop:
- CPU, 3 threads per run, 4 runs in parallel; tool `tools/run_m2n2_verify.ps1`, outside the repo;
- same stream, loader output `train 160 calib 200 stream 15580`;
- same metrics flags (`--ref label0 --slow-time 0.80 1.01`, with E1f1_mid's `labels.csv`);
- 20 runs, none failed.

**Reproduction.** The m2n2, m2n2_static and m2n2_notrend results agree with the table above.
- Matching numbers: delay 21.4 ± 55.3 (seed 4 = 101), 0/5 missed, AUROC 0.911 / 0.902 / 0.930, and slow rises +0.12 / +0.51 / −0.04.
- Small differences in FA/1000 ref: 0.5 / 33.7 / 1.9 here against 0.5 / 32.5 / 1.7 above. CPU results depend on the thread count, and we found the same for our own E1 runs.

| strategy | delay | missed | FA/1000 ref | AUROC | slow alarm rate | rise slow (z) | masking score | masking score slow |
|---|---|---|---|---|---|---|---|---|
| frozen | 0 ± 0 | 0/5 | 144.9 ± 76.9 | 0.958 ± 0.018 | 0.337 | +0.51 (0.47 to 0.61) | 0 | 0 |
| m2n2_static | 0 ± 0 | 0/5 | 33.7 ± 14.3 | 0.902 ± 0.038 | 0.162 | +0.51 (0.45 to 0.67) | 0.34 ± 0.08 | 0.00 ± 0.07 |
| m2n2 | 21.4 ± 55.3 | 0/5 | 0.5 ± 0.1 | 0.911 ± 0.017 | 0.001 | +0.12 (0.08 to 0.17) | 0.30 ± 0.05 | 0.76 ± 0.09 |
| m2n2_notrend | 0.6 ± 0.7 | 0/5 | 1.9 ± 1.2 | 0.930 ± 0.009 | 0.022 | −0.04 (−0.07 to −0.01) | 0.20 ± 0.08 | 1.08 ± 0.05 |

**What it shows.**
- **The test-time SGD, not the detrending, masks the slow wear.**
  - Detrending alone (m2n2_static) keeps the full slow-phase rise of frozen: masking score slow 0.00.
  - The SGD step removes 76% of it in full M2N2 and all of it without detrending (1.08). The slow-phase alarm rate falls from 0.337 (frozen) to 0.001 (m2n2).
  - This holds even though M2N2 updates only on time steps below its threshold: every step of slow wear stays below the threshold, so all of it is learned as normal.
- **M2N2 still catches the final, faster wear phase** in every seed. Its score over the whole stream still rises 3.0-3.3 z, against 4.1-4.9 z for frozen.
- **So M2N2 behaves like our recalibrating variants:** few false alarms (0.5 against 144.9 per 1000 for frozen), the slow wear hidden, and the final phase detected.
- **The frozen reference is noisy.** M2N2's frozen model raises many false alarms (145 per 1000), and the frozen slow rise (0.51 z) is larger than for our AE (0.23 z). That makes this masking ratio more stable than the AE one.

Score CSVs: `results/csv/E1f1_m2n2/`; metrics: `results/metrics/E1f1_m2n2_*`.
