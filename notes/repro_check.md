# Reproduction check: RATCHET on ME-AD family 1 (14 Dec 2026)

Reference run on Tejo's laptop, commit 774a8db:
`python scripts/run_owa.py --dataset me_ad_f1 --modes oneway frozen symmetric cusum --seeds 0 1 2 3 4 --out E1f1_owa_repro`
20 CSVs. SHA-256 list: `D:\Robot_Anomaly_Detection\repro_local_sha256.txt` (local, not in git).

Second machine (Varshini's laptop, worktree D:\fmask\fm-repro at 774a8db): tests 76 passed, 1 skipped.
The voraus data is not on that laptop, so the ME-AD run was requested instead.

**Result: all 20 CSVs are byte-identical (SHA-256) on the two machines.**
- **Second machine:** i7-13620H, Python 3.11.9, numpy 2.4.6, pandas 3.1.0.
- **Run:** CPU only, 678 s. Her manifest file's SHA-256 is F45E0025…C5BAC842AC.
- **Thresholds and alarm counts:** match ours exactly. For example, RATCHET seed 0 gave
  thr 12.37 and 86 alarms on both.
- **For the paper:** the RATCHET results reproduce exactly on a second machine.

## Finding: the old `E1f1_owa` folder is stale

`results/csv/E1f1_owa` (1 seed, written 13 Dec 01:29) was made with prototype code before the first
commit of the monitor (3cffc1a, 13 Dec 02:14).
- `oneway` and `frozen`: byte-identical to the new run.
- `symmetric` and `cusum`: differ (symmetric 231 vs 118 alarms, cusum 349 vs 154).

No note or paper text cites numbers from `E1f1_owa`; the search found no use. Use `E1f1_owa_repro`
(5 seeds, committed code) for any ME-AD RATCHET physics-indicator results in the paper, and recompute
`results/metrics/E1f1_owa_*` from it before reporting.
