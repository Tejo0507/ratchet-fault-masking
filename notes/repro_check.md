# Reproduction check: RATCHET on ME-AD family 1 (14 Dec 2026)

Reference run on Tejo's laptop, commit 774a8db:
`python scripts/run_owa.py --dataset me_ad_f1 --modes oneway frozen symmetric cusum --seeds 0 1 2 3 4 --out E1f1_owa_repro`
20 CSVs. SHA-256 list: `D:\Robot_Anomaly_Detection\repro_local_sha256.txt` (local, not in git).

Second machine (Varshini's laptop, worktree D:\fmask\fm-repro at 774a8db): tests 76 passed, 1 skipped.
The voraus data is not on that laptop, so the ME-AD run was requested instead. Hashes still to be compared.

## Finding: the old `E1f1_owa` folder is stale

`results/csv/E1f1_owa` (1 seed, written 13 Dec 01:29) was made with prototype code before the first
commit of the monitor (3cffc1a, 13 Dec 02:14).
- `oneway` and `frozen`: byte-identical to the new run.
- `symmetric` and `cusum`: differ (symmetric 231 vs 118 alarms, cusum 349 vs 154).

No note or paper text cites numbers from `E1f1_owa`; the search found no use. Use `E1f1_owa_repro`
(5 seeds, committed code) for any ME-AD RATCHET physics-indicator results in the paper, and recompute
`results/metrics/E1f1_owa_*` from it before reporting.
