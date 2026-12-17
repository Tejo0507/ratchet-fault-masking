# E13 results: RATCHET and RATCHET-P on ME-AD family 2 (second independent real stream)

Protocol: `notes/family2_protocol.md`, committed (0eed81c) before the runs. Runs: `run_owa.py --dataset me_ad_f2` (folder `E13_meadf2_owa`) and `--peer` (folder `E13_meadf2_peer`). Evaluation: `scripts/e13_eval.py` → `results/metrics/E13_per_run.csv`.

The stream is campaign B, ops 2000-3100: 12,506 cycles, 400 final-phase (label 1) cycles. These are 8 operations that none of the earlier RATCHET results used, on the same robot and the same joint-3 gearbox. Seeds 0-4.

| monitor | FA / 1000 label-0 cycles | final phase detected | median delay (stream cycles) | final-phase alarm rate |
|---|---|---|---|---|
| frozen reference | 1.09 | 5/5 | 224 | 0.050 |
| **RATCHET** | 3.33 | **5/5** | 210 | 0.032 |
| symmetric reference | 3.12 | 5/5 | 178 | 0.060 |
| **RATCHET-P** | **2.86** | **5/5** | **9** | 0.040 |
| frozen AE, its own threshold (two_level_results.md) | 181 | - | - | AUROC 0.50 |

## Hypotheses

- **F1 (RATCHET detects 5/5): HOLDS.**
- **F2 (RATCHET ≤ 10 FA/1000): HOLDS** (3.33).
- **F3 (RATCHET-P detects 5/5): HOLDS.**
- **F4 (fewer false alarms than the frozen AE's own threshold): HOLDS.** 3.33 against 181 per 1000, 54x fewer.

## Reading

- **The physics monitors see family 2's fault; the deep detector did not.** The frozen AE has AUROC 0.50 on this stream and 181 false alarms per 1000. RATCHET catches the fault in 5/5 seeds with 54x fewer false alarms.
- **RATCHET-P is 23x faster here** (9 vs 210 cycles), with fewer false alarms than RATCHET (2.86 vs 3.33). The joint-3 gearbox fault is local, which is the case RATCHET-P was designed for. On family 1 it was 1.8x faster (37 vs 67). Two independent real streams now agree.
- **Weakness answered.** "One ME-AD stream" is no longer true: family 2 is a second independent real stream, and every prediction held on it.
- **Caveat.** Family 2 has little slow wear (two_level_results.md), so this tests the end-stage fault, not slow creep. The slow-phase alarm rate is about 0 for every monitor.
