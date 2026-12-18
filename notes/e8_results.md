# E8 results: a harmless temporary excursion, then wear

Protocol: `notes/e8_bump_protocol.md`, commit dd1e409 (14 Dec 2026), before the runs.
Evaluation: `python scripts/e8_eval.py`, which writes `results/metrics/E8_per_run.csv`.

Each cell has 10 independent block-bootstrap healthy streams:
- **Bump:** every friction indicator rises by X calibration SDs for cycles 150-199, then returns
  (harmless, label 0).
- **Wear:** the friction ramp starts at cycle 400.
- **Delays:** from cycle 400, as median [95% bootstrap CI].

## Outcomes: all four predictions hold

| | prediction | outcome |
|---|---|---|
| B1 | every monitor alarms on the bump in >= 9/10 streams per cell | **holds** (10/10 everywhere) |
| B2 | no tasks: RATCHET faster than frozen in all 4 cells; Wilcoxon p < 0.05 | **holds**: 4/4, one-sided p = 9.1e-13 (40 pairs) |
| B3 | frozen's delay grows from X = 3 to X = 6; RATCHET's changes by <= 10% | **holds**: frozen 640 -> 1107 and 268 -> 460; RATCHET 300 -> 305 and 137 -> 137 |
| B4 | symmetric misses >= 8/10 at no-task slope 0.0002 | **holds**: 10/10 at both bump sizes |

## Delays (cycles after wear onset)

| bump | condition | slope | frozen | RATCHET | RATCHET-S | RATCHET-D | symmetric |
|---|---|---|---|---|---|---|---|
| 3 SD | no tasks | 0.0002 | 640 [527, 686] | 300 [290, 327] | 262 [213, 285] | 302 [295, 332] | missed 10/10 |
| 3 SD | no tasks | 0.0005 | 268 [221, 281] | 137 [124, 149] | 118 [97, 131] | 134 [122, 146] | 264 [160, 512] |
| 6 SD | no tasks | 0.0002 | **1107 [1012, 1139]** | **305 [291, 346]** | 280 [242, 287] | 310 [298, 337] | missed 10/10 |
| 6 SD | no tasks | 0.0005 | 460 [415, 476] | 137 [124, 149] | 130 [119, 139] | 146 [138, 150] | 264 [160, 512] |
| 3 SD | tasks | 0.0002 | 304 [287, 360] | 305 [292, 345] | 299 [288, 308] | 304 [287, 355] | 568 [396, 654] |
| 3 SD | tasks | 0.0005 | 172 [168, 177] | 155 [147, 168] | 169 [166, 171] | 172 [168, 177] | 167 [156, 170] |
| 6 SD | tasks | 0.0002 | 304 [287, 360] | 305 [292, 345] | 299 [290, 307] | 304 [287, 356] | 577 [406, 668] |
| 6 SD | tasks | 0.0005 | 172 [168, 177] | 156 [151, 170] | 169 [166, 171] | 172 [168, 177] | 168 [166, 172] |

Mean alarms before wear onset, which are all caused by the bump:

| | frozen | RATCHET | RATCHET-S | RATCHET-D | symmetric |
|---|---|---|---|---|---|
| X = 3, no tasks | 1.8 | 1.0 | 1.4 | 1.8 | 2.0 |
| X = 6, no tasks | 3.8 | 2.1 | 3.0 | 3.8 | 3.9 |

## Reading

- **One false alarm leaves the frozen reference desensitised.** Frozen re-arms upward during the
  excursion. Afterwards the wear must first climb past the excursion's height, so its delay grows
  with the excursion: 3.6x slower than RATCHET at X = 6 and the slow slope (1107 vs 305 cycles,
  CIs disjoint).
- **RATCHET's delay is the same as without the excursion** (Prop. 5), and RATCHET raised *fewer*
  alarms during the excursion than frozen.
- **The symmetric reference** misses the slow ramp in every stream.
- **Task changes.** Burn-in re-baselines unseen tasks for every monitor, so the effect disappears.
- **The real ME-AD scores show the same pattern.** After the healthy excursion around cycle 7630,
  RATCHET found the real wear 4-5x sooner than frozen for MOMENT (73 vs 277) and W1-ACAS (27 vs 147),
  though not for iforest (53 vs 3).
- **In the paper,** RATCHET's higher alarm count on detector scores should be reported together with
  this mechanism and with the time to the first false alarm. That metric was added after E6S, as the
  protocol says.
