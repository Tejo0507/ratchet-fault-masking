# E18 results: pooled-dynamics calibration (stage 1 only; the stop rule fired)

Protocol: `notes/pooled_calib_protocol.md` (c722b41), fixed before any run. Script: `scripts/e18_select_calib.py` → `results/metrics/E18_calib_select.csv`.

Healthy streams with any false alarm (synthetic: 8 tasks × 45 calibration cycles, 1000-cycle stream, RATCHET-2, 40 seeds):

| φ | C0 per-task, block 10 | **C2 per-task, est + PW** | P0 pooled, block 10 | P1 pooled, est | P2 pooled, est + PW |
|---|---|---|---|---|---|
| 0 | 0.625 | **0.100** | 0.675 | 0.325 | 0.175 |
| 0.5 | 0.825 | **0.400** | 0.900 | 0.450 | 0.425 |
| 0.9 | 1.000 | **0.725** | 1.000 | 0.825 | 0.800 |

**Selected: C2** (worst case 0.725). It exceeds 0.20, so **stage 2 was not run**, as the protocol requires.

## Conclusion of the calibration line (E14, E15, E18)

- **Pooling does not help.** Pooling the noise dynamics across tasks does not help. The dominant error is each task's baseline mean and sd estimated from 45 cycles, which the bootstrap cannot fully reproduce over a long horizon.
- **The sieve cannot fill the gap.** The sieve bootstrap (E15) over-corrects on real physics signals and misses wear.
- **For the paper:** with tens of calibration cycles per task, no resampling scheme we tried delivers the nominal familywise false-alarm level. Every monitor shares this, the frozen reference included. The paper therefore:
  1. reports observed false-alarm rates;
  2. compares monitors at matched false alarms (E11, E14 R9, E17);
  3. states that nominal β control needs a few hundred calibration cycles per task. On the synthetic grid that gives ≤ 0.10 at φ = 0 with n ≥ 326, and on KUKA (326 per task) the false alarms are close to frozen's.
- The `calib` and `calib_pool` options stay in the code (default off). They are documented for reproducibility, and none of them is the default.
