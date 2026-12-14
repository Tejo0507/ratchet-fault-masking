# E18 protocol: pooled-dynamics calibration for many-task robots

Fixed on 15 Dec 2026 at about 00:00, before any run (synthetic or real).

## Why

E14/E15 showed that per-task calibration pools of 45 cycles (ME-AD) make the bootstrap threshold too low. After per-task standardisation, the noise dynamics of a joint signal should be similar across the tasks of one robot. Resampling the dynamics from the **union** of all tasks' standardised pools gives the bootstrap 8 × 45 = 360 cycles on ME-AD. The per-task baseline estimation error still uses each task's own 45 cycles, through the estimation-aware step.

Implementation: `OneWayMonitor(calib=..., calib_pool=True)`.

## Stage 1: synthetic selection (known truth)

**Grid.**

- 8 tasks, each with its own healthy mean and sd (drawn once per seed).
- Shared AR(1) dynamics with φ ∈ {0, 0.5, 0.9}.
- 45 calibration cycles per task.
- A 1000-cycle stream in 8 task blocks of 125 cycles.
- Each task's stream continues its own AR process.
- RATCHET-2, β = 0.05, B = 100, 40 seeds.

**Candidates.**

- C0: per-task, block 10 (current).
- C2: per-task, estimation-aware, Politis-White block.
- P0: pooled, block 10.
- P1: pooled, estimation-aware, block 10.
- P2: pooled, estimation-aware, Politis-White block on the union.

**Rule.** Pick the candidate with the smallest worst-case excess of the healthy any-alarm rate over β across the three φ cells. Ties within 0.025 go to the lower mean slow-channel threshold. If the winner's worst-case rate exceeds 0.20, stop: the real stage is not run, and the result is reported.

## Stage 2: real data (only if stage 1 passes)

RATCHET-2X (`--augment`) with the selected calibration, on ME-AD f1 and f2 physics, with the strategy suffix from the mode name. Compared with E16's RATCHET-2X (default calibration) and frozen.

- **G1 (no masking).** 5/5 on both families.
- **G2 (false alarms).** FA ≤ E16 RATCHET-2X's on both families (f1 31.4, f2 5.99).
- **G3 (speed).** Median delay ≤ frozen's on both families (69, 224).

**Decision.** The selected calibration becomes RATCHET-2X's default if G1, G2 and G3 all hold. Otherwise it is reported as a tried variant.
