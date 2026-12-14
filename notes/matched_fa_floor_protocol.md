# E27 protocol: RATCHET-2XF against frozen at matched false alarms (real ME-AD physics)

Fixed on 15 Dec 2026 at about 01:25, before any E27 run.

## Why

E26 made the floor an ablation (F3). On ME-AD it cut f1 false alarms from 31.4 to 10.1 per 1000, but detected f2 later (184 vs 70 cycles). Both are confounded by the false-alarm rate, so the fair comparison is at matched false alarms (E17's method).

## Method

- **Runs.** RATCHET-2XF (`--modes ratchet2 --augment --r2-floor 2`) with E17's threshold scales c ∈ {0.5, …, 5.0} → `E27_meadf1_sweep`, `E27_meadf2_sweep`.
- **Point A.** As in E17: per seed, the smallest c with false alarms ≤ frozen's at c = 1. Frozen's rows are taken from E17's sweeps, which use the same fit.

## Hypotheses

- **M1 (f1).** RATCHET-2XF at point A detects 5/5 with median delay ≤ frozen's.
- **M2 (f2).** The same on f2.
- **M3 (reported, no threshold).** RATCHET-2XF's point-A median delays against RATCHET-2X's from E17 (65 on f1, 194 on f2).

Both outcomes are reported. M1-M3 do not change E26's decision. They only describe the ablation fairly.
