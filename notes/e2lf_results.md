# E2LF: long-horizon friction ramps (voraus-AD): one-way vs symmetric

Streams: `run_e2.py --shape friction --horizon 1200` (the E2L long healthy stream: 332 original
cycles, then resampled cycles, seed 2026; onset 120; 1200 cycles after onset), slopes 0.002,
0.0005, 0.0002, 0.0001 training-std per cycle, conditions tasks / notask, seeds 0-2.
Detectors: AE frozen, finetune_recal, adabn_recal, guard; OWA frozen, oneway, symmetric (+ cusum,
not predicted).

## Frozen prediction

**Written 2026-12-13 02:25 (+0530), before any E2LF run.** At that time no folder
`results/csv/E2LF_ramp` existed. The numbers are printed by
`python scripts/owa_theory_sim.py --e2lf-prediction`, which reads only the E2F metrics
(`results/metrics/E2F_ramp_per_run.csv`) and the slope-0 long healthy AE runs
(`results/csv/E2LZ_zero`), plus the calibration constants from `owa_theory_sim.py --voraus`
(thresholds from calibration cycles only; ramp gain on the indicators). This section is not
changed after the run.

### Inputs (from script output)

- Friction-ramp gain on the indicators (indicator sd per unit drift): joints 1-6 = 23.2, 31.7,
  18.8, 20.3, 11.5, 13.7; the statistic is a max over joints, so g = 31.7 (joint 2) sets the scale.
- OWA thresholds h (units of sigma_eff = 0.196 indicator sd), E2F -> E2LF horizon:
  notask frozen 7.15 -> 7.60, oneway 10.88 -> 13.00, symmetric 5.81 -> 6.50;
  tasks frozen 8.50 -> 10.25, oneway 9.88 -> 12.05, symmetric 6.27 -> 6.54.
- frozen/oneway (theory (b), notes/owa_theory.md): delay = 12 + C/s, C taken from E2F delays
  (median of (delay - 12)*s over s = 0.001-0.005) and scaled by h_long/h_short.
- symmetric (theory (a)): visible drift capped at g*n_task*s*L (L = 49.5 own cycles;
  n_task = 3 with task changes because each task's state only moves on that task's cycles, so the
  drift per own cycle is 3s). delta/h = cap / threshold. delta/h > 1: deterministic detection;
  delta/h < 1: detection only noise-assisted (synthetic check: missed 0.17 at delta/h = 0.23 and
  0.70 at 0.08 over 2000 cycles of white noise; the real indicator has heavier excursions,
  h is about 2x the white-noise value in sigma_eff units, so misses are more likely here).
- AE frozen / guard: detection when the drift reaches D (median drift at detection in E2F,
  s = 0.002-0.01): frozen notask D = 0.34, guard D = 0.28 (both conditions). The slope-0 long
  healthy stream gives frozen AE a chance alarm at delay 268 (notask, all 3 seeds) and 40 (tasks,
  task-change alarms). No long healthy guard run exists; guard is assumed to have no chance alarm
  (0 pre-onset false alarms in E2F).
- AE finetune_recal / adabn_recal: E2F notask already misses 3/3 at s = 0.002, and the masking
  boundary model (notes/masking_boundary.md, T3) gives the same recal boundary for 212 and 1200
  cycles; slower slopes are deeper inside the masking region.

### Predicted missed (of 3) / delay (cycles after onset)

| detector | cond | s=0.002 | s=0.0005 | s=0.0002 | s=0.0001 |
|---|---|---|---|---|---|
| OWA oneway | notask | 0 / ~45 | 0 / ~145 | 0 / ~340 | 0 / ~670 |
| OWA frozen | notask | 0 / ~40 | 0 / ~125 | 0 / ~300 | 0 / ~590 |
| OWA symmetric | notask | 0 / ~38 | 0 / 150-400 (noise-assisted, delta/h 0.60) | 3 (low confidence, delta/h 0.24) | 3 (delta/h 0.12) |
| OWA oneway | tasks | 0 / ~46 | 0 / ~145 | 0 / ~350 | 0 / ~680 |
| OWA frozen | tasks | 0 / ~48 | 0 / ~155 | 0 / ~375 | 0 / ~735 |
| OWA symmetric | tasks | 0 / ~58 | 0 / ~155 | 0 / 300-600 (delta/h 0.72) | 3 (low confidence, delta/h 0.36) |
| AE frozen | notask | 0 / ~160-170 | 0 / <=268 (chance alarm) | 0 / 268 (chance alarm, not the ramp) | 0 / 268 (chance alarm) |
| AE finetune_recal | notask | 3 | 3 | 3 | 3 |
| AE adabn_recal | notask | 3 | 3 | 3 | 3 |
| AE guard | notask | 0 / ~138 | 0 / ~550 (or 3 if guard's updates absorb it) | 3 | 3 |
| AE frozen | tasks | 0 / 40 (task-change alarm) | 0 / 40 | 0 / 40 | 0 / 40 |
| AE finetune_recal | tasks | 0 / 33-40 (task-change alarms) | same | same | same |
| AE adabn_recal | tasks | 0 / 33-40 (task-change alarms) | same | same | same |
| AE guard | tasks | 0 / ~140 | 0 / ~560 (or 3) | 3 | 3 |

Pre-onset false alarms are fixed by the first 120 cycles, which equal E2F's: OWA 0, guard 0,
AE notask 8-14 /1000, AE tasks 333-667 /1000. OWA seeds share one stream (only the bootstrap seed
differs), so OWA cells are expected to be 0 or 3, not 1 or 2.

**Core claims to test.** (1) One-way detects every slope down to 0.0001 in both conditions with
delay roughly proportional to 1/s. (2) Symmetric (same indicator, memory 100) misses the slowest
slope(s): 0.0001 in both conditions and 0.0002 in notask; where it detects below delta/h = 1, it
is slower than one-way. (3) The AE recal strategies miss every slope in notask; AE frozen
"detects" the slow slopes only through the chance alarm at 268; guard misses s <= 0.0002.

## Outcome (run 13 Dec 2026, after the prediction above)

Runs: `run_e2.py run --shape friction --horizon 1200 --out E2LF_ramp --detectors ae --strategies
frozen finetune_recal adabn_recal guard --seeds 0 1 2 --slopes 0.002 0.0005 0.0002 0.0001
--conditions tasks notask` (GPU, 96 jobs, 0 failures) and `run_owa_voraus.py --out E2LF_ramp
--horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001`. Metrics: `run_e2.py metrics --shape friction
--horizon 1200 --out E2LF_ramp` -> `results/metrics/E2LF_ramp_per_run.csv` (192 runs).
Extra control (not part of the prediction): OWA on the slope-0 long healthy stream
(`run_owa_voraus.py --out E2LFZ_owa --horizon 1200 --slopes 0`) gives **0 alarms in all 24 runs**
(4 modes x 3 seeds x 2 conditions). So every OWA detection below comes from the ramp.

Cells: missed (of 3) / mean delay over detecting seeds [min-max]; "3" = all missed.
Pre-onset false alarms per 1000 are as predicted: OWA 0, guard 0, AE notask 8-11, AE tasks 333-667.

| detector | cond | s=0.002 | s=0.0005 | s=0.0002 | s=0.0001 |
|---|---|---|---|---|---|
| OWA oneway | notask | 0 / 43 [43-44] | 0 / 144 [144-145] | 0 / 300 [284-331] | 0 / 693 [659-762] |
| OWA frozen | notask | 0 / 42 | 0 / 139 | 0 / 330 [316-337] | 0 / 532 [529-533] |
| OWA symmetric | notask | 0 / 37 [35-38] | 0 / 488 | 3 | 3 |
| OWA cusum | notask | 0 / 46 | 0 / 131 | 0 / 262 | 0 / 459 |
| OWA oneway | tasks | 0 / 55 | 0 / 144 | 0 / 277 | 0 / 613 [534-652] |
| OWA frozen | tasks | 0 / 54 | 0 / 165 [156-170] | 0 / 317 [284-335] | 0 / 661 [581-702] |
| OWA symmetric | tasks | 0 / 46 | 0 / 145 | 0 / 503 [488-533] | 3 |
| OWA cusum | tasks | 0 / 125 | 0 / 299 | 0 / 468 | 0 / 702 |
| AE frozen | notask | 0 / 159 [149-170] | 0 / 268 | 0 / 268 | 0 / 268 |
| AE finetune_recal | notask | 3 | 1 / 268 | 1 / 268 | 0 / 443 [268-792] |
| AE adabn_recal | notask | 0 / 268 | 0 / 300 [268-365] | 0 / 376 [268-593] | 0 / 376 [268-593] |
| AE guard | notask | 0 / 139 [137-141] | 0 / 450 [445-452] | 2 / 919 | 3 |
| AE frozen | tasks | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 |
| AE finetune_recal | tasks | 0 / 33 [19-40] | 0 / 40 | 0 / 40 | 0 / 40 |
| AE adabn_recal | tasks | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 |
| AE guard | tasks | 0 / 134 [133-137] | 0 / 370 | 1 / 1084 [1081-1086] | 3 |

**The AE recal "detections" in notask are chance alarms.** Every post-onset alarm of
finetune_recal and adabn_recal falls on a cycle where the slope-0 healthy frozen AE
(`results/csv/E2LZ_zero`) also alarms (delays 268, 335, 365, 593, 715, 792, ...). This holds at
every slope and seed (0-10 alarms per run). Their masking scores are 0.85-10.2 (frozen 0). AE
frozen at s <= 0.0002 behaves the same way: all its post-onset alarms fall on those cycles. At
0.0005 it raises 387-408 post-onset alarms, so there the ramp is real.

### Prediction vs outcome

| group | predicted | observed | verdict |
|---|---|---|---|
| OWA oneway, notask | 0 missed; ~45 / 145 / 340 / 670 | 0 missed; 43 / 144 / 300 / 693 | confirmed (delays within 12 %) |
| OWA oneway, tasks | 0 missed; ~46 / 145 / 350 / 680 | 0 missed; 55 / 144 / 277 / 613 | confirmed (delays within 21 %) |
| OWA frozen, notask | 0; ~40 / 125 / 300 / 590 | 0; 42 / 139 / 330 / 532 | confirmed (within 11 %) |
| OWA frozen, tasks | 0; ~48 / 155 / 375 / 735 | 0; 54 / 165 / 317 / 661 | confirmed (within 15 %) |
| OWA symmetric, notask | 0/38; 0 at 150-400; 3 (low conf.); 3 | 0/37; 0/488; 3; 3 | all missed calls right; the delay at 0.0005 is longer than the predicted range |
| OWA symmetric, tasks | 0/58; 0/155; 0 at 300-600; 3 (low conf.) | 0/46; 0/145; 0/503; 3 | confirmed |
| AE frozen, notask | 0/160-170; 0/<=268; 0/268 (chance); 0/268 (chance) | 0/159; 0/268; 0/268; 0/268 (chance cycles at s <= 0.0002) | confirmed |
| AE finetune_recal, notask | 3 / 3 / 3 / 3 | 3 / 1 / 1 / 0 | wrong on "missed". The recal threshold does not suppress the healthy chance alarms at 268+ (the E2L offset-ramp recal runs had suggested it would). Every detection is a chance alarm; the masking itself is as predicted |
| AE adabn_recal, notask | 3 / 3 / 3 / 3 | 0 / 0 / 0 / 0 | wrong on "missed", for the same reason (chance alarms only) |
| AE guard, notask | 0/138; 0/550; 3; 3 | 0/139; 0/450; 2 (one seed at 919); 3 | 3 of 4 missed calls right; at 0.0002 one seed fires late, at drift 0.18 (< predicted D = 0.28) |
| AE guard, tasks | 0/140; 0/560; 3; 3 | 0/134; 0/370; 1 (two seeds at ~1084); 3 | 3 of 4 missed calls right; delay at 0.0005 shorter than predicted (370 vs 560). Guard accumulates evidence, so its D is not constant |
| AE frozen/recal, tasks | 0 / 33-40 (task-change alarms) | 0 / 33-40 everywhere | confirmed (uninformative) |

## Verdict

1. **E2LF separates one-way from symmetric, as the theory predicted.** On the same indicator,
   one-way detects every slope down to 0.0001 in both conditions. In notask its delay goes from
   43 to 693 cycles, roughly as 1/s: s*(delay - 12) = 0.062, 0.066, 0.058, 0.068. Symmetric
   (memory 100) misses 0.0001 in both conditions and 0.0002 in notask (3/3). In notask it
   catches 0.0005 only at 488 cycles (3.4x one-way). Its miss calls follow delta/h from theory
   (a): in notask, 0.24 and 0.12 missed and 0.60 detected late; with tasks, 0.72 detected late
   and 0.36 missed.
2. **One-way vs frozen OWA.** Frozen OWA detects just as reliably here: this stream has no
   benign dips. At 0.0001 in notask it is faster (532 vs 693). One-way's advantage over frozen
   is the benign-dip robustness of theory (d), which E2LF does not test.
3. **The deep self-updating detectors do not detect the slow friction ramps.** In notask,
   finetune_recal and adabn_recal "detect" most runs on paper. Every one of those alarms falls
   on a cycle where the healthy (slope-0) stream also alarms, and the same goes for AE frozen at
   s <= 0.0002. The "3 missed" prediction was wrong on the metric but right on the mechanism. On
   long streams, "missed" does not measure masking for these detectors (same caveat as
   notes/masking_boundary.md, limit 6).
4. Guard detects 0.0005 (370-450 cycles), mostly misses 0.0002 and misses 0.0001. OWA (any mode
   except symmetric) is 2.5-3x faster at 0.0005. It is the only detector family that reliably
   catches 0.0002-0.0001 within 1200 cycles.
5. **Slowest slope.** s = 0.0001 reaches a drift of only 0.12 training std by the end of the
   stream. One-way, frozen and cusum OWA still detect it clearly (delay 459-702). So it is not
   too slow to show anything, but it is too slow for every AE strategy.
