# E19 protocol: does RATCHET-2X say which joint is wearing, and whether the wear is local?

Fixed on 15 Dec 2026 at about 00:05, before any E19 run.

## Why

RATCHET-2X monitors 2J columns: each joint's signal z_j and its peer contrast d_j. At an alarm, the column with the largest threshold-normalised statistic is a natural attribution:

- **which joint:** the column index mod J;
- **what kind of wear:** a peer column suggests wear on that joint alone, a raw column suggests wear on the whole robot.

A detector that localises the fault is more useful to a robot operator than one that only flags it. The attribution is recorded at every alarm as `alarm_col` (input column index). Scores and alarms are unchanged, and E19 asserts that its alarms equal E16's.

## Runs (RATCHET-2X = `--modes ratchet2 --augment`, settings as in E16)

- **Voraus, 10 streams:**
  - E12_local_j1-j6 (wear on one joint) → `E19_local_j{j}`.
  - E2LFR no-task and tasks ramps (wear on all joints) → `E19_LFR`.
- **ME-AD f1 and f2 physics** → `E19_meadf1`, `E19_meadf2`. The real fault is in the joint-3 gearbox, so the target is column 2 (z_3) or 8 (d_3).

## Hypotheses (first alarm after onset; J = 6, so chance is 1/6)

- **L1 (which joint, local wear).** The attributed joint equals the worn joint in ≥ 45/60 runs.
- **L2 (local signature).** In local-wear runs, the attributed column is a peer column in ≥ 40/60.
- **L3 (global signature).** In global ramps (all 80 runs), the attributed column is a raw column in ≥ 56/80.
- **L4 (real fault).** On ME-AD f1 and f2 separately, the first final-phase alarm is attributed to joint 3 in ≥ 4/5 seeds.

## Use in the paper

- Localisation is claimed if L1 and L4 hold.
- The local/global label is claimed only if L2 and L3 also hold.
- Every result is reported.
