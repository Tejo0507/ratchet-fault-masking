# Core library sanity check (code check only, not a result)

Run: `python scripts/sanity_core.py` (seed 0, AE, GPU), 11 Dec 2026.
Data: voraus-AD normal variant PRE_A, split by sample index: train 474, calib 142, stream 332 cycles.
36 channels (target pos/vel/acc, motor_torque, motor_iq, torque_sensor_a for 6 axes).
The ramp goes on the 18 torque/current channels (`inject_ramp`), with onset at stream cycle 100, so there are 232 ramp cycles.
The slope is in training-std units per cycle.
"Task changes every 40" means `simulate_task_changes`: 3 tasks cycled in segments of 40, with offset_std 0.5 and speed ±10 %.
Threshold: 99th percentile of the calibration scores. The guard uses its own CUSUM+MK rule (h = 10).
CSVs: `results/csv/sanity_core_seg{0,40}_slope*/`.

Delay = cycles from onset to the first alarm after onset.
Caution: in the slope-0 run, frozen, finetune and adabn each also raise 1 alarm after onset.
So a single alarm (for example "delay 8" for finetune/adabn at slopes ≤ 0.002) cannot be told apart from noise; there, compare the alarm counts.

| task changes | slope | strategy | FA before onset (of 100) | alarms after onset (of 232) | delay |
|---|---|---|---|---|---|
| none | 0 | frozen / finetune / adabn / guard / guard_gap | 0 / 1 / 1 / 0 / 0 | 1 / 1 / 1 / 0 / 0 | - |
| none | 0.0005 | frozen / finetune / adabn / guard / guard_gap | 0 / 1 / 1 / 0 / 0 | 2 / 1 / 1 / 1 / 0 | 203 / (8) / (8) / 165 / missed |
| none | 0.001 | frozen / finetune / adabn / guard / guard_gap | 0 / 1 / 1 / 0 / 0 | 61 / 1 / 1 / 3 / 0 | 149 / (8) / (8) / 95 / missed |
| none | 0.002 | frozen / finetune / adabn / guard / guard_gap | 0 / 1 / 1 / 0 / 0 | 143 / 8 / 1 / 9 / 0 | 67 / (8) / (8) / 48 / missed |
| none | 0.005 | frozen / finetune / adabn / guard / guard_gap | 0 / 1 / 1 / 0 / 0 | 198 / 193 / 41 / 11 / 0 | 8 / 8 / 8 / 27 / missed |
| every 40 | 0 | frozen / finetune / adabn / guard / guard_gap | 60 / 60 / 60 / 0 / 0 | 152 / 232 / 226 / 0 / 1 | - |
| every 40 | 0.0005 | frozen / finetune / adabn / guard / guard_gap | 60 / 60 / 60 / 0 / 0 | 152 / 232 / 226 / 1 / 1 | 0 / 0 / 0 / 164 / 165 |
| every 40 | 0.001 | frozen / finetune / adabn / guard / guard_gap | 60 / 60 / 60 / 0 / 0 | 168 / 232 / 229 / 3 / 2 | 0 / 0 / 0 / 107 / 94 |
| every 40 | 0.002 | frozen / finetune / adabn / guard / guard_gap | 60 / 60 / 60 / 0 / 0 | 192 / 232 / 232 / 8 / 2 | 0 / 0 / 0 / 49 / 41 |
| every 40 | 0.005 | frozen / finetune / adabn / guard / guard_gap | 60 / 60 / 60 / 0 / 0 | 217 / 232 / 232 / 9 / 8 | 0 / 0 / 0 / 28 / 42 |

What these checks show about the code (only):
* The pipeline runs end to end and writes docs/data_format.md CSVs. Frozen, finetune and adabn behave as expected on a pure ramp with no task changes: at slopes ≤ 0.002, finetune and adabn raise no more alarms than in the healthy run, while frozen keeps alarming.
* The guard (snapshot signal) raised no false alarms in any of the 10 runs before onset, and none in the two healthy runs (0 alarms after onset). It ignored the simulated task steps and alarmed on every ramp.
* The literal R−U gap variant (guard_gap) never alarms without task changes, as expected from its design (U updates only at task changes). This is why the default guard monitors per-task frozen snapshots; see the `strategies/guard.py` docstring.
* The simulated task changes (time-warp + offsets) are NOT absorbed by AdaBN or by fine-tuning (60/60 false alarms in foreign-task cycles before onset). Their fixed calibration threshold also stays inapplicable. So with these task settings, the "after onset" counts of the baselines mean nothing.

This is one seed, one dataset and synthetic drift. No claim about masking in general follows from it.
