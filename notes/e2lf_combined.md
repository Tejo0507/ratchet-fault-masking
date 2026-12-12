# E2LF: deep strategies alone vs combined with the one-way monitor

10 seeds per cell. Detection = any post-onset alarm; delay = median first post-onset alarm (cycles); FA per 1000 pre-onset cycles. CI = Wilson 95%.

## Condition: notask

| system | FA/1000 | s=0.0001: det (CI), delay | s=0.0002: det (CI), delay | s=0.0005: det (CI), delay | s=0.002: det (CI), delay |
|---|---|---|---|---|---|
| ae__adabn_recal | 12.1 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 |
| ae__adabn_recal+oneway | 12.1 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 44 |
| ae__finetune_recal | 11.5 | 10/10 (0.72-1.00), 268 | 9/10 (0.60-0.98), 268 | 9/10 (0.60-0.98), 268 | 0/10 (-0.00-0.28), nan |
| ae__finetune_recal+oneway | 11.5 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 44 |
| ae__frozen | 11.7 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 146 |
| ae__frozen+oneway | 11.7 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 268 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 44 |
| ae__guard | 0.0 | 0/10 (-0.00-0.28), nan | 3/10 (0.11-0.60), 919 | 10/10 (0.72-1.00), 452 | 10/10 (0.72-1.00), 138 |
| ae__guard+oneway | 0.0 | 10/10 (0.72-1.00), 659 | 10/10 (0.72-1.00), 284 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 44 |
| phys__cusum | 0.0 | 10/10 (0.72-1.00), 447 | 10/10 (0.72-1.00), 260 | 10/10 (0.72-1.00), 130 | 10/10 (0.72-1.00), 46 |
| phys__frozen | 0.0 | 10/10 (0.72-1.00), 532 | 10/10 (0.72-1.00), 337 | 10/10 (0.72-1.00), 139 | 10/10 (0.72-1.00), 42 |
| phys__oneway | 0.0 | 10/10 (0.72-1.00), 659 | 10/10 (0.72-1.00), 284 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 44 |
| phys__symmetric | 0.0 | 0/10 (-0.00-0.28), nan | 0/10 (-0.00-0.28), nan | 10/10 (0.72-1.00), 488 | 10/10 (0.72-1.00), 38 |

## Condition: tasks

| system | FA/1000 | s=0.0001: det (CI), delay | s=0.0002: det (CI), delay | s=0.0005: det (CI), delay | s=0.002: det (CI), delay |
|---|---|---|---|---|---|
| ae__adabn_recal | 333.3 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 |
| ae__adabn_recal+oneway | 333.3 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 |
| ae__finetune_recal | 666.7 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 19 |
| ae__finetune_recal+oneway | 666.7 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 19 |
| ae__frozen | 666.7 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 |
| ae__frozen+oneway | 666.7 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 | 10/10 (0.72-1.00), 40 |
| ae__guard | 0.0 | 0/10 (-0.00-0.28), nan | 9/10 (0.60-0.98), 1086 | 10/10 (0.72-1.00), 370 | 10/10 (0.72-1.00), 134 |
| ae__guard+oneway | 0.0 | 10/10 (0.72-1.00), 652 | 10/10 (0.72-1.00), 277 | 10/10 (0.72-1.00), 144 | 10/10 (0.72-1.00), 55 |
| phys__cusum | 0.0 | 10/10 (0.72-1.00), 672 | 10/10 (0.72-1.00), 479 | 10/10 (0.72-1.00), 298 | 10/10 (0.72-1.00), 116 |
| phys__frozen | 0.0 | 10/10 (0.72-1.00), 660 | 10/10 (0.72-1.00), 284 | 10/10 (0.72-1.00), 158 | 10/10 (0.72-1.00), 53 |
| phys__oneway | 0.0 | 10/10 (0.72-1.00), 652 | 10/10 (0.72-1.00), 277 | 10/10 (0.72-1.00), 144 | 10/10 (0.72-1.00), 55 |
| phys__symmetric | 0.0 | 0/10 (-0.00-0.28), nan | 10/10 (0.72-1.00), 488 | 10/10 (0.72-1.00), 145 | 10/10 (0.72-1.00), 46 |

## Paired sign test: combined vs alone (all slopes and conditions pooled)

| deep strategy | runs | combined-only detections | alone-only | p (one-sided) | FA alone | FA combined |
|---|---|---|---|---|---|---|
| ae__frozen | 80 | 0 | 0 | 1 | 339.2 | 339.2 |
| ae__finetune_recal | 80 | 12 | 0 | 0.00024 | 339.1 | 339.1 |
| ae__adabn_recal | 80 | 0 | 0 | 1 | 172.7 | 172.7 |
| ae__guard | 80 | 28 | 0 | 3.7e-09 | 0.0 | 0.0 |

## Reading guide

- Only systems with FA = 0 have meaningful detection counts. The AE frozen and recal strategies alarm by chance (FA 12-667 per 1000), so their 'detections' sit at the same cycle (268, or 40 under task changes) whatever the slope; their masking is shown by the masking score in e2lf_results.md, not here.
- Headline: guard + one-way keeps zero false alarms and turns every guard miss into a detection (sign test above). One-way alone catches every slope; the symmetric reference on the same indicator misses the slowest ramps, as the masking bound predicts.
- Frozen on the same indicator is as reliable here because this stream has no benign dips; the one-way advantage over frozen is tested on ME-AD and KUKA.
