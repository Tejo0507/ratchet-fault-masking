# Status of the voraus-AD smoke tests (code checks), stopped 11 Dec 2026, 21:10

These were code checks on voraus-AD with an injected slow drift, not paper results. They were stopped to free the GPU for the main ME-AD runs (E1). The code of every method is finished and merged. The partial CSVs are saved in `smoke_results_partial_2026-12-11.zip` (shared drive; unzip into `results/csv/`).

| Method | Finished | Not finished | How to resume |
|---|---|---|---|
| W1-ACAS | slope 0.005: `w1acas` and `w1acas_static`, seeds 0-4 | slope 0.001 | `python methods/w1acas/run_w1acas.py --dataset voraus --experiment smoke_voraus/slope0.001 --ramp-slope 0.001 --seeds 0` |
| CANDI | slope 0.001: `candi` seeds 0-3 | `candi` seed 4, `candi_static`, slope 0.005 | `python methods/candi/run_candi.py --dataset voraus --experiment smoke_voraus_candi/slope0.001 --ramp-slope 0.001 --seeds 0 1 2 3 4 --skip-existing` (then the same with 0.005) |
| MOMENT | slope 0.001: both detectors, all 3 strategies, seeds 0-4 | slope 0.005 | `python methods/moment/run_moment.py --dataset voraus --experiment smoke_voraus_moment/slope0.005 --ramp-slope 0.005 --seeds 0` |
| M2N2 | slopes 0.001 and 0.005, seed 0 (complete for a smoke test) | nothing | none |
| MVT-Flow | running at the time of writing | | see `methods/mvtflow/README.md` |

A smoke test needs only seed 0. It is enough to confirm the code works; the real runs are on ME-AD (E1), see `notes/e1_protocol.md`.

After a run, compute metrics with `python scripts/compute_metrics.py --experiment <experiment folder>` (create `results/metrics/<parent folder>/` first if the experiment name is nested).
