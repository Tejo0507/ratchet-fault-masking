from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fmask.stream import load_dataset, prepare, run_one


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["voraus", "nist", "me_ad"])
    p.add_argument("--dataset-kwargs", default="{}", help="JSON dict for the loader")
    p.add_argument("--experiment", required=True)
    p.add_argument("--detectors", nargs="+", default=["ae"])
    p.add_argument("--strategies", nargs="+", default=["frozen"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--method", default="core")
    p.add_argument("--ramp-slope", type=float, default=0.0)
    p.add_argument("--ramp-onset", type=int, default=0)
    p.add_argument("--task-segment", type=int, default=0, help="simulate task changes every N cycles (0=off)")
    p.add_argument("--n-tasks", type=int, default=3)
    p.add_argument("--det-kwargs", default="{}")
    p.add_argument("--strat-kwargs", default="{}")
    p.add_argument("--out-root", default=None)
    a = p.parse_args(argv)

    data = load_dataset(a.dataset, **json.loads(a.dataset_kwargs))
    data = prepare(data, a.ramp_slope, a.ramp_onset, task_segment=a.task_segment, n_tasks=a.n_tasks)
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"C={len(data.channel_names)}", flush=True)
    for det in a.detectors:
        for st in a.strategies:
            for seed in a.seeds:
                try:
                    _, path, _, sec = run_one(data, det, st, seed, a.experiment, a.method, a.out_root,
                                              json.loads(a.det_kwargs), json.loads(a.strat_kwargs))
                    print(f"  {det}/{st}/seed{seed}: {sec:.0f}s -> {path.name}", flush=True)
                except NotImplementedError as e:
                    print(f"  {det}/{st}/seed{seed}: SKIPPED ({e})", flush=True)


if __name__ == "__main__":
    main()
