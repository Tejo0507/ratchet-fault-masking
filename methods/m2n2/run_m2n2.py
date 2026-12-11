from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from fmask.data.common import labels_frame
from fmask.stream import CSV_COLUMNS, load_dataset, prepare
from m2n2_cycle import STRATEGIES, M2N2Config, run_m2n2

DETECTOR = "mlp"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="name for fmask.stream.load_dataset (voraus, nist, me_ad)")
    ap.add_argument("--dataset-kwargs", default="{}", help="JSON dict passed to fmask.stream.load_dataset, e.g. {\"labels\":\"dataset_mid\",\"n_stream_healthy\":25}")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--ramp-slope", type=float, default=0.0)
    ap.add_argument("--ramp-onset", type=int, default=0)
    ap.add_argument("--task-segment", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--out-root", default=str(REPO / "results" / "csv"))
    for k, v in M2N2Config().__dict__.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args(argv)
    cfg = M2N2Config(**{k: getattr(a, k) for k in M2N2Config().__dict__})

    data = prepare(load_dataset(a.dataset, **json.loads(a.dataset_kwargs)), a.ramp_slope, a.ramp_onset,
                   task_segment=a.task_segment, n_tasks=a.n_tasks)
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"channels {len(data.channel_names)} device {cfg.device}", flush=True)
    d = Path(a.out_root) / a.experiment
    d.mkdir(parents=True, exist_ok=True)
    labels_frame(data.stream).to_csv(d / "labels.csv", index=False)
    for strat in a.strategies:
        for seed in a.seeds:
            t0 = time.time()
            s, al, info = run_m2n2(data.train, data.calib, data.stream, cfg, seed, strat)
            pd.DataFrame({"method": "m2n2", "detector": DETECTOR, "strategy": strat, "seed": seed,
                          "cycle_id": [c.cycle_id for c in data.stream],
                          "task_id": [c.task_id for c in data.stream],
                          "score": s, "alarm": al}, columns=CSV_COLUMNS
                         ).to_csv(d / f"m2n2__{DETECTOR}__{strat}__seed{seed}.csv", index=False)
            info = {k: round(v, 5) for k, v in info.items()}
            print(f"{strat} seed{seed}: alarms {int(al.sum())}/{len(al)} {json.dumps(info)} "
                  f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
