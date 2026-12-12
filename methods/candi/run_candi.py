from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from fmask.data.common import labels_frame
from fmask.stream import CSV_COLUMNS, load_dataset, prepare
from candi_cycle import CANDIConfig, run_candi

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
    ap.add_argument("--strategies", nargs="+", default=["candi", "candi_static"])
    ap.add_argument("--per-task", action="store_true", help="separate scaler/backbone/SANA/references per task_id")
    ap.add_argument("--out-root", default=str(REPO / "results" / "csv"))
    ap.add_argument("--skip-existing", action="store_true", help="do not redo runs whose CSV exists")
    for k, v in CANDIConfig().__dict__.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args(argv)
    cfg = CANDIConfig(**{k: getattr(a, k) for k in CANDIConfig().__dict__})

    data = prepare(load_dataset(a.dataset, **json.loads(a.dataset_kwargs)), a.ramp_slope, a.ramp_onset,
                   task_segment=a.task_segment, n_tasks=a.n_tasks)
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"channels {len(data.channel_names)} device {cfg.device}")
    d = Path(a.out_root) / a.experiment
    d.mkdir(parents=True, exist_ok=True)
    labels_frame(data.stream).to_csv(d / "labels.csv", index=False)
    for strat in a.strategies:
        for seed in a.seeds:
            path = d / f"candi__{DETECTOR}__{strat}__seed{seed}.csv"
            if a.skip_existing and path.exists():
                continue
            for attempt in range(4):
                try:
                    s, al, info = run_candi(data.train, data.calib, data.stream, cfg, seed,
                                            adapt=(strat == "candi"), per_task=a.per_task)
                    break
                except (torch.OutOfMemoryError, RuntimeError) as e:
                    if attempt == 3 or "CUDA" not in str(e) and "out of memory" not in str(e):
                        raise
                    print(f"{strat} seed{seed}: CUDA error ({str(e)[:60]}), retry {attempt + 1}", flush=True)
                    torch.cuda.empty_cache(); time.sleep(60)
            pd.DataFrame({"method": "candi", "detector": DETECTOR, "strategy": strat, "seed": seed,
                          "cycle_id": [c.cycle_id for c in data.stream],
                          "task_id": [c.task_id for c in data.stream],
                          "score": s, "alarm": al}, columns=CSV_COLUMNS
                         ).to_csv(path, index=False)
            rnd = lambda v: round(v, 4) if isinstance(v, float) else (
                {k: rnd(x) for k, x in v.items()} if isinstance(v, dict) else v)
            print(f"{strat} seed{seed}: alarms {int(al.sum())}/{len(al)} {json.dumps(rnd(info))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
