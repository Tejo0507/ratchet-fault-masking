from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "src"))

from fmask.data.common import fit_scaler, labels_frame, to_tensor_array
from fmask.stream import CSV_COLUMNS, load_dataset, prepare

L_MOMENT = 512
DETECTORS = {"moment": 1, "moment_norevin": 0}
STRATEGIES = ["frozen", "finetune_head", "finetune_online"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="voraus | nist | me_ad (any name fmask.stream.load_dataset knows)")
    p.add_argument("--dataset-kwargs", default="{}")
    p.add_argument("--experiment", required=True)
    p.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    p.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--ramp-slope", type=float, default=0.0)
    p.add_argument("--ramp-onset", type=int, default=0)
    p.add_argument("--task-segment", type=int, default=0)
    p.add_argument("--n-tasks", type=int, default=3)
    p.add_argument("--channels", default="all", help="'all', 'effort' (torque/current only) or comma-separated indices")
    p.add_argument("--model", default="AutonLab/MOMENT-1-small")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--worker-args", default="", help="extra args for moment_worker.py, e.g. '--agg max --ft-epochs 5'")
    p.add_argument("--out-root", default=None)
    p.add_argument("--python-moment", default=str(ROOT / ".venv-moment" / "Scripts" / "python.exe"))
    a = p.parse_args(argv)

    data = load_dataset(a.dataset, **json.loads(a.dataset_kwargs))
    data = prepare(data, a.ramp_slope, a.ramp_onset, task_segment=a.task_segment, n_tasks=a.n_tasks)
    if a.channels == "all":
        ch = list(range(len(data.channel_names)))
    elif a.channels == "effort":
        ch = data.effort_idx
    else:
        ch = [int(c) for c in a.channels.split(",")]
    scaler = fit_scaler(data.train)
    arr = {k: to_tensor_array(getattr(data, k), scaler, L_MOMENT)[:, ch]
           for k in ("train", "calib", "stream")}
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"C={len(ch)} L={L_MOMENT}", flush=True)

    out_dir = Path(a.out_root or REPO / "results" / "csv") / a.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_frame(data.stream).to_csv(out_dir / "labels.csv", index=False)
    ids = np.array([c.cycle_id for c in data.stream])
    tasks = np.array([c.task_id for c in data.stream])

    env = dict(os.environ)
    env.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
    if (Path(env["HF_HOME"]) / "hub" / ("models--" + a.model.replace("/", "--"))).exists():
        env["HF_HUB_OFFLINE"] = "1"
    tmp = ROOT / ".cache" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    perf = []
    with tempfile.TemporaryDirectory(dir=tmp) as td:
        fin = Path(td) / "in.npz"
        np.savez(fin, **arr)
        for det, revin in zip(a.detectors, [DETECTORS[d] for d in a.detectors]):
            fout = Path(td) / f"{det}.npz"
            cmd = [a.python_moment, str(HERE / "moment_worker.py"), "--in", str(fin), "--out", str(fout),
                   "--model", a.model, "--revin", str(revin), "--strategies", *a.strategies,
                   "--seeds", *map(str, a.seeds), *a.worker_args.split()]
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True, env=env)
            print(f"{det}: worker total {time.perf_counter() - t0:.0f}s", flush=True)
            with np.load(fout) as z:
                r = {k: z[k] for k in z.files}
            for st in a.strategies:
                for s in a.seeds:
                    k = f"{st}__seed{s}"
                    cal, sc = r[f"{k}__calib"], r[f"{k}__stream"]
                    thr = float(np.percentile(cal, 100 * (1 - a.alpha)))
                    df = pd.DataFrame({"method": "moment", "detector": det, "strategy": st, "seed": s,
                                       "cycle_id": ids, "task_id": tasks, "score": sc,
                                       "alarm": (sc > thr).astype(int)})[CSV_COLUMNS]
                    df.to_csv(out_dir / f"moment__{det}__{st}__seed{s}.csv", index=False)
                    perf.append({"detector": det, "strategy": st, "seed": s,
                                 "sec_per_1000_cycles": float(r[f"{k}__sec"]) / len(sc) * 1000,
                                 "peak_gpu_mb": float(r[f"{k}__peak_mb"]), "threshold": thr})
    pf = pd.DataFrame(perf)
    pf.to_csv(out_dir / "moment_perf.txt", index=False)
    print(pf.groupby(["detector", "strategy"])[["sec_per_1000_cycles", "peak_gpu_mb"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
