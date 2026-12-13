from __future__ import annotations

import argparse
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.oneway import monitor_for

CSV = REPO / "results" / "csv"
MODES = ["oneway", "oneway_slow", "oneway_db", "frozen", "symmetric", "cusum", "coxstuart_w200"]
N_CAL = 25
SEEDS = [0, 1, 2, 3, 4]

SOURCES = {
    "E1f1": {
        "ae": ("E1f1_baselines", "baseline__ae__frozen__seed{seed}.csv", False),
        "vae": ("E1f1_baselines", "baseline__vae__frozen__seed{seed}.csv", False),
        "iforest": ("E1f1_baselines", "baseline__iforest__frozen__seed{seed}.csv", False),
        "mvtflow": ("E1f1_mvtflow", "mvtflow__mvtflow__frozen__seed{seed}.csv", False),
        "m2n2": ("E1f1_m2n2", "m2n2__mlp__frozen__seed{seed}.csv", False),
        "candi": ("E1f1_candi", "candi__mlp__candi_static__seed{seed}.csv", False),
        "w1acas": ("E1f1_w1acas", "w1acas__ttm__w1acas_static__seed{seed}.csv", True),
        "moment": ("E1f1_moment", "moment__moment__frozen__seed{seed}.csv", True),
        "moment_norevin": ("E1f1_moment", "moment__moment_norevin__frozen__seed{seed}.csv", True),
    },
    "E4": {
        "ae": ("E4_kuka", "core__ae__frozen__seed{seed}.csv", False),
        "iforest": ("E4_kuka", "core__iforest__frozen__seed{seed}.csv", False),
    },
}


LABELS = {"E1f1": "E1f1_mid", "E4": "E4_kuka"}


def calib_mask(task: np.ndarray, n_cal: int = N_CAL) -> np.ndarray:
    m = np.zeros(len(task), bool)
    seen: dict = {}
    for i, t in enumerate(task):
        if seen.get(t, 0) < n_cal:
            m[i] = True
            seen[t] = seen.get(t, 0) + 1
    return m


def job(args):
    group, src, mode, seed = args
    exp, pat, det = SOURCES[group][src]
    x = pd.read_csv(CSV / exp / pat.format(seed=0 if det else seed))
    s = x.score.to_numpy(float)
    log = bool(np.all(s > 0))
    v = np.log(s) if log else s
    task = x.task_id.to_numpy()
    cal = calib_mask(task)
    mon = monitor_for(mode, seed).fit(v[cal, None], task[cal], horizon=int((~cal).sum()), task_stream=task[~cal])
    sc, al = np.zeros(len(v)), np.zeros(len(v), int)
    sc[~cal], al[~cal] = mon.run(v[~cal, None], task[~cal])
    out = CSV / f"{group}_scoreowa"
    pd.DataFrame({"method": "sowa", "detector": src, "strategy": mode, "seed": seed, "cycle_id": x.cycle_id,
                  "task_id": task, "score": sc, "alarm": al}
                 ).to_csv(out / f"sowa__{src}__{mode}__seed{seed}.csv", index=False)
    return f"{group} {src} {mode} seed{seed}: log={log} thr {mon.threshold:.2f} db {mon.db_delta:.3f} alarms {al.sum()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", nargs="+", default=list(SOURCES))
    ap.add_argument("--modes", nargs="+", default=MODES)
    a = ap.parse_args()
    jobs = []
    for g in a.only:
        out = CSV / f"{g}_scoreowa"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(CSV / LABELS[g] / "labels.csv", out / "labels.csv")
        jobs += [(g, src, m, s) for src in SOURCES[g] for m in a.modes for s in SEEDS]
    jobs.sort(key=lambda j: (j[0] != "E1f1", j[2] != "coxstuart_w200"))
    with Pool(a.procs) as p:
        for msg in p.imap_unordered(job, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
