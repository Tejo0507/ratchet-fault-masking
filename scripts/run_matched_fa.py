from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from fmask.oneway import monitor_for
from run_score_owa import CSV, SEEDS, SOURCES, calib_mask

MET = REPO / "results" / "metrics"
GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
MODES = ["oneway", "frozen"]


def _eval_ctx(group):
    if group == "E1f1":
        lab = pd.read_csv(CSV / "E1f1_mid" / "labels.csv")
        l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
        return dict(l0=l0, l1=l1, first1=int(np.flatnonzero(l1)[0]))
    lab = pd.read_csv(CSV / "E4_kuka" / "labels.csv")
    cal = calib_mask(lab.task_id.to_numpy())
    leak = (lab.phase == "leak").to_numpy()
    t_leak = lab.loc[leak, "time_key"].min()
    return dict(healthy=(lab.phase == "healthy").to_numpy() & ~cal, after=(lab.time_key >= t_leak).to_numpy(),
                tk=lab.time_key.to_numpy(), t_leak=t_leak)


def job(args):
    group, src, mode, seed = args
    exp, pat, det = SOURCES[group][src]
    x = pd.read_csv(CSV / exp / pat.format(seed=0 if det else seed))
    s = x.score.to_numpy(float)
    v = np.log(s) if np.all(s > 0) else s
    task = x.task_id.to_numpy()
    cal = calib_mask(task)
    tags = mode.split("_")[1:] if mode.startswith("ratchet2_") else []
    floored = "floor2" in tags
    rearm_all = "ra" in tags
    mon = monitor_for("ratchet2" if tags and set(tags) <= {"floor2", "ra", "fz3"} else mode, seed)
    if "fz3" in tags:
        mon.r2_floor_z = 3.0
    if floored:
        mon.r2_floor = 2.0
    if rearm_all:
        mon.r2_rearm = "all"
    mon.fit(v[cal, None], task[cal], horizon=int((~cal).sum()), task_stream=task[~cal])
    h0 = mon.threshold
    hc0 = None if mon.h_ch is None else mon.h_ch.copy()
    E = _eval_ctx(group)
    rows = []
    for c in GRID:
        mon.threshold = c * h0
        if hc0 is not None:
            mon.h_ch = c * hc0
        al = np.zeros(len(v), bool)
        al[~cal] = mon.run(v[~cal, None], task[~cal])[1].astype(bool)
        r = dict(group=group, detector=src, mode=mode, seed=seed, c=c, h0=h0)
        if group == "E1f1":
            hit = np.flatnonzero(al & E["l1"])
            r.update(fa=1000 * al[E["l0"]].mean(), detected=int(len(hit) > 0),
                     delay=float(hit[0] - E["first1"]) if len(hit) else np.nan)
        else:
            post = np.flatnonzero(al & E["after"])
            r.update(fa=1000 * al[E["healthy"]].mean(), detected=int(len(post) > 0),
                     delay=float(E["tk"][post[0]] - E["t_leak"]) if len(post) else np.nan)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--out", default="E11_sweep.csv")
    a = ap.parse_args()
    jobs = [(g, src, m, s) for g in SOURCES for src in SOURCES[g] for m in a.modes for s in SEEDS]
    jobs.sort(key=lambda j: j[0] != "E1f1")
    out = []
    with Pool(a.procs) as p:
        for rows in p.imap_unordered(job, jobs):
            out += rows
    df = pd.DataFrame(out).sort_values(["group", "detector", "mode", "seed", "c"])
    df.to_csv(MET / a.out, index=False)
    print(f"wrote {len(df)} rows")


if __name__ == "__main__":
    main()
