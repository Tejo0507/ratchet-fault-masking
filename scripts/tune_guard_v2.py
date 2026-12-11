from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

OUT = REPO / "results" / "tuning_guardv2"
CACHE = OUT / "cache"
HORIZON = 212


def e2_jobs():
    import run_e2
    return [(run_e2.set_name(c, s), d, k) for c in run_e2.CONDITIONS for s in run_e2.SLOPES
            for d in ("ae", "iforest") for k in run_e2.SEEDS]


def meadd_jobs():
    return [("mead_f1_healthy", "ae", k) for k in range(5)]


def _signal(strat, stream):
    segs = strat._segments(stream)
    m, hold = strat._signal(stream, segs)
    return m, hold


def cmd_cache(a):
    import torch
    torch.set_num_threads(a.threads)
    from fmask.strategies.guard_v2 import GuardV2Strategy
    from fmask.stream import detector_factory, load_dataset
    import run_e2
    CACHE.mkdir(parents=True, exist_ok=True)
    js = e2_jobs() + meadd_jobs()
    js = js[a.part::a.nparts]
    base, cache, mead = None, {}, None
    for name, det, seed in js:
        out = CACHE / f"{name}__{det}__seed{seed}.npz"
        if out.exists():
            continue
        t0 = time.time()
        if name.startswith("mead"):
            if mead is None:
                import run_e1
                d = run_e1.load("f1")
                keep = [c for c in d.stream if c.meta["time_key"] < 0.80]
                mead = d.with_stream(keep)
                del d
            data = mead
        else:
            if base is None:
                base = load_dataset("voraus")
            if name not in cache:
                cache.clear()
                cond, slope = run_e2.parse_set(name)
                cache[name] = run_e2.make_stream(base, cond, slope)
            data = cache[name]
        st = GuardV2Strategy(detector_factory(det, data))
        st.fit(data.train, data.calib, seed)
        m, hold = _signal(st, data.stream)
        lab = np.array([c.label for c in data.stream])
        np.savez(out, m=m, hold=hold, task=np.array([c.task_id for c in data.stream]), label=lab)
        print(f"cached {out.name} ({time.time() - t0:.0f}s)", flush=True)


GRIDS = {1: dict(lams=[(), (0.5,), (1.0,), (0.25, 0.5, 1.0)], kappas=[(), (0.1,)],
                 c=[100.0, 1000.0], pool=[True, False], bag=["grow", "fixed"]),
         2: dict(lams=[(), (0.1,), (0.25,), (0.5,), (1.0,)], kappas=[(), (0.1,), (0.3,)],
                 c=[100.0, 1e3, 1e4, 1e5, 1e6], pool=[True], bag=["grow", "fixed"])}
GRID = GRIDS[1]


def configs():
    for lams, kappas, c, pool, bag in itertools.product(*GRID.values()):
        if not lams and not kappas:
            continue
        yield dict(lams=lams, kappas=kappas, c=c, pool=pool, bag=bag)


def cmd_sweep(a):
    from fmask.metrics import run_metrics
    from fmask.strategies.guard_v2 import GuardV2Strategy as G
    files = sorted(CACHE.glob("*.npz"))
    data = {}
    for f in files:
        name, det, seed = f.stem.split("__")
        z = np.load(f)
        data[(name, det, int(seed[4:]))] = {k: z[k] for k in z.files}
    pcache = {}
    for key, d in data.items():
        for bag in GRID["bag"]:
            pcache[key, bag] = G.pvalues_from_signal(d["m"], d["hold"], d["task"].tolist(), 20, bag)
    rows = []
    for cfg in configs():
        for key, d in data.items():
            p = pcache[key, cfg["bag"]]
            score, alarm = G.edetect(p, d["task"].tolist(), cfg["lams"], cfg["kappas"], cfg["c"], cfg["pool"])
            r = dict(cfg=str(cfg), name=key[0], det=key[1], seed=key[2])
            if key[0].startswith("mead"):
                mon = ~np.isnan(p)
                r["mead_fa_per_1000"] = 1000 * alarm[mon].sum() / mon.sum()
            else:
                df = pd.DataFrame(dict(order=np.arange(len(p)), label=d["label"], alarm=alarm, score=score))
                mt = run_metrics(df, onset=120)
                r.update(delay=mt["detection_delay"], missed=mt["missed"], fa=mt["false_alarms_per_1000_ref"],
                         auroc=mt["auroc"])
                r["delay_h"] = HORIZON if mt["missed"] == 1 else mt["detection_delay"]
            rows.append(r)
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / f"sweep_round{a.round}_per_run.csv", index=False)
    vo = pr[~pr.name.str.startswith("mead")]
    me = pr[pr.name.str.startswith("mead")]
    s = vo.groupby("cfg").agg(max_fa=("fa", "max"), delay_h=("delay_h", "mean"), missed=("missed", "sum"),
                              auroc=("auroc", "mean"))
    s["mead_fa"] = me.groupby("cfg").mead_fa_per_1000.mean()
    for cond in ("tasks", "notask"):
        s[f"delay_{cond}"] = vo[vo.name.str.startswith(cond + "_")].groupby("cfg").delay_h.mean()
    s["feasible"] = (s.max_fa == 0) & (s.mead_fa <= 3)
    s = s.sort_values(["feasible", "delay_h", "auroc"], ascending=[False, True, False])
    s.to_csv(OUT / f"sweep_round{a.round}.csv")
    pd.set_option("display.width", 250, "display.max_colwidth", 120)
    print(s.round(3).to_string())
    print("\nSELECTED:", s.index[0])


def cmd_guard_ref(a):
    pr = pd.read_csv(REPO / "results" / "metrics" / "E2_ramp_per_run.csv")
    g = pr[pr.strategy == "guard"].copy()
    g["delay_h"] = np.where(g.missed == 1, HORIZON, g.detection_delay)
    print("guard voraus: max FA", g.false_alarms_per_1000_ref.max(), "delay_h", round(g.delay_h.mean(), 2),
          "tasks", round(g[g.condition == "tasks"].delay_h.mean(), 2),
          "notask", round(g[g.condition == "notask"].delay_h.mean(), 2), "auroc", round(g.auroc.mean(), 3))
    lab = pd.read_csv(REPO / "results" / "csv" / "E1f1_mid" / "labels.csv")
    keep = set(lab.cycle_id[lab.time_key < 0.80])
    for k in range(5):
        r = pd.read_csv(REPO / "results" / "csv" / "E1f1_mid" / f"core__ae__guard__seed{k}.csv")
        r = r[r.cycle_id.isin(keep)]
        print(f"guard ME-AD f1 healthy seed{k}: {1000 * r.alarm.sum() / len(r):.2f} alarms/1000 cycles")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["cache", "sweep", "guard_ref"])
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--nparts", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--round", type=int, default=1, choices=sorted(GRIDS))
    a = p.parse_args()
    global GRID
    GRID = GRIDS[a.round]
    dict(cache=cmd_cache, sweep=cmd_sweep, guard_ref=cmd_guard_ref)[a.stage](a)


if __name__ == "__main__":
    main()
