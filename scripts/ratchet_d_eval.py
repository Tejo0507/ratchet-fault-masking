from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MET = REPO / "results" / "metrics"
sys.path.insert(0, str(REPO / "scripts"))
from e4t_eval import evaluate as kuka_eval
from meadf1_phys_eval import evaluate as meadf1_eval
from ratchet_s_eval import cell, runs

D = "oneway_db"


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    e = pd.read_csv(MET / "E6S_e1f1_per_run.csv")
    e["missed"] = 1 - e.detected
    g = e.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"), missed=("missed", "sum"),
                                              delay=("delay", "median")).unstack("system")
    cols = ["oneway", "oneway_slow", D, "frozen", "own_threshold"]
    print("ME-AD scores")
    print(g[[(c, m) for c in ("fa", "missed", "delay") for m in cols]].round(2).to_string())
    p1 = (g.fa[D] <= 1.5 * g.fa.frozen)
    print(f"P1: FA <= 1.5x frozen for {int(p1.sum())}/9 (>= 7), missed {int(g.missed[D].sum())} -> "
          f"{ok(p1.sum() >= 7 and g.missed[D].sum() == 0)}")
    p2 = g.fa[D] < g.fa.oneway
    print(f"P2: FA < RATCHET for {int(p2.sum())}/9 (>= 8) -> {ok(p2.sum() >= 8)}")

    k = pd.read_csv(MET / "E6S_kuka_per_run.csv")
    k["det"] = (k.leak_alarms > 0).astype(int)
    kg = k.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"), det=("det", "sum"),
                                               delay_h=("delay_h", "mean")).unstack("system")
    print("\nKUKA scores")
    print(kg[[(c, m) for c in ("fa", "det", "delay_h") for m in cols]].round(2).to_string())
    ph = kuka_eval("E4_kuka_owa")
    ph["det"] = (ph.leak_alarms > 0).astype(int)
    pg = ph.groupby("mode").agg(fa=("fa_per_1000", "mean"), det=("det", "sum"), delay_h=("delay_h", "mean"))
    print("\nKUKA physics")
    print(pg.round(2).to_string())
    p3 = all(kg.det[D][d] == 5 and kg.fa[D][d] <= kg.fa.oneway[d] for d in kg.index) and \
        pg.det[D] == 5 and pg.fa[D] <= pg.fa["oneway"]
    print(f"P3 -> {ok(p3)}")

    r2 = cell(runs("E2LF_ramp"))
    d, o = r2.xs(D, level="mode"), r2.xs("oneway", level="mode")
    print("\nRamps")
    print(r2.unstack("mode")[[(c, m) for c in ("detected", "median_delay") for m in ("oneway", D, "frozen")]].to_string())
    z = runs("E2LFZ_owa")
    clean = int((z[z["mode"] == D].alarms == 0).sum())
    p4 = d.detected.sum() == 80 and d.runs_with_pre_alarm.sum() <= 4 and clean >= 18 and \
        bool((d.median_delay <= 1.25 * o.median_delay).all())
    print(f"P4: {int(d.detected.sum())}/80, pre-onset runs {int(d.runs_with_pre_alarm.sum())}, slope-0 clean "
          f"{clean}/20, max delay ratio {float((d.median_delay / o.median_delay).max()):.2f} -> {ok(p4)}")

    e7 = pd.concat([runs("E7_dip1").assign(dip=1), runs("E7_dip2").assign(dip=2)])
    c7 = e7.groupby(["dip", "cond", "slope", "mode"]).agg(
        detected=("detected", "sum"), median_delay=("delay", "median"),
        pre=("pre_alarms", lambda v: int((v > 0).sum()))).unstack("mode")
    print("\nE7 dip then wear")
    print(c7.to_string())
    nt = c7.xs("notask", level="cond")
    p5 = bool(((nt.detected[D] == 10) & (nt.median_delay[D] < nt.median_delay.frozen)).all())
    print(f"P5 (no-task cells) -> {ok(p5)}")
    rc = runs("E7_dip2_recover", recover_at=600)
    print("\nE7c harmless return: runs with an alarm after / before the return")
    print(rc.groupby(["cond", "mode"]).agg(after=("alarms_after_return", lambda v: int((v > 0).sum())),
                                           before=("alarms_before_return", lambda v: int((v > 0).sum())))
          .unstack("mode").to_string())

    m = meadf1_eval("E1f1_owa_repro")
    mg = m.groupby("mode").agg(fa=("fa_per_1000", "mean"), missed=("detected", lambda v: int((v == 0).sum())),
                               delay=("delay", "median"))
    print("\nME-AD friction indicators")
    print(mg.round(3).to_string())
    print(f"P6 -> {ok(mg.fa[D] < mg.fa['oneway'] and mg.missed[D] == 0)}")


if __name__ == "__main__":
    main()
