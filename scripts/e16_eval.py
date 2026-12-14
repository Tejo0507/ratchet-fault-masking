from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import phys
from e14_eval import collect, inf, ok

X, V2, P = "ratchet2_aug", "ratchet2", "ratchet2_peer"


def med(r, m):
    return float(np.median(inf(r[r["mode"] == m].delay)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 230)
    ramps, zero, dip, bump = (collect(x) for x in ("E2LFR", "E2LFRZ", "E7R_dip2", "E8_bump6"))
    loc = pd.concat([collect(f"E12_local_j{j}").assign(joint=j) for j in range(1, 7)])
    ret = collect("E12_return", recover_at=600)
    f1 = pd.concat([phys("E1f1_owa_repro", "E1f1_mid"), phys("E12_meadf1_peer", "E1f1_mid")])
    f2 = pd.concat([phys("E13_meadf2_owa", "E1f2_mid"), phys("E13_meadf2_peer", "E1f2_mid")])
    modes = [X, V2, P, "oneway", "frozen"]

    def tab(r, name):
        r = r[r["mode"].isin(modes)]
        print(f"\n{name}")
        print(r.groupby("mode").agg(det=("detected", "sum"), n=("detected", "size"),
                                    delay=("delay", lambda v: float(np.median(inf(v))))).to_string())

    nt = ramps[ramps.cond == "notask"]
    for r, name in ((nt, "global ramps, no-task"), (ramps, "global ramps, all"), (dip, "dip then wear"),
                    (bump, "excursion then wear"), (loc, "local wear (6 joints x 10 streams)")):
        tab(r, name)
    for r, name in ((zero, "slope 0"), (ret, "harmless return")):
        r = r[r["mode"].isin(modes)]
        print(f"\n{name}: streams with any alarm")
        print(r.assign(a=r.alarms > 0).groupby("mode").a.sum().astype(int).to_string())
    for r, name in ((f1, "ME-AD f1 physics"), (f2, "ME-AD f2 physics")):
        print(f"\n{name}")
        print(r[r["mode"].isin(modes)].groupby("mode").agg(
            fa=("fa_per_1000", "mean"), det=("detected", "sum"), delay=("delay", "median")).round(2).to_string())

    def sel(r, m):
        return r[r["mode"] == m]

    x1 = (sel(ramps, X).detected.sum() == 80 and sel(dip, X).detected.sum() == 40
          and sel(bump, X).detected.sum() == 40 and sel(loc, X).detected.sum() == 60
          and sel(f1, X).detected.sum() == 5 and sel(f2, X).detected.sum() == 5)
    print(f"\nX1 no masking: ramps {sel(ramps, X).detected.sum()}/80, dip {sel(dip, X).detected.sum()}/40, "
          f"bump {sel(bump, X).detected.sum()}/40, local {sel(loc, X).detected.sum()}/60, "
          f"f1 {sel(f1, X).detected.sum()}/5, f2 {sel(f2, X).detected.sum()}/5 -> {ok(x1)}")
    lx, lp, l2 = med(loc, X), med(loc, P), med(loc, V2)
    x2 = lx <= 1.1 * lp and lx < l2
    print(f"X2 local: X {lx} vs 2P {lp} (x1.1 = {1.1 * lp:.1f}) and R2 {l2} -> {ok(x2)}")
    gx, g2 = med(nt, X), med(nt, V2)
    x3 = gx <= 1.1 * g2
    print(f"X3 global no-task: X {gx} vs R2 {g2} -> {ok(x3)}")
    f1x, f2x = sel(f1, X), sel(f2, X)
    x4 = f1x.detected.sum() == 5 and f1x.delay.median() <= sel(f1, V2).delay.median()
    print(f"X4 ME-AD f1: X {f1x.delay.median()} vs R2 {sel(f1, V2).delay.median()} -> {ok(x4)}")
    x5 = f2x.detected.sum() == 5 and f2x.delay.median() <= sel(f2, V2).delay.median()
    print(f"X5 ME-AD f2: X {f2x.delay.median()} vs R2 {sel(f2, V2).delay.median()} -> {ok(x5)}")
    nz = int((sel(zero, X).alarms > 0).sum())
    print(f"X6 slope 0: {nz}/{len(sel(zero, X))} -> {ok(nz <= 2)}")
    fx, fp = f1x.fa_per_1000.mean(), sel(f1, P).fa_per_1000.mean()
    x7 = fx <= fp
    print(f"X7 ME-AD f1 FA: X {fx:.2f} vs 2P {fp:.2f} -> {ok(x7)}")
    n_sec = sum([x2, x3, x4, x5, x7])
    main_ = x1 and nz <= 2 and n_sec >= 4
    print(f"\nDecision: X1 {x1}, X6 {nz <= 2}, secondary {n_sec}/5 -> "
          f"{'RATCHET-2X becomes the main RATCHET detector' if main_ else 'RATCHET-2 stays the main method'}")


if __name__ == "__main__":
    main()
