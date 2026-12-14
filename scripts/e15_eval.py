from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import phys
from e14_eval import MET, collect, inf, kuka_phys, ok, scores

E, V2, V1, FR = "ratchet2e", "ratchet2", "oneway", "frozen"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 230)
    ramps, zero, dip, bump = (collect(x) for x in ("E2LFR", "E2LFRZ", "E7R_dip2", "E8_bump6"))
    me, ku = scores([E, V2, V1, FR])
    me.to_csv(MET / "E15_scores_e1f1.csv", index=False)
    ku.to_csv(MET / "E15_scores_kuka.csv", index=False)
    kp = kuka_phys("E4_kuka_owa")
    f1 = phys("E1f1_owa_repro", "E1f1_mid")
    f2 = phys("E13_meadf2_owa", "E1f2_mid")

    def sel(r, m):
        return r[r["mode"] == m]

    print("ME-AD f1 scores: FA/1000 (mean) and median delay")
    g = me.groupby(["detector", "mode"]).agg(fa=("fa", "mean"), det=("detected", "sum"),
                                             delay=("delay", lambda v: float(np.median(inf(v))))).unstack("mode")
    print(g.round(2).to_string())
    print("\nKUKA scores")
    print(ku.groupby(["detector", "mode"]).agg(fa=("fa", "mean"), det=("detected", "sum"),
                                               delay_h=("delay_h", "mean")).unstack("mode").round(2).to_string())
    for name, r, cols in (("KUKA physics", kp, ("fa_per_1000", "leak_alarms", "delay_h")),):
        print(f"\n{name}")
        print(r[r["mode"].isin([E, V2, V1, FR])].groupby("mode").agg(
            fa=(cols[0], "mean"), det=(cols[1], lambda v: int((v > 0).sum())), delay_h=(cols[2], "mean")).round(2))
    for name, r in (("ME-AD f1 physics", f1), ("ME-AD f2 physics", f2)):
        print(f"\n{name}")
        print(r[r["mode"].isin([E, V2, V1, FR])].groupby("mode").agg(
            fa=("fa_per_1000", "mean"), det=("detected", "sum"), delay=("delay", "median")).round(3))

    q1 = (sel(ramps, E).detected.sum() == len(sel(ramps, E)) == 80 and sel(dip, E).detected.all()
          and sel(bump, E).detected.all() and (sel(kp, E).leak_alarms > 0).sum() == 5
          and sel(ku, E).detected.sum() == 10 and sel(f1, E).detected.sum() == 5 and sel(me, E).detected.sum() == 45)
    print(f"\nQ1 (no masking anywhere): {ok(q1)}")
    f1e = sel(f1, E)
    q2 = f1e.detected.sum() == 5 and f1e.fa_per_1000.mean() <= 6.94
    print(f"Q2: ME-AD f1 physics {int(f1e.detected.sum())}/5, FA {f1e.fa_per_1000.mean():.2f} (<= 6.94) -> {ok(q2)}")
    mf = me.groupby(["detector", "mode"]).fa.mean().unstack("mode")
    n_v2, n_v1 = int((mf[E] <= mf[V2]).sum()), int((mf[E] <= mf[V1]).sum())
    q3 = n_v2 >= 8 and n_v1 >= 5
    print(f"Q3: ME-AD scores FA <= RATCHET-2 for {n_v2}/9, <= v1 for {n_v1}/9 -> {ok(q3)}")
    md = me.groupby(["detector", "mode"]).delay.apply(lambda v: float(np.median(inf(v)))).unstack("mode")
    n4 = int((md[E] <= md[FR]).sum())
    print(f"Q4: ME-AD scores median delay <= frozen for {n4}/9 -> {ok(n4 >= 7)}")
    kpe = sel(kp, E)
    q5 = (kpe.leak_alarms > 0).sum() == 5 and kpe.delay_h.mean() <= 11.84
    print(f"Q5: KUKA physics {(kpe.leak_alarms > 0).sum()}/5, delay {kpe.delay_h.mean():.2f} h, "
          f"FA {kpe.fa_per_1000.mean():.2f} -> {ok(q5)}")
    nz = int((sel(zero, E).alarms > 0).sum())
    print(f"Q6: slope-0 streams with an alarm {nz}/{len(sel(zero, E))} -> {ok(nz <= 2)}")
    f2e = sel(f2, E)
    q7 = f2e.detected.sum() == 5 and f2e.delay.median() < 210
    print(f"Q7: family 2 {int(f2e.detected.sum())}/5, median delay {f2e.delay.median():.0f}, "
          f"FA {f2e.fa_per_1000.mean():.2f} -> {ok(q7)}")
    n_sec = sum([q2, q3, n4 >= 7, q5, q7])
    main_ = q1 and nz <= 2 and n_sec >= 4
    print(f"\nDecision: Q1 {q1}, Q6 {nz <= 2}, secondary {n_sec}/5 -> "
          f"{'RATCHET-2E replaces RATCHET-2 as the main method' if main_ else 'RATCHET-2 stays the main method'}")


if __name__ == "__main__":
    main()
