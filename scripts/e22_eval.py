from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e14_eval import CSV, ok

J = 6
F = "owa__phys__ratchet2_aug__seed{k}.csv"


def tiers(folder: str, k: int, after_onset: bool):
    out = []
    base = CSV / folder / f"seed{k}"
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        x = pd.read_csv(d / F.format(k=k))
        lab = pd.read_csv(d / "labels.csv")
        start = int(lab.loc[lab.label == 1, "order"].min()) if after_onset and (lab.label == 1).any() else 0
        al, col = x.alarm.to_numpy()[start:], x.alarm_col.to_numpy()[start:]
        c = col[al == 1]
        out.append(dict(folder=folder, seed=k, cell=d.name, t1=int((c >= J).sum()), t2=int(((c >= 0) & (c < J)).sum()),
                        t1_joints=sorted({int(v % J) + 1 for v in c if v >= J})))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ret = pd.DataFrame([r for k in range(10) for r in tiers("E22_return", k, False)])
    z = pd.DataFrame([r for k in range(10) for r in tiers("E22_LFRZ", k, False)])
    loc = pd.DataFrame([r for j in range(1, 7) for k in range(10) for r in tiers(f"E19_local_j{j}", k, True)])
    glo = pd.DataFrame([r for k in range(10) for r in tiers("E19_LFR", k, True)])
    me = []
    for fam, lab in (("1", "E1f1_mid"), ("2", "E1f2_mid")):
        l = pd.read_csv(CSV / lab / "labels.csv").label.to_numpy()
        for k in range(5):
            x = pd.read_csv(CSV / f"E19_meadf{fam}" / F.format(k=k))
            m = (x.alarm.to_numpy() == 1) & (l == 1)
            c = x.alarm_col.to_numpy()[m]
            me.append(dict(family=fam, seed=k, t1_j3=int(((c >= J) & (c % J == 2)).sum()),
                           t1=int((c >= J).sum()), t2=int((c < J).sum())))
            h = (x.alarm.to_numpy() == 1) & (l == 0)
            me[-1]["healthy_t1"] = int((x.alarm_col.to_numpy()[h] >= J).sum())
            me[-1]["healthy_t2"] = int((x.alarm_col.to_numpy()[h] < J).sum())
    me = pd.DataFrame(me)
    print("harmless whole-robot return (any alarm / Tier-1 alarm):",
          f"{int(((ret.t1 + ret.t2) > 0).sum())}/{len(ret)} / {int((ret.t1 > 0).sum())}/{len(ret)}")
    print("slope 0 (any / Tier-1):", f"{int(((z.t1 + z.t2) > 0).sum())}/{len(z)} / {int((z.t1 > 0).sum())}/{len(z)}")
    print("\nME-AD final-phase and healthy alarms by tier:")
    print(me.to_string(index=False))
    k1 = int((ret.t1 > 0).sum())
    k2 = int((loc.t1 > 0).sum())
    k3 = int((glo.t2 > 0).sum())
    k4 = {f: int((me[me.family == f].t1_j3 > 0).sum()) for f in ("1", "2")}
    print(f"\nK1 harmless return, Tier-1 alarm: {k1}/10 -> {ok(k1 <= 2)}")
    print(f"K2 local wear, Tier-1 after onset: {k2}/{len(loc)} -> {ok(k2 >= 55)}")
    print(f"K3 global ramps, Tier-2 after onset: {k3}/{len(glo)} -> {ok(k3 == len(glo))}")
    print(f"K4 ME-AD Tier-1 naming joint 3 in final phase: f1 {k4['1']}/5, f2 {k4['2']}/5 -> {ok(min(k4.values()) >= 4)}")
    tot = me[["healthy_t1", "healthy_t2"]].sum()
    print(f"(ME-AD healthy-period alarms: Tier 1 {tot.healthy_t1}, Tier 2 {tot.healthy_t2})")


if __name__ == "__main__":
    main()
