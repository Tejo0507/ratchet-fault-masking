from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e14_eval import CSV, MET, ok

J = 6
F = "owa__phys__ratchet2_aug__seed{k}.csv"


def voraus(folder: str, e16_folder: str | None, worn: int | None):
    rows = []
    for k in range(10):
        base = CSV / folder / f"seed{k}"
        for d in sorted(p for p in base.iterdir() if p.is_dir()):
            lab = pd.read_csv(d / "labels.csv")
            onset = int(lab.loc[lab.label == 1, "order"].min())
            x = pd.read_csv(d / F.format(k=k))
            if e16_folder is not None:
                ref = pd.read_csv(CSV / e16_folder / f"seed{k}" / d.name / F.format(k=k))
                assert (ref.alarm.to_numpy() == x.alarm.to_numpy()).all(), f"{d}: alarms differ from E16"
            al, col = x.alarm.to_numpy(), x.alarm_col.to_numpy()
            post = np.flatnonzero(al[onset:])
            c = int(col[onset + post[0]]) if len(post) else -1
            rows.append(dict(folder=folder, seed=k, cell=d.name, worn=worn, col=c,
                             joint=(c % J) + 1 if c >= 0 else None, peer=c >= J))
    return pd.DataFrame(rows)


def meadf(fam: str, labels: str, e16: str):
    lab = pd.read_csv(CSV / labels / "labels.csv")
    first1 = int(np.flatnonzero(lab.label.to_numpy() == 1)[0])
    rows = []
    for k in range(5):
        x = pd.read_csv(CSV / f"E19_meadf{fam}" / F.format(k=k))
        ref = pd.read_csv(CSV / e16 / F.format(k=k))
        assert (ref.alarm.to_numpy() == x.alarm.to_numpy()).all(), f"ME-AD f{fam} seed {k}: alarms differ from E16"
        al, col = x.alarm.to_numpy(), x.alarm_col.to_numpy()
        hit = np.flatnonzero(al[first1:] & (lab.label.to_numpy()[first1:] == 1))
        c = int(col[first1 + hit[0]]) if len(hit) else -1
        rows.append(dict(family=fam, seed=k, col=c, joint=(c % J) + 1 if c >= 0 else None, peer=c >= J))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    loc = pd.concat([voraus(f"E19_local_j{j}", f"E12_local_j{j}", j) for j in range(1, 7)])
    glo = voraus("E19_LFR", "E2LFR", None)
    me = pd.concat([meadf("1", "E1f1_mid", "E1f1_owa_repro"), meadf("2", "E1f2_mid", "E13_meadf2_owa")])
    pd.concat([loc, glo]).to_csv(MET / "E19_attribution_voraus.csv", index=False)
    me.to_csv(MET / "E19_attribution_meadf.csv", index=False)
    print("alarms identical to E16 in every run (asserted)")
    print("\nLocal wear: attributed joint (rows: worn joint)")
    print(pd.crosstab(loc.worn, loc.joint).to_string())
    print("\nGlobal ramps: raw vs peer column")
    print(glo.groupby("cell").peer.agg(["sum", "size"]).rename(columns={"sum": "peer"}).to_string())
    print("\nME-AD first fault-phase alarm attribution:")
    print(me.to_string(index=False))
    l1 = int((loc.joint == loc.worn).sum())
    l2 = int(loc.peer.sum())
    l3 = int((~glo.peer & (glo.col >= 0)).sum())
    l4 = {f: int((me[me.family == f].joint == 3).sum()) for f in ("1", "2")}
    print(f"\nL1 which joint (local): {l1}/{len(loc)} -> {ok(l1 >= 45)}")
    print(f"L2 peer column (local): {l2}/{len(loc)} -> {ok(l2 >= 40)}")
    print(f"L3 raw column (global): {l3}/{len(glo)} -> {ok(l3 >= 56)}")
    print(f"L4 joint 3 on ME-AD: f1 {l4['1']}/5, f2 {l4['2']}/5 -> {ok(min(l4.values()) >= 4)}")


if __name__ == "__main__":
    main()
