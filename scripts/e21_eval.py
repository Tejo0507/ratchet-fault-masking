from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import phys
from e14_eval import collect, inf, ok

X = "ratchet2_aug"
SETS = {"A (3,15,60)": "A", "default (5,25,100)": None, "C (10,50,200)": "C"}


def bench(s):
    if s is None:
        return (collect("E2LFR"), collect("E2LFRZ"), collect("E8_bump6"),
                pd.concat([collect(f"E12_local_j{j}") for j in range(1, 7)]),
                phys("E1f1_owa_repro", "E1f1_mid"), phys("E13_meadf2_owa", "E1f2_mid"))
    return (collect(f"E21_{s}_LFR"), collect(f"E21_{s}_LFRZ"), collect(f"E21_{s}_bump"),
            pd.concat([collect(f"E21_{s}_local_j{j}") for j in range(1, 7)]),
            phys(f"E21_{s}_meadf1", "E1f1_mid"), phys(f"E21_{s}_meadf2", "E1f2_mid"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for name, s in SETS.items():
        lfr, z, bump, loc, f1, f2 = (r[r["mode"] == X] for r in bench(s))
        rows.append({"spans": name,
                     "ramps det": f"{lfr.detected.sum()}/{len(lfr)}", "ramps delay": np.median(inf(lfr.delay)),
                     "local det": f"{loc.detected.sum()}/{len(loc)}", "local delay": np.median(inf(loc.delay)),
                     "bump det": f"{bump.detected.sum()}/{len(bump)}", "bump delay": np.median(inf(bump.delay)),
                     "slope0 alarms": f"{int((z.alarms > 0).sum())}/{len(z)}",
                     "f1 det": int(f1.detected.sum()), "f1 delay": f1.delay.median(), "f1 FA": round(f1.fa_per_1000.mean(), 2),
                     "f2 det": int(f2.detected.sum()), "f2 delay": f2.delay.median(), "f2 FA": round(f2.fa_per_1000.mean(), 2),
                     "_all": lfr.detected.all() and loc.detected.all() and bump.detected.all(),
                     "_z": int((z.alarms > 0).sum()), "_rd": np.median(inf(lfr.delay)), "_ld": np.median(inf(loc.delay)),
                     "_f": f1.detected.sum() == 5 and f2.detected.sum() == 5})
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t[[c for c in t.columns if not c.startswith("_")]].to_string(index=False))
    d = t.iloc[1]
    for i in (0, 2):
        r = t.iloc[i]
        t3 = abs(r._rd / d._rd - 1) <= 0.25 and abs(r._ld / d._ld - 1) <= 0.25
        print(f"\n{r.spans}: T1 {ok(r._all)}; T2 {ok(r._z <= 2)} ({r._z}/20); "
              f"T3 {ok(t3)} (ramps {r._rd / d._rd:.2f}x, local {r._ld / d._ld:.2f}x); T4 {ok(r._f)}")


if __name__ == "__main__":
    main()
