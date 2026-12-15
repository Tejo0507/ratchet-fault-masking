from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e11_eval import MET, med, ok


def curve(sw: pd.DataFrame, other: str) -> pd.DataFrame:
    rows = []
    for (g, det), x in sw.groupby(["group", "detector"]):
        fz = x[x["mode"] == "frozen"]
        for cf in sorted(fz.c.unique()):
            fd, od, matched = [], [], True
            for seed, xs in x.groupby("seed"):
                ref = xs[(xs["mode"] == "frozen") & (xs.c == cf)].iloc[0]
                o = xs[xs["mode"] == other].sort_values("c")
                okc = o[o.fa <= ref.fa + 1e-12]
                fd.append(ref.delay)
                if len(okc):
                    od.append(okc.iloc[0].delay)
                else:
                    od.append(np.nan)
                    matched = False
            mf, mo = med(fd), med(od)
            rows.append(dict(group=g, detector=det, monitor=other, c_frozen=cf, frozen_delay=mf, delay=mo,
                             matched=matched, win=bool(matched and mo <= mf)))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    sw = pd.concat([pd.read_csv(MET / f) for f in ("E11_sweep.csv", "E14_sweep.csv", "E29_sweep.csv")])
    C = pd.concat([curve(sw, "ratchet2_ra"), curve(sw, "ratchet2")])
    C.to_csv(MET / "E31_curve.csv", index=False)
    share = C.groupby(["group", "detector", "monitor"]).win.mean().unstack("monitor").round(2)
    print("Share of frozen's 13 operating points where RATCHET-2 is no slower at equal FA")
    print(share.to_string())
    e = share.loc["E1f1", "ratchet2_ra"]
    n = int((e >= 0.5).sum())
    print(f"\nO1 ME-AD: full re-arm wins at >= 50% of points on {n}/9 detectors -> {ok(n >= 6)}")
    print("\nK (KUKA, descriptive): per operating point")
    print(C[(C.group == "E4") & (C.monitor == "ratchet2_ra")].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
