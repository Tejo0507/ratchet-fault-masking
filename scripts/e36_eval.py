from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import CSV, MET
from e14_eval import ok

MONITORS = {"frozen": "E36_frozen", "RATCHET-2X": "E36_Xra", "RATCHET-2X floored": "E36_XraF"}
STREAMS = range(30, 50)
W, NW = 1320, 5


def windows(exp):
    rows = []
    for k in STREAMS:
        root = CSV / exp / f"seed{k}"
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            for f in d.glob("owa__phys__*__seed*.csv"):
                al = pd.read_csv(f).alarm.to_numpy().astype(bool)
                if len(al) != W * NW:
                    raise ValueError(f"{f}: {len(al)} cycles, expected {W * NW}")
                rows.append(dict(stream=k, cond=d.name.split("_s")[0],
                                 **{f"w{i + 1}": int(al[i * W:(i + 1) * W].sum()) for i in range(NW)}))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    tab, res = [], {}
    for name, exp in MONITORS.items():
        r = windows(exp)
        res[name] = r
        n = len(r)
        cols = [f"w{i + 1}" for i in range(NW)]
        per1000 = (r[cols].sum() / (n * W) * 1000).round(3)
        anyw = [(r[c] > 0).mean() for c in cols]
        cum = (r[cols].cumsum(axis=1) > 0).mean()
        tab.append(dict(monitor=name, streams=n, **{f"FA/1000 {c}": per1000[c] for c in cols},
                        **{f"any {c}": round(a, 3) for c, a in zip(cols, anyw)},
                        any_by_6600=round(float(cum.iloc[-1]), 3)))
    t = pd.DataFrame(tab)
    print("False alarms per 1000 cycles and share of streams with any alarm, per window of 1320 cycles "
          "(window 1 = calibrated horizon)")
    print(t.T.to_string(header=False))
    t.to_csv(MET / "E36_windows.csv", index=False)
    x, xf = res["RATCHET-2X"], res["RATCHET-2X floored"]
    l1v = float((x.w1 > 0).mean())
    print(f"\nL1 RATCHET-2X streams with any alarm in window 1: {l1v:.3f} (limit 0.10) -> {ok(l1v <= 0.10)}")
    n1, n5 = int(x.w1.sum()), int(x.w5.sum())
    print(f"L2 RATCHET-2X alarms window 5 {n5} vs 2 x window 1 + 5 = {2 * n1 + 5} -> {ok(n5 <= 2 * n1 + 5)}")
    nf5 = int(xf.w5.sum())
    print(f"L3 floored alarms window 5 {nf5} vs RATCHET-2X {n5} -> {ok(nf5 <= n5)}")
    for name, r in res.items():
        by = r.groupby("cond")[[f"w{i + 1}" for i in range(NW)]].sum()
        print(f"\n{name}, alarms per window by condition:\n{by.to_string()}")


if __name__ == "__main__":
    main()
