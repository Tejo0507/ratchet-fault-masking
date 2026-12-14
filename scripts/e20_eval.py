from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e14_eval import CSV, MET, collect, inf, ok

SETS = ["1-2", "3-4", "5-6", "1-2-3", "4-5-6"]
J = 6


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    det = pd.concat([collect(f"E20_wear_{s}").assign(worn=s) for s in SETS])
    det.to_csv(MET / "E20_runs.csv", index=False)
    print(det.groupby(["worn", "mode"]).agg(det=("detected", "sum"), n=("detected", "size"),
                                            delay=("delay", lambda v: float(np.median(inf(v))))).unstack("mode"))
    rows = []
    for s in SETS:
        worn = {int(j) for j in s.split("-")}
        for k in range(10):
            d = CSV / f"E20_wear_{s}" / f"seed{k}" / "notask_s0.0005"
            lab = pd.read_csv(d / "labels.csv")
            onset = int(lab.loc[lab.label == 1, "order"].min())
            x = pd.read_csv(d / f"owa__phys__ratchet2_aug__seed{k}.csv")
            post = np.flatnonzero(x.alarm.to_numpy()[onset:])
            c = int(x.alarm_col.to_numpy()[onset + post[0]]) if len(post) else -1
            rows.append(dict(worn=s, seed=k, col=c, joint=c % J + 1 if c >= 0 else None,
                             hit=(c % J + 1) in worn if c >= 0 else False, peer=c >= J))
    at = pd.DataFrame(rows)
    at.to_csv(MET / "E20_attribution.csv", index=False)
    print("\nattribution of the first alarm (RATCHET-2X):")
    print(at.groupby("worn").agg(named_worn=("hit", "sum"), peer=("peer", "sum"), n=("hit", "size")).to_string())
    x = det[det["mode"] == "ratchet2_aug"]
    w1 = int(x.detected.sum())
    w2 = int(at.hit.sum())
    dx = float(np.median(inf(x.delay)))
    d2 = float(np.median(inf(det[det["mode"] == "ratchet2"].delay)))
    print(f"\nW1 detected: {w1}/50 -> {ok(w1 == 50)}")
    print(f"W2 names a worn joint: {w2}/50 -> {ok(w2 >= 45)}")
    print(f"W3 median delay X {dx} vs RATCHET-2 {d2} -> {ok(dx <= d2)}")


if __name__ == "__main__":
    main()
