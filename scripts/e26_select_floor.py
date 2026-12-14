from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fmask.oneway import OneWayMonitor

FLOORS = [0.0, 1.0, 2.0, 3.0, None]
N, M, REPS = 1500, 4, 40


def stream(scn: str, rep: int):
    x = np.random.default_rng(7919 * rep + hash(scn) % 1000).normal(0, 1, (N, M))
    onset = None
    if scn == "ramp":
        onset = 300
        x[onset:, 0] += 0.005 * np.arange(N - onset)
    elif scn == "bump":
        x[150:200, 0] += 3.0
        onset = 400
        x[onset:, 0] += 0.005 * np.arange(N - onset)
    elif scn == "dip":
        x[100:600, :] -= 2.0
    return x, onset


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cal = np.random.default_rng(1).normal(0, 1, (400, M))
    tc, ts = np.zeros(400, int), np.zeros(N, int)
    rows = []
    for c in FLOORS:
        mon = OneWayMonitor(mode="ratchet2", n_boot=100, seed=0, r2_floor=c).fit(cal, tc, N)
        for scn in ("ramp", "bump", "dip", "healthy"):
            for rep in range(REPS):
                x, onset = stream(scn, rep)
                _, al = mon.run(x, ts)
                if onset is None:
                    rows.append(dict(c=str(c), scn=scn, rep=rep, any=bool(al.any()), delay=np.nan))
                else:
                    post = np.flatnonzero(al[onset:])
                    rows.append(dict(c=str(c), scn=scn, rep=rep, any=bool(al[:onset].any()),
                                     delay=float(post[0]) if len(post) else np.inf))
    r = pd.DataFrame(rows)
    t = r.pivot_table(index="c", columns="scn", values="delay", aggfunc="median")[["ramp", "bump"]]
    t["ramp_det"] = r[r.scn == "ramp"].groupby("c").delay.apply(lambda v: int(np.isfinite(v).sum()))
    t["healthy_any"] = r[r.scn == "healthy"].groupby("c")["any"].mean()
    t["dip_any"] = r[r.scn == "dip"].groupby("c")["any"].mean()
    print(t.to_string())
    base = t.loc["None"]
    ok = t[(t.healthy_any <= base.healthy_any + 0.05) & (t.bump <= 1.1 * base.bump) & (t.ramp_det == REPS)]
    fin = ok.drop(index="None", errors="ignore")
    if fin.empty:
        print("STOP: no finite floor eligible")
        return
    best = fin.ramp.min()
    sel = max(fin[fin.ramp == best].index, key=float)
    gain = 1 - fin.loc[sel, "ramp"] / base.ramp
    print(f"eligible: {list(ok.index)}; selected c = {sel}; ramp gain vs c=inf {gain:.1%}")
    print("STOP: gain < 5%" if gain < 0.05 else f"SELECTED c = {sel}")


if __name__ == "__main__":
    main()
