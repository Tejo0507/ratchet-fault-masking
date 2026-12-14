from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MET = REPO / "results" / "metrics"
GRADUAL = ["moment", "moment_norevin", "w1acas"]


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def match(sw: pd.DataFrame, ref_mode: str, other: str) -> pd.DataFrame:
    rows = []
    for (g, det, seed), x in sw.groupby(["group", "detector", "seed"]):
        ref = x[(x["mode"] == ref_mode) & (x.c == 1.0)].iloc[0]
        o = x[x["mode"] == other].sort_values("c")
        ok_c = o[o.fa <= ref.fa + 1e-12]
        matched = len(ok_c) > 0
        pick = ok_c.iloc[0] if matched else (o.iloc[-1] if other == "oneway" else o.iloc[0])
        rows.append(dict(group=g, detector=det, seed=seed, target_fa=ref.fa,
                         ref_detected=ref.detected, ref_delay=ref.delay,
                         c=pick.c, fa=pick.fa, detected=pick.detected, delay=pick.delay, matched=matched))
    return pd.DataFrame(rows)


def med(v):
    v = np.where(np.isnan(np.asarray(v, float)), np.inf, v)
    return float(np.median(v))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    sw = pd.read_csv(MET / "E11_sweep.csv")
    A = match(sw, "frozen", "oneway").assign(point="A")
    B = match(sw, "oneway", "frozen").assign(point="B")
    pd.concat([A, B]).to_csv(MET / "E11_matched.csv", index=False)

    def summary(M, ref_name, oth_name):
        g = M.groupby(["group", "detector"])
        return pd.DataFrame({
            "target_fa": g.target_fa.mean().round(2),
            f"{oth_name}_fa": g.fa.mean().round(2),
            f"{oth_name}_c": g.c.median(),
            "matched": g.matched.sum().astype(int),
            f"{ref_name}_det": g.ref_detected.sum().astype(int),
            f"{oth_name}_det": g.detected.sum().astype(int),
            f"{ref_name}_delay": g.ref_delay.apply(med),
            f"{oth_name}_delay": g.delay.apply(med)})

    sa = summary(A, "frozen", "ratchet")
    sb = summary(B, "ratchet", "frozen")
    print("Point A: frozen at c = 1 vs RATCHET at its smallest c with FA <= frozen's (medians over seeds)")
    print(sa.to_string())
    print("\nPoint B: RATCHET at c = 1 vs frozen at its smallest c with FA <= RATCHET's")
    print(sb.to_string())

    e = sa.loc["E1f1"]
    m1 = int((e.ratchet_det >= e.frozen_det).sum())
    m2 = int((e.ratchet_delay <= e.frozen_delay).sum())
    m3 = bool((e.loc[GRADUAL].ratchet_delay < e.loc[GRADUAL].frozen_delay).all())
    k = sa.loc["E4"]
    m4 = bool((k.ratchet_delay <= 1.10 * k.frozen_delay).all())
    eb = sb.loc["E1f1"]
    m5 = int((eb.frozen_delay >= eb.ratchet_delay).sum())
    print(f"\nM1: RATCHET detects in >= as many seeds at point A for {m1}/9 detectors -> {ok(m1 >= 8)}")
    print(f"M2: RATCHET median delay <= frozen's at point A for {m2}/9 detectors -> {ok(m2 >= 6)}")
    print(f"M3: gradual detectors {GRADUAL}: RATCHET {list(e.loc[GRADUAL].ratchet_delay)} vs frozen "
          f"{list(e.loc[GRADUAL].frozen_delay)} -> {ok(m3)}")
    print(f"M4: KUKA RATCHET {list(k.ratchet_delay)} h vs frozen {list(k.frozen_delay)} h -> {ok(m4)}")
    print(f"M5: frozen median delay >= RATCHET's at point B for {m5}/9 detectors -> {ok(m5 >= 6)}")

    cur = sw.groupby(["group", "detector", "mode", "c"]).agg(
        fa=("fa", "mean"), detected=("detected", "sum"), delay=("delay", med)).reset_index()
    cur.to_csv(MET / "E11_curves.csv", index=False)


if __name__ == "__main__":
    main()
