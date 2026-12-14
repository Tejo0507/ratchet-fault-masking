from __future__ import annotations

import sys

import pandas as pd

from e11_eval import MET, match, med, ok


def point_a(sw, mode):
    s = sw[sw["mode"].isin(["frozen", mode])].replace({"mode": {mode: "oneway"}})
    A = match(s, "frozen", "oneway")
    g = A.groupby(["group", "detector"])
    return A, pd.DataFrame({"target_fa": g.target_fa.mean().round(2), "fa": g.fa.mean().round(2),
                            "c": g.c.median(), "matched": g.matched.sum().astype(int),
                            "frozen_det": g.ref_detected.sum().astype(int), "det": g.detected.sum().astype(int),
                            "frozen_delay": g.ref_delay.apply(med), "delay": g.delay.apply(med)})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    sw = pd.concat([pd.read_csv(MET / "E11_sweep.csv"), pd.read_csv(MET / "E14_sweep.csv")])
    A2, s2 = point_a(sw, "ratchet2")
    _, s1 = point_a(sw, "oneway")
    A2.to_csv(MET / "E14_matched.csv", index=False)
    s2["v1_delay"] = s1.delay
    print("Point A: frozen at c = 1 vs RATCHET-2 at its smallest c with FA <= frozen's (medians over seeds)")
    print(s2.to_string())
    e = s2.loc["E1f1"]
    r9 = int((e.delay <= e.frozen_delay).sum())
    r9v1 = int((e.v1_delay <= e.frozen_delay).sum())
    k = s2.loc["E4"]
    r10 = bool((k.delay <= 1.10 * k.frozen_delay).all())
    print(f"\nR9: ME-AD, RATCHET-2 median delay <= frozen's at point A for {r9}/9 detectors "
          f"(v1: {r9v1}/9) -> {ok(r9 >= 6)}")
    print(f"R10: KUKA RATCHET-2 {list(k.delay)} h vs frozen {list(k.frozen_delay)} h "
          f"(v1 {list(k.v1_delay)}) -> {ok(r10)}")


if __name__ == "__main__":
    main()
