from __future__ import annotations

import sys

import pandas as pd

from e11_eval import MET, ok
from e14_sweep_eval import point_a


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    sw = pd.concat([pd.read_csv(MET / f) for f in ("E11_sweep.csv", "E14_sweep.csv", "E28_sweep.csv")])
    Af, sf = point_a(sw, "ratchet2_floor2")
    _, s2 = point_a(sw, "ratchet2")
    Af.to_csv(MET / "E28_matched.csv", index=False)
    sf["ratchet2_delay"] = s2.delay
    print("Point A: frozen at c = 1 vs floored RATCHET-2 at its smallest c with FA <= frozen's")
    print(sf.to_string())
    e, k = sf.loc["E1f1"], sf.loc["E4"]
    q2 = int((e.delay <= e.frozen_delay).sum())
    q1 = bool((k.delay <= 1.10 * k.frozen_delay).all())
    print(f"\nQ1 KUKA: floored {list(k.delay)} vs frozen {list(k.frozen_delay)} "
          f"(RATCHET-2 {list(k.ratchet2_delay)}) -> {ok(q1)}")
    print(f"Q2 ME-AD: floored <= frozen for {q2}/9 (RATCHET-2: "
          f"{int((e.ratchet2_delay <= e.frozen_delay).sum())}/9) -> {ok(q2 >= 6)}")


if __name__ == "__main__":
    main()
