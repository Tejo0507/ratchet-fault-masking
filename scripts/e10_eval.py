from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from replicated_eval import collect, med_ci

MAX_FA = {"0.01": 2, "0.20": 8}


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for B in ("0.01", "0.20"):
        print(f"\n===== beta {B} =====")
        r, z, b = collect(f"E2LFR_b{B}"), collect(f"E2LFRZ_b{B}"), collect(f"E8_bump6_b{B}")
        g = r.groupby(["cond", "slope", "mode"])
        print(pd.DataFrame({"detected": g.detected.sum(), "delay [CI]": g.delay.apply(med_ci)}).unstack("mode").to_string())
        gb = b.groupby(["cond", "slope", "mode"])
        print("E8 bump 6 SD")
        print(pd.DataFrame({"detected": gb.detected.sum(), "delay [CI]": gb.delay.apply(med_ci)}).unstack("mode").to_string())
        za = z.assign(a=z.alarms > 0).groupby("mode").a.sum()
        print(f"slope-0 streams with an alarm (of 20): {za.to_dict()}")
        one = r[r["mode"] == "oneway"]
        print(f"U1: RATCHET {int(one.detected.sum())}/60, slope-0 with alarm {int(za['oneway'])}/20 "
              f"(max {MAX_FA[B]}) -> {ok(one.detected.sum() == 60 and za['oneway'] <= MAX_FA[B])}")
        sy = r[(r["mode"] == "symmetric") & (r.cond == "notask") & (r.slope == 0.0001)]
        print(f"U2: symmetric misses at notask 0.0001: {int((sy.detected == 0).sum())}/10 -> {ok((sy.detected == 0).sum() >= 8)}")
        nt = b[b.cond == "notask"]
        med = nt.assign(d=nt.delay.fillna(np.inf)).groupby(["slope", "mode"]).d.median().unstack("mode")
        print(f"U3: RATCHET {med.oneway.to_dict()} vs frozen {med.frozen.to_dict()} -> "
              f"{ok(bool((med.oneway < med.frozen).all()))}")


if __name__ == "__main__":
    main()
