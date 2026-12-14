from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from replicated_eval import collect, med_ci


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    for S in (10, 50):
        print(f"\n===== span {S} =====")
        r = collect(f"E2LFR_sp{S}")
        z = collect(f"E2LFRZ_sp{S}")
        b = collect(f"E8_bump6_sp{S}")
        g = r.groupby(["cond", "slope", "mode"])
        print(pd.DataFrame({"detected": g.detected.sum(), "delay [CI]": g.delay.apply(med_ci)}).unstack("mode").to_string())
        gb = b.groupby(["cond", "slope", "mode"])
        print("E8 bump 6 SD")
        print(pd.DataFrame({"detected": gb.detected.sum(), "delay [CI]": gb.delay.apply(med_ci)}).unstack("mode").to_string())
        one = r[r["mode"] == "oneway"]
        zc = int((z[z["mode"] == "oneway"].alarms == 0).sum())
        print(f"slope-0 streams with an alarm: {z.assign(a=z.alarms > 0).groupby('mode').a.sum().to_dict()}")
        print(f"T1: RATCHET detected {int(one.detected.sum())}/60, slope-0 clean {zc}/20 -> "
              f"{ok(one.detected.sum() == 60 and zc >= 18)}")
        sy = r[(r["mode"] == "symmetric") & (r.cond == "notask") & (r.slope == 0.0001)]
        print(f"T2: symmetric misses at notask 0.0001: {int((sy.detected == 0).sum())}/10 -> {ok((sy.detected == 0).sum() >= 8)}")
        nt = b[b.cond == "notask"]
        med = nt.assign(d=nt.delay.fillna(np.inf)).groupby(["slope", "mode"]).d.median().unstack("mode")
        print(f"T3: E8 no-task medians RATCHET {med.oneway.to_dict()} vs frozen {med.frozen.to_dict()} -> "
              f"{ok(bool((med.oneway < med.frozen).all()))}")


if __name__ == "__main__":
    main()
