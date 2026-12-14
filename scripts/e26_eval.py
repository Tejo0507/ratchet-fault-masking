from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import phys
from e14_eval import collect, inf, ok

X = "ratchet2_aug"


def bench(floored: bool):
    if not floored:
        return dict(lfr=collect("E2LFR"), z=collect("E2LFRZ"), bump=collect("E8_bump6"),
                    loc=pd.concat([collect(f"E12_local_j{j}") for j in range(1, 7)]), ret=collect("E22_return"),
                    f1=phys("E1f1_owa_repro", "E1f1_mid"), f2=phys("E13_meadf2_owa", "E1f2_mid"))
    return dict(lfr=collect("E26_LFR"), z=collect("E26_LFRZ"), bump=collect("E26_bump"),
                loc=pd.concat([collect(f"E26_local_j{j}") for j in range(1, 7)]), ret=collect("E26_return"),
                f1=phys("E26_meadf1", "E1f1_mid"), f2=phys("E26_meadf2", "E1f2_mid"))


def summ(b):
    b = {k: v[v["mode"] == X] for k, v in b.items()}
    return {"ramps": (int(b["lfr"].detected.sum()), len(b["lfr"]), float(np.median(inf(b["lfr"].delay)))),
            "bump": (int(b["bump"].detected.sum()), len(b["bump"]), float(np.median(inf(b["bump"].delay)))),
            "local": (int(b["loc"].detected.sum()), len(b["loc"]), float(np.median(inf(b["loc"].delay)))),
            "slope0": int((b["z"].alarms > 0).sum()), "return": int((b["ret"].alarms > 0).sum()),
            "f1": (int(b["f1"].detected.sum()), float(b["f1"].delay.median()), round(float(b["f1"].fa_per_1000.mean()), 2)),
            "f2": (int(b["f2"].detected.sum()), float(b["f2"].delay.median()), round(float(b["f2"].fa_per_1000.mean()), 2))}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d, f = summ(bench(False)), summ(bench(True))
    for k in d:
        print(f"{k:7s} RATCHET-2X {d[k]}   RATCHET-2XF {f[k]}")
    f1 = all(f[k][0] == f[k][1] for k in ("ramps", "bump", "local")) and f["f1"][0] == 5 and f["f2"][0] == 5
    print(f"\nF1 no masking -> {ok(f1)}")
    print(f"F2 ramps {f['ramps'][2]} < {d['ramps'][2]} -> {ok(f['ramps'][2] < d['ramps'][2])}")
    f3 = f["bump"][2] <= 1.05 * d["bump"][2] and f["local"][2] <= 1.05 * d["local"][2]
    print(f"F3 bump {f['bump'][2]} vs {d['bump'][2]}, local {f['local'][2]} vs {d['local'][2]} -> {ok(f3)}")
    print(f"F4 slope-0 alarms {f['slope0']}/20 -> {ok(f['slope0'] <= 2)}")
    print(f"F5 harmless return any alarm: {f['return']}/10 (RATCHET-2X {d['return']}/10); "
          f"ME-AD FA f1 {f['f1'][2]} (vs {d['f1'][2]}), f2 {f['f2'][2]} (vs {d['f2'][2]})")


if __name__ == "__main__":
    main()
