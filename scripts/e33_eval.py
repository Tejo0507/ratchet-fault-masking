from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from e13_eval import MET
from e14_eval import inf, ok
from e30_eval import collect


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    key = ["stream", "cond", "slope"]
    cu = collect("E33_cusum")
    x = collect("E30_Xra")
    fz = collect("E30_frozen")
    p = cu[key + ["delay", "detected"]].merge(x[key + ["delay", "detected"]], on=key, suffixes=("_c", "_x"))
    p = p.merge(fz[key + ["delay"]].rename(columns={"delay": "delay_f"}), on=key)
    p["dc"], p["dx"], p["df"] = inf(p.delay_c), inf(p.delay_x), inf(p.delay_f)
    p["ratio"] = p.dx / p.dc
    cells = p.groupby(["cond", "slope"]).agg(n=("stream", "size"), cusum=("dc", "median"), ratchet2x=("dx", "median"),
                                              frozen=("df", "median"), ratio=("ratio", "median"),
                                              cusum_detected=("detected_c", "sum")).reset_index()
    print("CUSUM vs RATCHET-2X (full re-arm), median delay in cycles and median paired ratio, 20 fresh streams")
    print(cells.round(3).to_string(index=False))
    k1 = int(p.detected_c.sum()) == len(p) == 160
    tk = p[p.cond == "tasks"]
    pv2 = wilcoxon(tk.dx, tk.dc, alternative="less").pvalue
    tkc = cells[cells.cond == "tasks"]
    k2 = pv2 < 0.05 and bool((tkc.ratchet2x < tkc.cusum).all())
    nt = p[(p.cond == "notask") & (p.slope <= 0.0002)]
    r3 = nt.dx.median() / nt.dc.median()
    k3 = r3 <= 1.1
    r4 = p[p.cond == "notask"].ratio.median()
    k4 = r4 <= 1.1
    print(f"K1 CUSUM detects all: {int(p.detected_c.sum())}/{len(p)} -> {ok(k1)}")
    print(f"K2 tasks: Wilcoxon one-sided p = {pv2:.2g}, medians lower at every slope "
          f"{bool((tkc.ratchet2x < tkc.cusum).all())} -> {ok(k2)}")
    print(f"K3 no tasks, slopes <= 0.0002: median {nt.dx.median():g} vs CUSUM {nt.dc.median():g}, ratio {r3:.3f} -> {ok(k3)}")
    print(f"K4 no tasks, all slopes: median paired ratio {r4:.3f} -> {ok(k4)}")
    print(f"pooled medians (all 160): RATCHET-2X {np.median(p.dx):g}, CUSUM {np.median(p.dc):g}, frozen {np.median(p.df):g}")
    cells.to_csv(MET / "E33_cells.csv", index=False)


if __name__ == "__main__":
    main()
