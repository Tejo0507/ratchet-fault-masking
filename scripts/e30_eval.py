from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from e13_eval import CSV, MET
from e14_eval import inf, ok
from ratchet_s_eval import runs

STREAMS = range(10, 30)


def collect(exp):
    return pd.concat([runs(f"{exp}/seed{k}").assign(stream=k) for k in STREAMS if (CSV / exp / f"seed{k}").exists()],
                     ignore_index=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    fz = collect("E30_frozen")
    key = ["stream", "cond", "slope"]
    out = []
    for exp, name in (("E30_X", "RATCHET-2X"), ("E30_Xra", "RATCHET-2X full re-arm")):
        x = collect(exp)
        p = fz[key + ["delay", "detected"]].merge(x[key + ["delay", "detected"]], on=key, suffixes=("_f", "_x"))
        p["df"], p["dx"] = inf(p.delay_f), inf(p.delay_x)
        p["ratio"] = p.dx / p.df
        cells = p.groupby(["cond", "slope"]).agg(n=("stream", "size"), frozen=("df", "median"), x=("dx", "median"),
                                                  ratio=("ratio", "median")).reset_index()
        cells.insert(0, "monitor", name)
        out.append(cells)
        print(f"\n{name} vs frozen (median delay, median paired ratio), 20 fresh streams")
        print(cells.round(3).to_string(index=False))
        c1 = int(p.detected_x.sum()) == len(p) == 160
        nt = p[(p.cond == "notask") & (p.slope <= 0.0002)]
        pv = wilcoxon(nt.dx, nt.df, alternative="less").pvalue
        c2 = pv < 0.05 and nt.dx.median() < nt.df.median()
        tk = cells[cells.cond == "tasks"]
        c3 = bool((tk.x <= 1.1 * tk.frozen).all())
        r = cells[cells.cond == "notask"].set_index("slope").ratio
        c4 = r[0.0001] < r[0.002]
        print(f"C1 no masking: {int(p.detected_x.sum())}/{len(p)} (frozen {int(p.detected_f.sum())}) -> {ok(c1)}")
        print(f"C2 no tasks, slopes <= 0.0002: median {nt.dx.median():g} vs frozen {nt.df.median():g}, "
              f"Wilcoxon one-sided p = {pv:.2g} -> {ok(c2)}")
        print(f"C3 tasks: ratio of medians {list((tk.x / tk.frozen).round(3))} (limit 1.1) -> {ok(c3)}")
        print(f"C4 crossover: paired ratio {r[0.0001]:.3f} at 0.0001 vs {r[0.002]:.3f} at 0.002 -> {ok(c4)}")
        print(f"   pooled medians (all 160): {np.median(p.dx):g} vs frozen {np.median(p.df):g}")
    pd.concat(out).to_csv(MET / "E30_cells.csv", index=False)


if __name__ == "__main__":
    main()
