from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from e13_eval import CSV, MET
from e14_eval import inf, ok
from e30_eval import collect

VARIANTS = {"CUSUM-12": "E34_cusum12", "CUSUM-k0.25": "E34_cusumk025", "CUSUM-12-k0.25": "E34_cusum12k025"}
REAL = ["me_ad_f1", "me_ad_f2", "kuka", "nist"]
REFS = {
    "RATCHET-2X": {"me_ad_f1": ("E29_meadf1_sweep", "ratchet2_aug_c1"),
                   "me_ad_f2": ("E29_meadf2_sweep", "ratchet2_aug_c1"),
                   "nist": ("E24_nist", "ratchet2_aug")},
    "RATCHET-2 (KUKA has no peer columns)": {"kuka": ("E4_kuka_owa", "ratchet2")},
    "CUSUM (E4, k 0.5, raw)": {"me_ad_f1": ("E1f1_owa_repro", "cusum"), "kuka": ("E4_kuka_owa", "cusum"),
                               "nist": ("E3_owa_nist", "cusum")},
}
LABELS = {"me_ad_f1": "E1f1_mid", "me_ad_f2": "E1f2_mid", "kuka": "E4_kuka_owa", "nist": "E3_nist"}


def real_runs(folder: str, strategy: str | None, ds: str) -> pd.DataFrame:
    lab = pd.read_csv(CSV / LABELS[ds] / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    first1 = int(np.flatnonzero(l1)[0]) if l1.any() else None
    rows = []
    for f in sorted((CSV / folder).glob("owa__phys__*__seed*.csv")):
        x = pd.read_csv(f)
        if strategy is not None and x.strategy.iloc[0] != strategy:
            continue
        if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
            raise ValueError(f"{f}: rows do not match {LABELS[ds]}/labels.csv")
        al = x.alarm.to_numpy().astype(bool)
        r = dict(seed=int(x.seed.iloc[0]), fa_per_1000=1000 * al[l0].mean())
        if first1 is not None:
            hit = np.flatnonzero(al & l1)
            r["detected"] = int(len(hit) > 0)
            if ds == "kuka":
                r["delay"] = float(lab.time_key.iloc[hit[0]] - lab.time_key.iloc[first1]) if len(hit) else np.nan
            else:
                r["delay"] = float(hit[0] - first1) if len(hit) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(name, ds, r):
    if r.empty:
        return dict(monitor=name, dataset=ds, runs=0)
    out = dict(monitor=name, dataset=ds, runs=len(r), fa_per_1000=round(r.fa_per_1000.mean(), 2))
    if "detected" in r:
        out.update(detected=f"{int(r.detected.sum())}/{len(r)}", median_delay=float(np.nanmedian(r.delay))
                   if r.detected.any() else np.nan)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    key = ["stream", "cond", "slope"]
    x = collect("E30_Xra")
    allcells, verdict = [], {}
    for name, exp in VARIANTS.items():
        cu = collect(exp)
        p = cu[key + ["delay", "detected", "pre_alarms"]].merge(
            x[key + ["delay", "detected", "pre_alarms"]], on=key, suffixes=("_c", "_x"))
        p["dc"], p["dx"] = inf(p.delay_c), inf(p.delay_x)
        p["ratio"] = p.dx / p.dc
        cells = p.groupby(["cond", "slope"]).agg(n=("stream", "size"), cusum=("dc", "median"),
                                                  ratchet2x=("dx", "median"), ratio=("ratio", "median"),
                                                  variant_detected=("detected_c", "sum")).reset_index()
        cells.insert(0, "variant", name)
        allcells.append(cells)
        print(f"\n{name} vs RATCHET-2X (full re-arm), median delay and median paired ratio, 20 fresh streams")
        print(cells.round({"ratio": 3}).to_string(index=False))
        c1 = int(p.detected_c.sum()) == len(p) == 160
        tk = p[p.cond == "tasks"]
        pv = wilcoxon(tk.dx, tk.dc, alternative="less").pvalue
        tkc = cells[cells.cond == "tasks"]
        lower = bool((tkc.ratchet2x < tkc.cusum).all())
        c2 = pv < 0.05 and lower
        r3 = p[p.cond == "notask"].ratio.median()
        c3 = r3 <= 1.1
        verdict[name] = (c1, c2, c3)
        print(f"C1 detects all: {int(p.detected_c.sum())}/{len(p)} -> {ok(c1)}")
        print(f"C2 tasks: Wilcoxon one-sided p = {pv:.2g}, RATCHET-2X median lower at every slope {lower} -> {ok(c2)}")
        print(f"C3 no tasks: median paired ratio {r3:.3f} -> {ok(c3)}")
        print(f"   alarms before onset (120 healthy cycles), streams with any: variant "
              f"{int((p.pre_alarms_c > 0).sum())}/{len(p)}, RATCHET-2X {int((p.pre_alarms_x > 0).sum())}/{len(p)}")
    pd.concat(allcells).to_csv(MET / "E34_cells.csv", index=False)

    rows = []
    for name, exp in VARIANTS.items():
        for ds in REAL:
            folder = f"{exp}_{ds}"
            r = real_runs(folder, None, ds) if (CSV / folder).exists() else pd.DataFrame()
            rows.append(summarise(name, ds, r))
    for name, m in REFS.items():
        for ds, (folder, strat) in m.items():
            rows.append(summarise(name, ds, real_runs(folder, strat, ds)))
    real = pd.DataFrame(rows).sort_values(["dataset", "monitor"])
    print("\nC4 real data: false alarms per 1000 healthy cycles; real fault detected and median delay "
          "(cycles; KUKA in hours)")
    print(real.to_string(index=False))
    real.to_csv(MET / "E34_real.csv", index=False)
    print("\nSummary (C1, C2, C3): " + "; ".join(f"{k} {tuple(ok(b) for b in v)}" for k, v in verdict.items()))


if __name__ == "__main__":
    main()
