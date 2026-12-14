from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
sys.path.insert(0, str(REPO / "scripts"))
from replicated_eval import med_ci


def collect() -> pd.DataFrame:
    rows = []
    for X in (3, 6):
        for k in range(10):
            root = CSV / f"E8_bump{X}" / f"seed{k}"
            if not root.exists():
                continue
            for d in sorted(p for p in root.iterdir() if p.is_dir()):
                cond, slope = d.name.split("_s")
                lab = pd.read_csv(d / "labels.csv")
                onset = int(lab.loc[lab.label == 1, "order"].min())
                for f in sorted(d.glob("owa__phys__*__seed*.csv")):
                    x = pd.read_csv(f)
                    if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
                        raise ValueError(f"{f}: rows do not match labels.csv")
                    al = x.alarm.to_numpy()
                    post = np.flatnonzero(al[onset:])
                    rows.append(dict(bump=X, cond=cond, slope=float(slope), mode=x.strategy.iloc[0], seed=k,
                                     bump_alarm=int(al[150:250].sum() > 0), alarms_total=int(al.sum()),
                                     alarms_pre_onset=int(al[:onset].sum()), detected=int(len(post) > 0),
                                     delay=float(post[0]) if len(post) else np.nan))
    return pd.DataFrame(rows)


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    r = collect()
    r.to_csv(MET / "E8_per_run.csv", index=False)
    g = r.groupby(["bump", "cond", "slope", "mode"])
    t = pd.DataFrame({"bump_alarm": g.bump_alarm.sum(), "detected": g.detected.sum(),
                      "median_delay [95% CI]": g.delay.apply(med_ci),
                      "mean_alarms_pre_onset": g.alarms_pre_onset.mean().round(1)}).unstack("mode")
    print("E8: harmless excursion (cycles 150-199), wear from cycle 400; 10 streams per cell")
    print(t.to_string())

    b1 = bool((g.bump_alarm.sum() >= 9).all())
    print(f"\nB1: every monitor alarms on the bump in >= 9/10 streams of every cell -> {ok(b1)}")
    nt = r[r.cond == "notask"]
    piv = nt.pivot_table(index=["bump", "slope", "seed"], columns="mode", values="delay")
    med = piv.fillna(np.inf).groupby(level=[0, 1]).median()
    b2a = bool((med.oneway < med.frozen).all())
    diff = (piv.frozen.fillna(1e9) - piv.oneway.fillna(1e9)).to_numpy()
    p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
    print(f"B2: RATCHET median < frozen in all 4 no-task cells: {b2a}; Wilcoxon one-sided p = {p:.2e} "
          f"(n = {len(diff)}) -> {ok(b2a and p < 0.05)}")
    fr = med.frozen.unstack("bump")
    on = med.oneway.unstack("bump")
    b3 = bool((fr[6] > fr[3]).all() and (np.abs(on[6] - on[3]) <= 0.10 * on[3]).all())
    print(f"B3: frozen median delay X=3 -> X=6: {fr[3].to_dict()} -> {fr[6].to_dict()}; "
          f"RATCHET: {on[3].to_dict()} -> {on[6].to_dict()} -> {ok(b3)}")
    sy = nt[(nt["mode"] == "symmetric") & (nt.slope == 0.0002)]
    miss = sy.groupby("bump").detected.apply(lambda v: int((v == 0).sum()))
    print(f"B4: symmetric misses at notask 0.0002: {miss.to_dict()} -> {ok(bool((miss >= 8).all()))}")


if __name__ == "__main__":
    main()
