from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from e14_eval import CSV, MET, ok

F = "owa__phys__ratchet2_aug__seed{k}.csv"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for k in range(10):
        for d in sorted(p for p in (CSV / "E23_LFR" / f"seed{k}").iterdir() if p.is_dir()):
            x = pd.read_csv(d / F.format(k=k))
            ref = pd.read_csv(CSV / "E19_LFR" / f"seed{k}" / d.name / F.format(k=k))
            assert (ref.alarm.to_numpy() == x.alarm.to_numpy()).all(), f"{d}: alarms differ from E19"
            lab = pd.read_csv(d / "labels.csv")
            onset = int(lab.loc[lab.label == 1, "order"].min())
            post = np.flatnonzero(x.alarm.to_numpy()[onset:])
            cond, sl = d.name.split("_s")
            rows.append(dict(seed=k, cond=cond, slope=float(sl),
                             rate=float(x.alarm_rate.to_numpy()[onset + post[0]]) if len(post) else np.nan))
    r = pd.DataFrame(rows)
    r.to_csv(MET / "E23_rates.csv", index=False)
    med = r.groupby(["cond", "slope"]).rate.median().unstack("slope")
    print("median rate estimate (sigma units per task cycle):")
    print(med.to_string())
    rho = spearmanr(r.slope, r.rate, nan_policy="omit").statistic
    g2 = all(np.all(np.diff(med.loc[c].to_numpy()) > 0) for c in med.index)
    ratios = {c: med.loc[c, 0.002] / med.loc[c, 0.0005] for c in med.index}
    print(f"\nG1 Spearman rho {rho:.3f} -> {ok(rho >= 0.8)}")
    print(f"G2 median increases with slope in every condition -> {ok(g2)}")
    print("G3 ratio 0.002/0.0005 (true 4): " + ", ".join(f"{c} {v:.2f}" for c, v in ratios.items())
          + f" -> {ok(all(2 <= v <= 8 for v in ratios.values()))}")
    rho_c = {c: spearmanr(g.slope, g.rate, nan_policy='omit').statistic for c, g in r.groupby('cond')}
    print("(within-condition rho: " + ", ".join(f"{c} {v:.3f}" for c, v in rho_c.items()) + ")")


if __name__ == "__main__":
    main()
