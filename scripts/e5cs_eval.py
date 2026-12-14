from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
sys.path.insert(0, str(REPO / "scripts"))
from e4t_eval import evaluate as kuka_eval

MODES = ["oneway", "oneway_slow", "frozen", "symmetric", "cusum", "coxstuart", "coxstuart_w200"]


def e2lf() -> pd.DataFrame:
    rows = []
    for d in sorted((CSV / "E2LF_ramp").iterdir()):
        if not d.is_dir():
            continue
        cond, slope = d.name.split("_s")
        lab = pd.read_csv(d / "labels.csv")
        onset = int(lab.loc[lab.label == 1, "order"].min())
        for f in sorted(d.glob("owa__phys__*__seed*.csv")):
            x = pd.read_csv(f)
            if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
                raise ValueError(f"{f}: rows do not match labels.csv")
            al = x.alarm.to_numpy()
            post = np.flatnonzero(al[onset:])
            rows.append(dict(cond=cond, slope=float(slope), mode=x.strategy.iloc[0], seed=int(x.seed.iloc[0]),
                             pre_alarms=int(al[:onset].sum()), detected=int(len(post) > 0),
                             delay=float(post[0]) if len(post) else np.nan))
    return pd.DataFrame(rows)


def main():
    r = e2lf()
    r.to_csv(MET / "E5CS_e2lf_per_run.csv", index=False)
    r = r[r["mode"].isin(MODES)]
    g = r.groupby(["cond", "slope", "mode"]).agg(runs=("seed", "size"), detected=("detected", "sum"),
                                                 median_delay=("delay", "median"),
                                                 runs_with_pre_alarm=("pre_alarms", lambda v: int((v > 0).sum())))
    print("E2LF (voraus friction ramps, onset at cycle 120, 1200 cycles after onset)")
    print(g.unstack("mode").to_string())

    one = g.xs("oneway", level="mode")
    cs = g.xs("coxstuart", level="mode")
    cs1_det = bool((cs.detected <= one.detected).all())
    both = (cs.detected >= 5) & (one.detected >= 5)
    cs1_delay = bool((cs.median_delay[both] > one.median_delay[both]).all())
    print(f"\nCS1: Cox-Stuart detects no more than one-way in every cell: {cs1_det}; "
          f"longer median delay in all {int(both.sum())} cells where both detect >= 5/10: {cs1_delay}"
          f" -> {'CONFIRMED' if cs1_det and cs1_delay else 'NOT CONFIRMED'}")
    clean = int((r[r['mode'] == 'coxstuart'].pre_alarms == 0).sum())
    n_cs = int((r['mode'] == 'coxstuart').sum())
    print(f"CS2: Cox-Stuart runs without pre-onset alarm: {clean}/{n_cs} (need >= 76/80) -> "
          f"{'CONFIRMED' if clean >= 76 else 'NOT CONFIRMED'}")

    k = pd.concat([kuka_eval("E5CS_kuka_owa"), kuka_eval("E4_kuka_owa")])
    k.to_csv(MET / "E5CS_kuka_per_run.csv", index=False)
    s = k.groupby(["exp", "mode"]).agg(fa_mean=("fa_per_1000", "mean"), fa_max=("fa_per_1000", "max"),
                                       seeds_detect=("leak_alarms", lambda v: int((v > 0).sum())),
                                       delay_h=("delay_h", "mean")).round(2)
    print("\nKUKA E4 (filtered), 5 seeds\n" + s.to_string())
    c = k[(k.exp == "E5CS_kuka_owa") & (k["mode"] == "coxstuart")]
    o = k[(k.exp == "E4_kuka_owa") & (k["mode"] == "oneway")]
    det = int((c.leak_alarms > 0).sum())
    print(f"\nCS3: Cox-Stuart detects the leak in {det}/{len(c)} seeds -> "
          f"{'CONFIRMED' if det == len(c) == 5 else 'NOT CONFIRMED'}")
    print(f"CS4: healthy FA/1000 Cox-Stuart {c.fa_per_1000.mean():.2f} vs one-way {o.fa_per_1000.mean():.2f} -> "
          f"{'CONFIRMED' if c.fa_per_1000.mean() > o.fa_per_1000.mean() else 'NOT CONFIRMED'}")


if __name__ == "__main__":
    main()
