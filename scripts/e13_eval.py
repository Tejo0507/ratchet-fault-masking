from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
SLOW = (0.80, 1.01)
FROZEN_AE_FA = 181.0


def phys(exp: str, labels_exp: str = "E1f2_mid") -> pd.DataFrame:
    lab = pd.read_csv(CSV / labels_exp / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    slow = ((lab.time_key >= SLOW[0]) & (lab.time_key < SLOW[1]) & (lab.label != 1)).to_numpy()
    first1 = int(np.flatnonzero(l1)[0])
    rows = []
    for f in sorted((CSV / exp).glob("owa__phys__*__seed*.csv")):
        x = pd.read_csv(f)
        if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
            raise ValueError(f"{f}: rows do not match {labels_exp}/labels.csv")
        al = x.alarm.to_numpy().astype(bool)
        hit = np.flatnonzero(al & l1)
        rows.append(dict(exp=exp, mode=x.strategy.iloc[0], seed=int(x.seed.iloc[0]),
                         fa_per_1000=1000 * al[l0].mean(), detected=int(len(hit) > 0),
                         delay=float(hit[0] - first1) if len(hit) else np.nan,
                         final_alarm_rate=al[l1].mean(), slow_alarm_rate=al[slow].mean()))
    return pd.DataFrame(rows)


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    r = pd.concat([phys("E13_meadf2_owa"), phys("E13_meadf2_peer")])
    r.to_csv(MET / "E13_per_run.csv", index=False)
    g = r.groupby("mode").agg(fa=("fa_per_1000", "mean"), detected=("detected", "sum"), delay=("delay", "median"),
                              final_rate=("final_alarm_rate", "mean"), slow_rate=("slow_alarm_rate", "mean"))
    print("ME-AD family 2 physics indicators (5 seeds)")
    print(g.round(3).to_string())
    o, p = r[r["mode"] == "oneway"], r[r["mode"] == "oneway_peer"]
    print(f"\nF1: RATCHET detects {int(o.detected.sum())}/5 -> {ok(o.detected.sum() == 5)}")
    print(f"F2: RATCHET FA/1000 {o.fa_per_1000.mean():.2f} (<= 10) -> {ok(o.fa_per_1000.mean() <= 10)}")
    print(f"F3: RATCHET-P detects {int(p.detected.sum())}/5 -> {ok(p.detected.sum() == 5)}")
    print(f"F4: RATCHET FA/1000 {o.fa_per_1000.mean():.2f} vs frozen AE own threshold {FROZEN_AE_FA} -> "
          f"{ok(o.fa_per_1000.mean() < FROZEN_AE_FA)}")


if __name__ == "__main__":
    main()
