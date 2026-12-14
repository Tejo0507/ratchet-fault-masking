from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
SLOW = (0.80, 1.01)


def evaluate(exp: str) -> pd.DataFrame:
    lab = pd.read_csv(CSV / "E1f1_mid" / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    slow = ((lab.time_key >= SLOW[0]) & (lab.time_key < SLOW[1]) & (lab.label != 1)).to_numpy()
    first1 = int(np.flatnonzero(l1)[0])
    rows = []
    for f in sorted((CSV / exp).glob("owa__phys__*__seed*.csv")):
        x = pd.read_csv(f)
        if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
            raise ValueError(f"{f}: rows do not match E1f1_mid/labels.csv")
        al = x.alarm.to_numpy().astype(bool)
        hit = np.flatnonzero(al & l1)
        rows.append(dict(exp=exp, mode=x.strategy.iloc[0], seed=int(x.seed.iloc[0]),
                         fa_per_1000=1000 * al[l0].mean(), detected=int(len(hit) > 0),
                         delay=float(hit[0] - first1) if len(hit) else np.nan,
                         slow_alarm_rate=al[slow].mean()))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    exps = sys.argv[1:] or ["E1f1_owa_repro"]
    r = pd.concat([evaluate(e) for e in exps])
    r.to_csv(MET / "E1f1_phys_per_run.csv", index=False)
    g = r.groupby(["exp", "mode"]).agg(fa_mean=("fa_per_1000", "mean"), fa_sd=("fa_per_1000", "std"),
                                       missed=("detected", lambda v: int((v == 0).sum())),
                                       delay_median=("delay", "median"), slow_rate=("slow_alarm_rate", "mean"))
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
