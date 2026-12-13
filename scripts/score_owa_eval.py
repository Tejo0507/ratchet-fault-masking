from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from run_score_owa import CSV, MODES, SEEDS, SOURCES, calib_mask

MET = REPO / "results" / "metrics"
SLOW = (0.80, 1.01)


def e1f1() -> pd.DataFrame:
    lab = pd.read_csv(CSV / "E1f1_mid" / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    slow = ((lab.time_key >= SLOW[0]) & (lab.time_key < SLOW[1]) & (lab.label != 1)).to_numpy()
    first1 = int(np.flatnonzero(l1)[0])
    rows = []

    def add(src, system, seed, al):
        hit = np.flatnonzero(al & l1)
        rows.append(dict(detector=src, system=system, seed=seed, fa_per_1000=1000 * al[l0].mean(),
                         detected=int(len(hit) > 0), delay=float(hit[0] - first1) if len(hit) else np.nan,
                         slow_alarm_rate=al[slow].mean()))

    for src, (exp, pat, det) in SOURCES["E1f1"].items():
        for seed in SEEDS:
            own = pd.read_csv(CSV / exp / pat.format(seed=0 if det else seed))
            add(src, "own_threshold", seed, own.alarm.to_numpy().astype(bool))
            for m in MODES:
                x = pd.read_csv(CSV / "E1f1_scoreowa" / f"sowa__{src}__{m}__seed{seed}.csv")
                add(src, m, seed, x.alarm.to_numpy().astype(bool))
    return pd.DataFrame(rows)


def kuka() -> pd.DataFrame:
    lab = pd.read_csv(CSV / "E4_kuka" / "labels.csv")
    task = lab.task_id.to_numpy()
    cal = calib_mask(task)
    healthy = (lab.phase == "healthy").to_numpy() & ~cal
    leak = (lab.phase == "leak").to_numpy()
    t_leak = lab.loc[leak, "time_key"].min()
    after = (lab.time_key >= t_leak).to_numpy()
    rows = []

    def add(src, system, seed, al):
        post = np.flatnonzero(al & after)
        rows.append(dict(detector=src, system=system, seed=seed, n_healthy=int(healthy.sum()),
                         fa_per_1000=1000 * al[healthy].mean(), leak_alarms=int(al[leak].sum()),
                         delay_h=float(lab.time_key.iloc[post[0]] - t_leak) if len(post) else np.nan))

    for src, (exp, pat, _) in SOURCES["E4"].items():
        for seed in SEEDS:
            own = pd.read_csv(CSV / exp / pat.format(seed=seed))
            add(src, "own_threshold", seed, own.alarm.to_numpy().astype(bool))
            for m in MODES:
                x = pd.read_csv(CSV / "E4_scoreowa" / f"sowa__{src}__{m}__seed{seed}.csv")
                add(src, m, seed, x.alarm.to_numpy().astype(bool))
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 200)
    r = e1f1()
    r.to_csv(MET / "E6S_e1f1_per_run.csv", index=False)
    g = r.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"), missed=("detected", lambda v: int((v == 0).sum())),
                                             delay=("delay", "median"), slow_rate=("slow_alarm_rate", "mean")).round(3)
    print("ME-AD family 1: FA per 1000 label-0 cycles, seeds missing the label-1 wear (of 5), median delay, slow-phase alarm rate")
    print(g.unstack("system").to_string())
    own, one, sym = (g.xs(s, level="system") for s in ("own_threshold", "oneway", "symmetric"))
    n1 = int((one.fa < own.fa).sum())
    print(f"\nH1: oneway FA < own threshold FA for {n1}/{len(one)} detectors (need >= 7) -> "
          f"{'SUPPORTED' if n1 >= 7 else 'NOT SUPPORTED'}")
    h2 = (one.missed <= own.missed)
    print(f"H2: oneway misses no more seeds than own threshold for {int(h2.sum())}/{len(h2)} detectors -> "
          f"{'SUPPORTED' if h2.all() else 'NOT SUPPORTED: ' + ', '.join(h2.index[~h2])}")
    h3 = (one.slow_rate >= sym.slow_rate)
    print(f"H3: oneway slow-phase alarm rate >= symmetric for {int(h3.sum())}/{len(h3)} detectors -> "
          f"{'SUPPORTED' if h3.all() else 'NOT SUPPORTED: ' + ', '.join(h3.index[~h3])}")

    k = kuka()
    k.to_csv(MET / "E6S_kuka_per_run.csv", index=False)
    s = k.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"),
                                             seeds_detect=("leak_alarms", lambda v: int((v > 0).sum())),
                                             delay_h=("delay_h", "mean")).round(2)
    print("\nKUKA E4: FA per 1000 healthy cycles (calibration cycles excluded), seeds detecting the leak (of 5), mean delay (h)")
    print(s.unstack("system").to_string())
    ok = True
    for d in SOURCES["E4"]:
        o, w = s.loc[(d, "oneway")], s.loc[(d, "own_threshold")]
        ok &= bool(o.seeds_detect == 5 and o.fa < w.fa)
    print(f"\nH4: KUKA oneway detects 5/5 with fewer FA than own threshold for AE and iforest -> "
          f"{'SUPPORTED' if ok else 'NOT SUPPORTED'}")


if __name__ == "__main__":
    main()
