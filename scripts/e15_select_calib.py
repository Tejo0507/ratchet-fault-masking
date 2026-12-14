from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.oneway import OneWayMonitor

CANDS = {"C0": "mbb", "C1": "est", "C2": "est_pw", "C3": "est_sb", "C4": "est_sieve"}
PHIS, NS, SEEDS, HORIZON, BETA = (0.0, 0.5, 0.9), (45, 326, 2000), range(40), 1000, 0.05


def ar1(n, phi, rng):
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(0, np.sqrt(1 - phi ** 2), n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x[:, None]


def one(args):
    phi, n, seed = args
    rng = np.random.default_rng([int(phi * 10), n, seed])
    cal, x = ar1(n, phi, rng), ar1(HORIZON, phi, rng)
    out = []
    for name, calib in CANDS.items():
        m = OneWayMonitor(mode="ratchet2", n_boot=100, seed=seed, calib=calib)
        m.fit(cal, np.zeros(n, int), HORIZON)
        al = m.run(x, np.zeros(HORIZON, int))[1]
        out.append(dict(phi=phi, n=n, seed=seed, cand=name, alarm=int(al.sum() > 0),
                        h_slow=float(m.h_ch[-1]), block=m.block))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    jobs = [(p, n, s) for p in PHIS for n in NS for s in SEEDS]
    with Pool(a.procs) as pool:
        rows = [r for rs in pool.map(one, jobs, chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "metrics" / f"E15_calib_select{'_round2' if 'C4' in CANDS else ''}.csv", index=False)
    pd.set_option("display.width", 200)
    tab = df.groupby(["cand", "phi", "n"]).agg(fa=("alarm", "mean"), h_slow=("h_slow", "mean"),
                                               block=("block", "median")).reset_index()
    print(tab.pivot_table(index=["phi", "n"], columns="cand", values="fa").round(3).to_string())
    print(tab.pivot_table(index=["phi", "n"], columns="cand", values="block").to_string())
    keep = ~((tab.phi == 0.9) & (tab.n == 45))
    worst = tab[keep].groupby("cand").fa.max() - BETA
    hs = tab[keep].groupby("cand").h_slow.mean()
    print("\nworst-case excess over beta (excluding phi 0.9, n 45):")
    print(pd.DataFrame({"worst_excess": worst.round(3), "mean_h_slow": hs.round(2)}).to_string())
    best = worst.min()
    tied = worst[worst <= best + 0.025].index
    choice = hs.loc[tied].idxmin()
    print(f"\nSelected: {choice} ({CANDS[choice]})")


if __name__ == "__main__":
    main()
