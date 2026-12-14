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

CANDS = {"C0": ("mbb", False), "C2": ("est_pw", False), "P0": ("mbb", True),
         "P1": ("est", True), "P2": ("est_pw", True)}
K, NCAL, BLOCK_LEN, PHIS, SEEDS, BETA = 8, 45, 125, (0.0, 0.5, 0.9), range(40), 0.05


def ar1(n, phi, rng):
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(0, np.sqrt(1 - phi ** 2), n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def one(args):
    phi, seed = args
    rng = np.random.default_rng([int(phi * 10), 7, seed])
    mu, sd = rng.normal(0, 3, K), rng.uniform(0.5, 2.0, K)
    cal, tcal, st, tst = [], [], [], []
    for k in range(K):
        x = mu[k] + sd[k] * ar1(NCAL + BLOCK_LEN, phi, rng)
        cal.append(x[:NCAL]); tcal.append(np.full(NCAL, k))
        st.append(x[NCAL:]); tst.append(np.full(BLOCK_LEN, k))
    cal, tcal = np.concatenate(cal)[:, None], np.concatenate(tcal)
    st, tst = np.concatenate(st)[:, None], np.concatenate(tst)
    out = []
    for name, (calib, pooled) in CANDS.items():
        m = OneWayMonitor(mode="ratchet2", n_boot=100, seed=seed, calib=calib, calib_pool=pooled)
        m.fit(cal, tcal, len(st), tst)
        al = m.run(st, tst)[1]
        out.append(dict(phi=phi, seed=seed, cand=name, alarm=int(al.sum() > 0), h_slow=float(m.h_ch[-1]),
                        block=m.block))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        rows = [r for rs in p.map(one, [(ph, s) for ph in PHIS for s in SEEDS], chunksize=4) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "metrics" / "E18_calib_select.csv", index=False)
    tab = df.groupby(["cand", "phi"]).agg(fa=("alarm", "mean"), h_slow=("h_slow", "mean"),
                                          block=("block", "median")).reset_index()
    print(tab.pivot_table(index="phi", columns="cand", values="fa").round(3).to_string())
    print(tab.pivot_table(index="phi", columns="cand", values="block").to_string())
    worst = tab.groupby("cand").fa.max()
    hs = tab.groupby("cand").h_slow.mean()
    print(pd.DataFrame({"worst_fa": worst.round(3), "mean_h_slow": hs.round(2)}).to_string())
    best = (worst - BETA).min()
    tied = worst[(worst - BETA) <= best + 0.025].index
    choice = hs.loc[tied].idxmin()
    print(f"\nSelected: {choice} {CANDS[choice]}; worst-case FA {worst[choice]:.3f} -> "
          f"{'stage 2 runs' if worst[choice] <= 0.20 else 'STOP (worst-case FA > 0.20)'}")


if __name__ == "__main__":
    main()
