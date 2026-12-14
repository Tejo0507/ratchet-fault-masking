from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fmask.oneway import OneWayMonitor

ONSETS = (200, 400, 800)
SLOPES = (0.002, 0.005, 0.01, 0.02)
REPS = 40
NAMES = ["C0", "C1", "C2", "C3"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng0 = np.random.default_rng(2025)
    cal = rng0.normal(0, 1, (400, 2))
    tc = np.zeros(400, int)
    rows = []
    for onset in ONSETS:
        n = onset + 2500
        mon = OneWayMonitor(mode="ratchet2", n_boot=100, seed=0).fit(cal, tc, n)
        for s in SLOPES:
            for rep in range(REPS):
                x = np.random.default_rng(10_000 * onset + 100 * rep + int(1e4 * s)).normal(0, 1, (n, 2))
                x[onset:, 0] += s * np.arange(n - onset)
                _, al = mon.run(x, np.zeros(n, int))
                post = np.flatnonzero(al[onset:])
                if not len(post):
                    continue
                est = mon.alarm_rates[onset + post[0]]
                rows.append(dict(onset=onset, slope=s, rep=rep, **dict(zip(NAMES, est))))
    r = pd.DataFrame(rows)
    med = r.groupby(["onset", "slope"])[NAMES].median()
    err = np.abs(np.log(med.div(med.index.get_level_values("slope"), axis=0)))
    pd.set_option("display.width", 200)
    print("median estimate / true slope:")
    print(med.div(med.index.get_level_values("slope"), axis=0).round(2).to_string())
    worst = err.max()
    print("\nworst-case |log(median/true)|:", worst.round(3).to_dict())
    best = worst.idxmin()
    if worst[best] > np.log(1.5):
        print(f"STOP: best {best} worst-case {worst[best]:.3f} > log 1.5 = {np.log(1.5):.3f}")
    else:
        print(f"SELECTED {best} (worst-case {worst[best]:.3f} <= {np.log(1.5):.3f})")


if __name__ == "__main__":
    main()
