from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.oneway import PeerContrast, monitor_for

CACHE = REPO / "results" / "cache_owa"
RUNS = {
    "me_ad_f1": ("me_ad_f1_dissipation.npz", "E29_meadf1_sweep"),
    "me_ad_f2": ("me_ad_f2_dissipation.npz", "E29_meadf2_sweep"),
}


def load(dataset: str):
    z = np.load(CACHE / RUNS[dataset][0])
    h_fit, t_fit, h_str, t_str, cid = z["h_fit"], z["t_fit"], z["h_str"], z["t_str"], z["cid"]
    pc = PeerContrast().fit(h_fit, t_fit)
    h_fit = np.hstack([h_fit, pc.transform(h_fit, t_fit)])
    h_str = np.hstack([h_str, pc.transform(h_str, t_str)])
    return h_fit, t_fit, h_str, t_str, cid


def fitted_monitor(h_fit, t_fit, h_str, t_str, seed: int):
    mon = monitor_for("ratchet2", seed)
    mon.r2_rearm = "all"
    mon.fit(h_fit, t_fit, horizon=len(h_str), task_stream=t_str)
    return mon


def trace_r2(mon, h_str, t_str):
    task = np.asarray(t_str)
    z = np.empty((len(h_str), len(mon.cols)))
    for t in np.unique(task):
        m = task == t
        z[m] = mon._z(h_str[m], t)
    assert mon.r2_floor is None and mon.r2_floor_z is None
    a = np.array([2.0 / (s + 1.0) for s in mon.r2_spans])
    sdc = np.sqrt(a / (2 - a))
    n, m = z.shape
    state, alarm = {}, np.zeros(n, int)
    SM = np.full((n, len(a), m), np.nan)
    R = np.full((n, m), np.nan)
    Z = np.full((n, m), np.nan)
    SC = np.full(n, np.nan)
    ACOL = np.full(n, -1)
    for i in range(n):
        t = task[i]
        zi = np.nan_to_num(z[i], nan=0.0)
        st = state.get(t)
        if st is None:
            known = t in mon.mu
            st = {"sm": np.zeros((len(a), m)) if known else np.tile(zi, (len(a), 1)),
                  "r": np.zeros(m), "burn": 0 if known else mon.span, "zoff": np.zeros(m)}
            state[t] = st
        zi = zi - st["zoff"]
        st["sm"] = (1 - a)[:, None] * st["sm"] + a[:, None] * zi
        if st["burn"] > 0:
            st["burn"] -= 1
            if st["burn"] == 0:
                st["zoff"] = st["zoff"] + st["sm"][1]
                st["sm"][:] = 0.0
                st["r"][:] = 0.0
            continue
        st["r"] = np.minimum(st["r"], st["sm"][-1])
        S = np.max((st["sm"] - st["r"]) / sdc[:, None], axis=1)
        s = float(np.max(S / mon.h_ch))
        Z[i], SM[i], R[i], SC[i] = zi, st["sm"], st["r"], s
        if s > 1.0:
            alarm[i] = 1
            V = ((st["sm"] - st["r"]) / sdc[:, None]) / mon.h_ch[:, None]
            ACOL[i] = int(mon.cols[int(np.argmax(V.max(axis=0)))])
            st["r"] = st["sm"][1].copy()
            st["sm"][:] = st["sm"][1].copy()
    return {"z": Z, "sm": SM, "r": R, "score": SC, "alarm": alarm, "alarm_col": ACOL,
            "sdc": sdc, "h_ch": mon.h_ch.copy(), "cols": mon.cols.copy()}


def check(dataset: str, seed: int, tr: dict) -> int:
    f = REPO / "results" / "csv" / RUNS[dataset][1] / f"owa__phys__ratchet2_aug_c1__seed{seed}.csv"
    frozen = pd.read_csv(f)
    same = int((frozen["alarm"].to_numpy() == tr["alarm"]).all())
    cols = int((frozen["alarm_col"].to_numpy() == tr["alarm_col"]).all())
    print(f"{dataset} seed {seed}: replay alarms {tr['alarm'].sum()}, frozen {frozen['alarm'].sum()}, "
          f"identical alarms {bool(same)}, identical alarm columns {bool(cols)}  ({f.name})")
    return same and cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="me_ad_f1", choices=list(RUNS))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    h_fit, t_fit, h_str, t_str, _ = load(a.dataset)
    mon = fitted_monitor(h_fit, t_fit, h_str, t_str, a.seed)
    return 0 if check(a.dataset, a.seed, trace_r2(mon, h_str, t_str)) else 1


if __name__ == "__main__":
    sys.exit(main())
