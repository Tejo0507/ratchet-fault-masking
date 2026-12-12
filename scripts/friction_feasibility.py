from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.data import me_ad

EPS = 0.02


def fit_cycle(x: np.ndarray, names: list[str]) -> np.ndarray:
    out = []
    for j in range(1, 7):
        q = x[:, names.index(f"dq{j}_velocity")]
        a = x[:, names.index(f"ddq{j}_acceleration")]
        t = x[:, names.index(f"tau{j}_torque")]
        m = x[:, names.index(f"tau_mat{j}_model")]
        A = np.c_[np.tanh(q / EPS), q, a, m, np.ones_like(q)]
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
        out += [coef[0], coef[1], np.mean(np.abs(t)), np.sqrt(np.mean((t - A @ coef) ** 2))]
    return np.asarray(out)


def main():
    ops = sys.argv[1:] or ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"]
    cyc = me_ad.load_stream(ops=ops, channels="all", n_train=20)
    names = cyc[0].meta["channel_names"]
    rows = []
    for c in cyc:
        f = fit_cycle(c.signals, names)
        rows.append([c.meta["op"], c.meta["j"], c.meta["time_key"], c.meta["split"], c.label] + list(f))
    cols = ["op", "j", "t", "split", "label"] + [f"{k}{j}" for j in range(1, 7) for k in ("c", "v", "abs", "res")]
    df = pd.DataFrame(rows, columns=cols)
    out = REPO / "results" / "friction_feasibility_me_ad.csv"
    df.to_csv(out, index=False)
    feats = [c for c in cols[5:]]
    z = df.copy()
    for op, g in df.groupby("op"):
        ref = g[g.split == "calib"][feats]
        z.loc[g.index, feats] = (g[feats] - ref.mean()) / (ref.std() + 1e-9)
    z["bin"] = pd.cut(z.t, [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 1.0])
    pd.set_option("display.width", 250)
    print(z.groupby("bin", observed=True)[[f"{k}{j}" for j in (2, 3, 5) for k in ("c", "v", "abs", "res")]].median().round(2))


if __name__ == "__main__":
    main()
