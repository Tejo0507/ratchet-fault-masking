from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from fmask.data.common import Cycle, StreamData, cache_root, data_root

RAW = data_root() / "bearing_raw" / "nasa_ims" / "extracted"
CACHE = cache_root() / "bearing_ims"
FS = 20480
N_SUB = 20
SUB = 1024
FEATS = ["rms", "kurt", "skew", "crest"]

SETS = {"1": ("1st_test", 8), "2": ("2nd_test", 4), "3": ("4th_test/txt", 4)}
BEARINGS = {"S1B3": ("1", [4, 5]), "S1B4": ("1", [6, 7]), "S2B1": ("2", [0]), "S3B3": ("3", [2])}

TRAIN_FRAC, CALIB_FRAC = 0.30, 0.15
SIGMA_K = 3.0
PERSIST = 5
FINAL_N = 50
RAMP_FEATURE = "rms"


def set_dir(s: str) -> Path:
    return RAW / SETS[s][0]


def list_files(s: str) -> list[Path]:
    d = set_dir(s)
    fs = [p for p in d.iterdir() if p.is_file() and p.name.count(".") == 5]
    return sorted(fs, key=lambda p: p.name)


def read_snapshot(path: Path, ncol: int) -> np.ndarray:
    import pandas as pd
    x = pd.read_csv(path, sep=r"\s+", header=None, engine="c", dtype=np.float64).to_numpy()
    if x.ndim != 2 or x.shape[1] != ncol:
        raise ValueError(f"{path.name}: shape {x.shape}, expected (*, {ncol})")
    return x


def sub_features(x: np.ndarray) -> np.ndarray:
    x = x[: N_SUB * SUB] - x.mean()
    w = x.reshape(N_SUB, SUB)
    mu = w.mean(1, keepdims=True)
    c = w - mu
    m2 = (c ** 2).mean(1)
    m3 = (c ** 3).mean(1)
    m4 = (c ** 4).mean(1)
    rms = np.sqrt((w ** 2).mean(1))
    kurt = m4 / np.maximum(m2, 1e-12) ** 2
    skew = m3 / np.maximum(m2, 1e-12) ** 1.5
    crest = np.abs(w).max(1) / np.maximum(rms, 1e-12)
    return np.stack([rms, kurt, skew, crest], 1)


def snapshot_hi(x: np.ndarray) -> tuple[float, float]:
    x = x - x.mean()
    m2 = (x ** 2).mean()
    return float(np.sqrt(m2)), float((x ** 4).mean() / max(m2, 1e-12) ** 2)


def cmd_parse(a):
    CACHE.mkdir(parents=True, exist_ok=True)
    for s in a.sets:
        out = CACHE / f"set{s}.npz"
        if out.exists() and not a.force:
            print(f"set {s}: cached {out}")
            continue
        files = list_files(s)
        ncol = SETS[s][1]
        F = np.zeros((len(files), N_SUB, ncol, len(FEATS)), np.float32)
        HI = np.zeros((len(files), ncol, 2), np.float64)
        nrows = np.zeros(len(files), np.int64)
        for i, p in enumerate(files):
            x = read_snapshot(p, ncol)
            nrows[i] = len(x)
            for c in range(ncol):
                F[i, :, c] = sub_features(x[:, c])
                HI[i, c] = snapshot_hi(x[:, c])
            if i % 200 == 0:
                print(f"set {s}: {i}/{len(files)}", flush=True)
        names = np.array([p.name for p in files])
        np.savez(out, feats=F, hi=HI, names=names, nrows=nrows)
        print(f"set {s}: {len(files)} files, rows min {nrows.min()} max {nrows.max()} -> {out}")


def load_set(s: str) -> dict:
    z = np.load(CACHE / f"set{s}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def phases(bearing: str) -> dict:
    s, cols = BEARINGS[bearing]
    z = load_set(s)
    hi = z["hi"][:, cols, 0].mean(1)
    n = len(hi)
    n_tr = int(round(TRAIN_FRAC * n))
    n_ca = int(round((TRAIN_FRAC + CALIB_FRAC) * n)) - n_tr
    s0 = n_tr + n_ca
    base = hi[:s0]
    mu, sd = float(base.mean()), float(base.std(ddof=1))
    above = hi > mu + SIGMA_K * sd
    t_d = None
    for t in range(s0, n - PERSIST + 1):
        if above[t:t + PERSIST].all():
            t_d = t
            break
    t_f = n - FINAL_N
    labels = np.zeros(n, int)
    if t_d is not None and t_d < t_f:
        labels[t_d:t_f] = -1
    labels[t_f:] = 1
    return dict(bearing=bearing, set=s, cols=cols, n=n, n_train=n_tr, n_calib=n_ca, stream_start=s0,
                mu=mu, sd=sd, thr=mu + SIGMA_K * sd, t_d=t_d, t_f=t_f, hi=hi, labels=labels,
                names=z["names"])


def channel_names(bearing: str) -> list[str]:
    s, cols = BEARINGS[bearing]
    return [f"ch{c + 1}_{f}" for c in cols for f in FEATS]


def ramp_channels(bearing: str) -> list[int]:
    return [i for i, nm in enumerate(channel_names(bearing)) if nm.endswith("_" + RAMP_FEATURE)]


def load_bearing(bearing: str) -> StreamData:
    ph = phases(bearing)
    s, cols = BEARINGS[bearing]
    F = load_set(s)["feats"][:, :, cols, :]
    X = F.reshape(F.shape[0], N_SUB, len(cols) * len(FEATS))
    cyc = []
    for i in range(ph["n"]):
        lab = int(ph["labels"][i]) if i >= ph["stream_start"] else 0
        cyc.append(Cycle(X[i].astype(np.float32), cycle_id=i, task_id=0, label=lab, order=i,
                         meta={"file": str(ph["names"][i]), "time_key": i / (ph["n"] - 1),
                               "hi_rms": float(ph["hi"][i])}))
    a, b = ph["n_train"], ph["stream_start"]
    return StreamData.from_parts(bearing, cyc[:a], cyc[a:b], cyc[b:], channel_names(bearing),
                                 t_d=ph["t_d"], t_f=ph["t_f"], stream_start=b)


def cmd_labels(a):
    for b in BEARINGS:
        p = phases(b)
        td = p["t_d"]
        print(f"{b}: n={p['n']} train={p['n_train']} calib={p['n_calib']} stream_start={p['stream_start']} "
              f"mu={p['mu']:.4f} sd={p['sd']:.4f} thr={p['thr']:.4f} t_d={td} t_f={p['t_f']} "
              f"n_ref={(td if td is not None and td < p['t_f'] else p['t_f']) - p['stream_start']} "
              f"n_slow={(p['t_f'] - td) if td is not None and td < p['t_f'] else 0} "
              f"hi_end={p['hi'][-5:].mean():.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("parse")
    p.add_argument("--sets", nargs="+", default=list(SETS))
    p.add_argument("--force", action="store_true")
    sp.add_parser("labels")
    a = ap.parse_args(argv)
    {"parse": cmd_parse, "labels": cmd_labels}[a.cmd](a)


if __name__ == "__main__":
    main()
