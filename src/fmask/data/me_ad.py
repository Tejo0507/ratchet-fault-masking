from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import Cycle, StreamData, data_root, renumber

OPS = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103",
       "2000", "2100", "2200", "2300", "2400", "2500", "3000", "3100"]
TASK_ID = {op: i for i, op in enumerate(OPS)}
CAMPAIGN = {op: ("A" if op[0] == "1" else "B") for op in OPS}
README_TASK_OPS = {
    "Task1": OPS[0:4], "Task2": OPS[4:8], "Task3": ["3000", "3100"],
    "Task4": OPS[8:14], "Task7": ["3000", "3100"] + OPS[8:14],
}
T_SAMPLE = 0.003555
MOT_DIR = np.array([-1, -1, 1, 1, -1, -1], dtype=np.float32)
N_RAW_COLS = 36

_GROUPS = [("q", "position"), ("dq", "velocity"), ("ddq", "acceleration"),
           ("tau", "torque"), ("tau_mat", "model"), ("tau_ext", "ext")]
ALL_CHANNELS = [f"{g}{j}_{kind}" for g, kind in _GROUPS for j in range(1, 7)]
channel_names: list[str] = ALL_CHANNELS[:24]
control_channels: list[str] = ALL_CHANNELS[:18]
response_channels: list[str] = ALL_CHANNELS[18:24]
EXTRA_CONTROL = ALL_CHANNELS[24:30]
EXTRA_RESPONSE = ALL_CHANNELS[30:36]
TAU3 = ALL_CHANNELS.index("tau3_torque")

LABEL_SCHEMES = ("dataset", "progressive", "changepoint", "dataset_mid")
MID_LO, MID_HI = 0.50, 0.80
HEALTHY_END = 70
FAULTY_LAST = 50
CP_BIN = 100

_NAME_RE = re.compile(r"\((\d+)-(\d+)\)\.csv$")


def csv_root() -> Path:
    return data_root() / "me_ad" / "extracted" / "ME-AD" / "CSV"


def cache_dir() -> Path:
    p = Path(os.environ.get("FMASK_MEAD_CACHE",
                            str(data_root().parent / "cache" / "me_ad")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_files(op: str) -> list[tuple[str, int, int]]:
    out = []
    for f in sorted(os.listdir(csv_root() / f"{op}_CSV")):
        m = _NAME_RE.search(f)
        if m:
            out.append((f, int(m.group(1)), int(m.group(2))))
    return out


def _parse_op(op: str) -> str:
    import pandas as pd
    files = list_files(op)
    arrs, rows, pos = [], [], 0
    for j, (f, a, b) in enumerate(files):
        x = pd.read_csv(csv_root() / f"{op}_CSV" / f, header=None, dtype=np.float64,
                        engine="c").to_numpy()
        ok = x.ndim == 2 and x.shape[1] == N_RAW_COLS and np.isfinite(x).all()
        if x.ndim != 2 or x.shape[1] != N_RAW_COLS:
            x = np.zeros((0, N_RAW_COLS))
        x = x.astype(np.float32)
        arrs.append(x)
        rows.append((op, j, f, a, b, pos, x.shape[0], bool(ok)))
        pos += x.shape[0]
    np.save(cache_dir() / f"{op}.npy", np.concatenate(arrs, 0))
    pd.DataFrame(rows, columns=["op", "j", "file", "rec_start", "rec_end", "row_start",
                                "n_rows", "ok"]).to_parquet(cache_dir() / f"{op}_index.parquet")
    return op


def build_cache(ops: Sequence[str] = OPS, workers: int = 4, force: bool = False) -> None:
    todo = [op for op in ops if force or not (cache_dir() / f"{op}_index.parquet").exists()]
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            for op in ex.map(_parse_op, todo):
                print("parsed", op, flush=True)
    build_summary(force=force or bool(todo))


def _raw(op: str) -> np.ndarray:
    return np.load(cache_dir() / f"{op}.npy", mmap_mode="r")


def _index(op: str):
    import pandas as pd
    p = cache_dir() / f"{op}_index.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m fmask.data.me_ad build`")
    return pd.read_parquet(p)


def clean_rows(x: np.ndarray, acc_threshold: float = 200.0, safety_window: int = 50,
               n_edge: int = 25) -> np.ndarray:
    n = x.shape[0] - 4
    if n <= 2 * n_edge:
        return np.zeros(0, dtype=int)
    bad = np.zeros(n, bool)
    hit = np.nonzero((np.abs(x[2:-2, 12:18]) > acc_threshold).any(1))[0]
    for i in hit:
        bad[max(0, i - safety_window + 1): i + safety_window] = True
    bad[:n_edge] = True
    bad[n - n_edge:] = True
    return np.nonzero(~bad)[0] + 2


def _cycle_array(raw_op: np.ndarray, row_start: int, n_rows: int, clean: bool,
                 cols: np.ndarray) -> tuple[np.ndarray, int]:
    x = np.asarray(raw_op[row_start:row_start + n_rows])
    keep = clean_rows(x) if clean else np.arange(x.shape[0])
    y = x[keep][:, cols].astype(np.float32)
    tau_cols = (cols >= 18) & (cols < 24)
    if tau_cols.any():
        y[:, tau_cols] *= MOT_DIR[cols[tau_cols] - 18]
    return y, x.shape[0] - len(keep)


def build_summary(force: bool = False):
    import pandas as pd
    p = cache_dir() / "summary.parquet"
    if p.exists() and not force:
        return pd.read_parquet(p)
    parts = []
    for op in OPS:
        idx = _index(op)
        raw = _raw(op)
        rms, mean3, n_kept = [], [], []
        for rs, nr in zip(idx.row_start, idx.n_rows):
            y, dropped = _cycle_array(raw, int(rs), int(nr), True, np.array([TAU3]))
            t = y[:, 0].astype(np.float64)
            rms.append(np.sqrt(np.mean(t ** 2)) if len(t) else np.nan)
            mean3.append(t.mean() if len(t) else np.nan)
            n_kept.append(len(t))
        idx = idx.copy()
        idx["tau3_rms"] = rms
        idx["tau3_mean"] = mean3
        idx["n_kept"] = n_kept
        parts.append(idx)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(p)
    return df


def cycle_table(ops: Sequence[str] = OPS, order: str = "counter"):
    import pandas as pd
    df = pd.concat([_index(op) for op in OPS], ignore_index=True)
    camp_max = df.assign(c=df.op.map(CAMPAIGN)).groupby("c").rec_end.max()
    df["campaign"] = df.op.map(CAMPAIGN)
    df["time_key"] = df.rec_end / df.campaign.map(camp_max)
    df["n_files_op"] = df.groupby("op").j.transform("size")
    df["task_id"] = df.op.map(TASK_ID)
    s = build_summary()[["op", "j", "n_kept", "tau3_rms"]]
    df = df.merge(s, on=["op", "j"], how="left")
    med = df.groupby("op").n_rows.transform("median")
    df["bad"] = (df.n_kept < 0.5 * med) | (df.n_rows > 1.5 * med) | ~df.ok
    df = df[df.op.isin(list(ops))]
    if order == "counter":
        df = df.sort_values(["time_key", "task_id", "j"], kind="mergesort")
    elif order == "sequential":
        df = df.sort_values(["task_id", "j"], kind="mergesort")
    else:
        raise ValueError(order)
    return df.reset_index(drop=True)


def changepoint_onset(bin_size: int = CP_BIN) -> dict:
    t = cycle_table(OPS)
    t = t[~t.bad]
    h = t[t.j < HEALTHY_END].groupby("op").tau3_rms.agg(["mean", "std"])
    t["z"] = (t.tau3_rms - t.op.map(h["mean"])) / t.op.map(h["std"])
    t = t[(t.j >= HEALTHY_END) & np.isfinite(t.z)].reset_index(drop=True)
    nb = len(t) // bin_size
    z = np.array([np.median(t.z.values[i * bin_size:(i + 1) * bin_size]) for i in range(nb)])
    tk = np.array([t.time_key.values[i * bin_size] for i in range(nb)])
    best, k_best = np.inf, 1
    for k in range(1, nb):
        sse = ((z[:k] - z[:k].mean()) ** 2).sum() + ((z[k:] - z[k:].mean()) ** 2).sum()
        if sse < best:
            best, k_best = sse, k
    return {"time_key": float(tk[k_best]), "block": k_best, "n_blocks": nb,
            "z_before": float(z[:k_best].mean()), "z_after": float(z[k_best:].mean())}


def _labels(tab, split: np.ndarray, scheme: str) -> np.ndarray:
    lab = np.zeros(len(tab), dtype=int)
    st = split == "stream"
    healthy = tab.j.values < HEALTHY_END
    faulty = tab.j.values >= tab.n_files_op.values - FAULTY_LAST
    if scheme == "dataset":
        lab[st & ~healthy] = -1
        lab[st & faulty] = 1
    elif scheme == "progressive":
        lab[st & ~healthy] = 1
    elif scheme == "changepoint":
        on = changepoint_onset()["time_key"]
        lab[st & ~healthy & (tab.time_key.values >= on)] = 1
    elif scheme == "dataset_mid":
        tk = tab.time_key.values
        lab[st] = -1
        lab[st & (tk >= MID_LO) & (tk < MID_HI) & ~faulty] = 0
        lab[st & faulty] = 1
    else:
        raise ValueError(f"labels must be one of {LABEL_SCHEMES}")
    return lab


def _resolve_channels(channels) -> list[str]:
    if channels is None or channels == "default":
        return list(channel_names)
    if channels == "all":
        return list(ALL_CHANNELS)
    return list(channels)


def load_stream(ops: Sequence[str] | str = OPS, channels=None, n_train: int = 20,
                n_stream_healthy: int = 0, labels: str = "dataset", order: str = "counter",
                clean: bool = True, max_per_op: int | None = None,
                drop_bad: bool = True) -> list[Cycle]:
    if isinstance(ops, str):
        ops = README_TASK_OPS[ops] if ops in README_TASK_OPS else [ops]
    if not 0 < n_train <= HEALTHY_END - 1 or not 0 <= n_stream_healthy < HEALTHY_END:
        raise ValueError("bad n_train / n_stream_healthy")
    chans = _resolve_channels(channels)
    cols = np.array([ALL_CHANNELS.index(c) for c in chans])
    tab = cycle_table(ops, order)
    if max_per_op is not None:
        tab = tab[tab.j < max_per_op]
    if drop_bad:
        tab = tab[~tab.bad]
    tab = tab.reset_index(drop=True)
    j = tab.j.values
    calib_start = max(20, n_train)
    stream_start = HEALTHY_END - n_stream_healthy
    split = np.where(j < n_train, "train",
             np.where(j < calib_start, "unused",
              np.where(j < stream_start, "calib", "stream"))).astype(object)
    if calib_start >= stream_start:
        raise ValueError("calib split is empty")
    lab = _labels(tab, split, labels)
    raws = {op: _raw(op) for op in tab.op.unique()}
    out = []
    for i, r in enumerate(tab.itertuples(index=False)):
        x, dropped = _cycle_array(raws[r.op], int(r.row_start), int(r.n_rows), clean, cols)
        out.append(Cycle(x, i, int(r.task_id), int(lab[i]), i, {
            "op": r.op, "j": int(r.j), "file": r.file, "rec_start": int(r.rec_start),
            "rec_end": int(r.rec_end), "time_key": float(r.time_key), "campaign": r.campaign,
            "split": split[i], "n_rows_raw": int(r.n_rows), "n_dropped": int(dropped),
            "label_scheme": labels, "channel_names": chans}))
    return out


def load_split(name: str = "me_ad", **kwargs) -> StreamData:
    cs = load_stream(**kwargs)
    chans = cs[0].meta["channel_names"] if cs else _resolve_channels(kwargs.get("channels"))
    part = {k: [c for c in cs if c.meta["split"] == k] for k in ("train", "calib", "stream")}
    ctrl = [c for c in chans if c in control_channels + EXTRA_CONTROL]
    resp = [c for c in chans if c in response_channels + EXTRA_RESPONSE]
    return StreamData.from_parts(name, part["train"], part["calib"], part["stream"], chans,
                                 control_channels=ctrl, response_channels=resp,
                                 labels=kwargs.get("labels", "dataset"))


def train_cycles(**kw) -> list[Cycle]:
    return load_split(**kw).train


def calib_cycles(**kw) -> list[Cycle]:
    return load_split(**kw).calib


def stream_cycles(**kw) -> list[Cycle]:
    return load_split(**kw).stream


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_cache(force="--force" in sys.argv)
        print("cache ready:", cache_dir())
