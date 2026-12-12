from __future__ import annotations

import hashlib
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .common import Cycle, StreamData, data_root, renumber

JOINTS = (2, 3)
SPEEDS = (10, 50, 100)
TAGS = [f"{j}_{s}" for j in JOINTS for s in SPEEDS]
TASK_NAMES = [f"J{j}@{s}" for j in JOINTS for s in SPEEDS]
CHANNEL_NAMES = ["env_curr_J2", "env_curr_J3",
                 "env_acc_J2x", "env_acc_J2y", "env_acc_J2z",
                 "env_acc_J3x", "env_acc_J3y", "env_acc_J3z"]
INDICATOR_NAMES = ["rms_current", "log_vib_rms", "log_highband_energy"]

TEMP_MIN_J3 = 39.5
WIN, HOP = 50, 10
TRAIN_END = datetime(2022, 11, 10)
CALIB_END = datetime(2022, 11, 24)
PHASES = [("healthy", datetime(2023, 1, 19, 19, 13)),
          ("leak", datetime(2023, 4, 20, 16, 32)),
          ("drain_partial", datetime(2023, 4, 24, 13, 0)),
          ("drain_full", datetime(2023, 4, 26, 13, 15)),
          ("crash", None)]
PHASE_NAMES = [p for p, _ in PHASES]
_MONTHS = {m: i + 1 for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
_EPS = 1e-30


def extracted_dir() -> Path:
    return data_root() / "kuka_awt" / "extracted"


def cache_dir() -> Path:
    p = Path(os.environ.get("FMASK_KUKA_CACHE", str(data_root().parent / "cache" / "kuka")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_stem(stem: str) -> datetime:
    _, dd, mon, yyyy, hh, mm, ss = stem.split("_")
    return datetime(int(yyyy), _MONTHS[mon], int(dd), int(hh), int(mm), int(ss))


def list_files(root: Path | None = None) -> list[Path]:
    root = Path(root) if root is not None else extracted_dir()
    return sorted(p for p in root.glob("F_*.npz") if not p.name.endswith(".tmp.npz"))


def phase_of(t: datetime) -> str:
    for name, until in PHASES:
        if until is None or t <= until:
            return name
    return PHASES[-1][0]


def split_of(t: datetime) -> str:
    return "train" if t < TRAIN_END else ("calib" if t < CALIB_END else "stream")


def _row(path: Path) -> dict:
    z = np.load(path)
    row = {"stem": path.stem, "t": parse_stem(path.stem)}
    rtd = np.stack([z[f"rtd_{tag}"] for tag in TAGS])
    row["temp_j2"], row["temp_j3"], row["temp_enc"] = (float(v) for v in np.nanmean(rtd, 0))
    for k, tag in enumerate(TAGS):
        j = JOINTS.index(int(tag.split("_")[0]))
        curr = np.asarray(z[f"curr_{tag}"], dtype=np.float64)[:, j]
        accf = np.asarray(z[f"accf_{tag}"], dtype=np.float64)[3 * j:3 * j + 3]
        row[f"i1_{k}"] = float(np.sqrt(np.mean(curr ** 2)))
        row[f"i2_{k}"] = float(np.log(np.sqrt(np.sum(accf[:, 0] ** 2)) + _EPS))
        row[f"i3_{k}"] = float(np.log(np.sum(accf[:, 7] + accf[:, 8] + accf[:, 9]) + _EPS))
        row[f"n_{k}"] = int(curr.shape[0])
    return row


def build_index(root: Path | None = None, cache: Path | None = None, workers: int = 4) -> pd.DataFrame:
    root = Path(root) if root is not None else extracted_dir()
    cache = Path(cache) if cache is not None else cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    pq = cache / ("index.parquet" if root.resolve() == extracted_dir().resolve()
                  else f"index_{hashlib.md5(str(root.resolve()).encode()).hexdigest()[:8]}.parquet")
    files = {p.stem: p for p in list_files(root)}
    old = pd.read_parquet(pq) if pq.exists() else None
    have = set(old["stem"]) if old is not None else set()
    new = [files[s] for s in sorted(files) if s not in have]
    rows = []
    if new:
        def safe(p):
            try:
                return _row(p)
            except Exception as e:
                warnings.warn(f"kuka: skipping unreadable {p.name}: {type(e).__name__}: {e}")
                return None
        with ThreadPoolExecutor(workers) as ex:
            rows = [r for r in ex.map(safe, new) if r is not None]
    changed = bool(rows) or not pq.exists()
    parts = []
    if old is not None:
        kept = old[old["stem"].isin(files)]
        changed = changed or len(kept) != len(old)
        parts.append(kept)
    if rows:
        parts.append(pd.DataFrame(rows))
    parts = [d for d in parts if len(d)]
    if not parts:
        return pd.DataFrame()
    idx = pd.concat(parts, ignore_index=True)
    idx["t"] = pd.to_datetime(idx["t"])
    idx = idx.sort_values(["t", "stem"]).reset_index(drop=True)
    if changed:
        tmp = pq.with_suffix(".tmp")
        idx.to_parquet(tmp, index=False)
        os.replace(tmp, pq)
    return idx


def moving_rms(x: np.ndarray, win: int = WIN, hop: int = HOP) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    T = x.shape[0]
    if T < win:
        return np.sqrt(np.mean(x ** 2, axis=0, keepdims=True)).astype(np.float32)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x ** 2, axis=0)])
    s = np.arange(0, T - win + 1, hop)
    return np.sqrt(np.maximum(cs[s + win] - cs[s], 0.0) / win).astype(np.float32)


def segment_envelope(curr: np.ndarray, acc: np.ndarray) -> np.ndarray:
    n = min(len(curr), len(acc))
    return moving_rms(np.concatenate([np.asarray(curr, np.float64)[:n, :2], np.asarray(acc, np.float64)[:n]], 1))


def _load_envelopes(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    return [np.nan_to_num(segment_envelope(z[f"curr_{tag}"], z[f"acc1k_{tag}"])) for tag in TAGS]


def load_stream(filter: bool = True, stride: int = 1, with_signals: bool = True,
                root: Path | None = None, cache: Path | None = None, workers: int = 4) -> list[Cycle]:
    if stride < 1:
        raise ValueError("stride must be >= 1")
    root = Path(root) if root is not None else extracted_dir()
    idx = build_index(root, cache, workers)
    if len(idx) == 0:
        return []
    t0 = idx["t"].iloc[0]
    if filter:
        idx = idx[idx["temp_j3"] >= TEMP_MIN_J3]
    idx = idx.iloc[::stride].reset_index(drop=True)
    envs = None
    if with_signals:
        paths = [root / f"{s}.npz" for s in idx["stem"]]
        with ThreadPoolExecutor(workers) as ex:
            envs = list(ex.map(_load_envelopes, paths))
    out: list[Cycle] = []
    for fi, r in enumerate(idx.itertuples(index=False)):
        t = r.t.to_pydatetime()
        phase = phase_of(t)
        split = split_of(t)
        tkey = (r.t - t0) / timedelta(hours=1)
        for k in range(len(TAGS)):
            sig = envs[fi][k] if envs is not None else np.zeros((0, len(CHANNEL_NAMES)), np.float32)
            wear = np.array([getattr(r, f"i1_{k}"), getattr(r, f"i2_{k}"), getattr(r, f"i3_{k}")])
            cid = len(out)
            out.append(Cycle(sig, cid, k, int(phase != "healthy"), cid, {
                "stem": r.stem, "time": t, "time_key": float(tkey), "phase": phase, "split": split,
                "joint": JOINTS[k // 3], "speed": SPEEDS[k % 3], "fingerprint": fi,
                "temp_j3": float(r.temp_j3), "wear": wear, "channel_names": CHANNEL_NAMES}))
    return out


def load_split(filter: bool = True, stride: int = 1, with_signals: bool = True,
               root: Path | None = None, cache: Path | None = None, name: str = "kuka",
               workers: int = 4) -> StreamData:
    cs = load_stream(filter, stride, with_signals, root, cache, workers)
    part = {k: [c for c in cs if c.meta["split"] == k] for k in ("train", "calib", "stream")}
    return StreamData.from_parts(name, part["train"], part["calib"], part["stream"], CHANNEL_NAMES,
                                 filter=filter, stride=stride, task_names=TASK_NAMES,
                                 phases=PHASE_NAMES)


def wear_indicators(cycles: Sequence[Cycle]) -> np.ndarray:
    return np.stack([np.asarray(c.meta["wear"], float) for c in cycles]) if len(cycles) else np.zeros((0, 3))


def labels_table(stream: Sequence[Cycle]) -> pd.DataFrame:
    return pd.DataFrame([(c.cycle_id, c.task_id, c.label, c.order, c.meta["time_key"], c.meta["phase"])
                         for c in stream],
                        columns=["cycle_id", "task_id", "label", "order", "time_key", "phase"])
