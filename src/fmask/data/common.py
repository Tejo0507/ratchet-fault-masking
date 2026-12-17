from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DEFAULT_L = 256


def data_root() -> Path:
    return Path(os.environ.get("FMASK_DATA") or Path(__file__).resolve().parents[3] / "data")


def cache_root() -> Path:
    p = Path(os.environ.get("FMASK_CACHE", str(data_root().parent / ".cache" / "fmask")))
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass
class Cycle:
    signals: np.ndarray
    cycle_id: int
    task_id: int
    label: int
    order: int
    meta: dict = field(default_factory=dict)

    def copy(self) -> "Cycle":
        return Cycle(self.signals.copy(), self.cycle_id, self.task_id, self.label,
                     self.order, dict(self.meta))


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def fit_scaler(train: Sequence[Cycle], eps: float = 1e-6) -> Scaler:
    if len(train) == 0:
        raise ValueError("fit_scaler needs at least one training cycle")
    x = np.concatenate([c.signals for c in train], axis=0).astype(np.float64)
    mean = x.mean(0)
    std = x.std(0)
    std = np.where(std < eps, 1.0, std)
    return Scaler(mean.astype(np.float32), std.astype(np.float32))


def resample_array(x: np.ndarray, L: int = DEFAULT_L) -> np.ndarray:
    T = x.shape[0]
    if T == L:
        return x.astype(np.float32, copy=True)
    if T == 1:
        return np.repeat(x, L, axis=0).astype(np.float32)
    pos = np.linspace(0.0, T - 1.0, L)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None]
    return ((1.0 - w) * x[i0] + w * x[i1]).astype(np.float32)


def resample(cycle: Cycle | np.ndarray, L: int = DEFAULT_L) -> np.ndarray:
    x = cycle.signals if isinstance(cycle, Cycle) else cycle
    return resample_array(x, L)


def to_tensor_array(cycles: Sequence[Cycle], scaler: Scaler, L: int = DEFAULT_L) -> np.ndarray:
    return np.stack([resample_array(scaler.transform(c.signals), L).T for c in cycles]).astype(np.float32)


def renumber(cycles: Sequence[Cycle]) -> list[Cycle]:
    out = [c.copy() for c in sorted(cycles, key=lambda c: c.cycle_id)]
    for i, c in enumerate(out):
        c.order = i
    return out


def split_by_time(cycles: Sequence[Cycle], fractions: Sequence[float]) -> list[list[Cycle]]:
    cs = sorted(cycles, key=lambda c: c.cycle_id)
    n = len(cs)
    cuts, acc = [], 0.0
    for f in fractions[:-1]:
        acc += f
        cuts.append(int(round(acc * n)))
    bounds = [0] + cuts + [n]
    return [list(cs[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]


CONTROL_PAT = re.compile(r"(position|velocit|acceleration)", re.I)
EFFORT_PAT = re.compile(r"(torque|current|_iq|_id_|power)", re.I)


def control_indices(channel_names: Sequence[str]) -> list[int]:
    return [i for i, n in enumerate(channel_names)
            if CONTROL_PAT.search(n) and not EFFORT_PAT.search(n)]


def effort_indices(channel_names: Sequence[str]) -> list[int]:
    return [i for i, n in enumerate(channel_names) if EFFORT_PAT.search(n)]


@dataclass
class StreamData:
    name: str
    train: list[Cycle]
    calib: list[Cycle]
    stream: list[Cycle]
    channel_names: list[str]
    info: dict = field(default_factory=dict)

    @property
    def control_idx(self) -> list[int]:
        return control_indices(self.channel_names)

    @property
    def effort_idx(self) -> list[int]:
        return effort_indices(self.channel_names)

    def with_stream(self, stream: list[Cycle], **info) -> "StreamData":
        d = copy.copy(self)
        d.stream = stream
        d.info = {**self.info, **info}
        return d

    @classmethod
    def from_parts(cls, name, train, calib, stream, channel_names, **info) -> "StreamData":
        return cls(name, renumber(train), renumber(calib), renumber(stream), list(channel_names), info)

    @classmethod
    def from_module(cls, mod, name: str = "dataset", **kwargs) -> "StreamData":
        if hasattr(mod, "load_split"):
            r = mod.load_split(**kwargs)
            if isinstance(r, StreamData):
                return r
            if isinstance(r, dict):
                return cls.from_parts(name, r["train"], r["calib"], r["stream"], r["channel_names"])
            return cls.from_parts(name, *r)

        def get(attr):
            v = getattr(mod, attr)
            return v(**kwargs) if callable(v) else v
        return cls.from_parts(name, get("train_cycles"), get("calib_cycles"),
                              get("stream_cycles"), get("channel_names"))


def labels_frame(stream: Iterable[Cycle]):
    import pandas as pd
    return pd.DataFrame([(c.cycle_id, c.task_id, c.label, c.order) for c in stream],
                        columns=["cycle_id", "task_id", "label", "order"])
