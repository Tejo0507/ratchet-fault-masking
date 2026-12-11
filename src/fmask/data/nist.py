from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import Cycle, StreamData, data_root

GROUPS = ["TARGET_JOINT_POSITIONS", "ACTUAL_JOINT_POSITIONS", "TARGET_JOINT_VELOCITIES",
          "ACTUAL_JOINT_VELOCITIES", "TARGET_JOINT_CURRENT", "ACTUAL_JOINT_CURRENT",
          "TARGET_JOINT_ACCELERATIONS", "TARGET_JOINT_TORQUES", "JOINT_CONTROL_CURRENT",
          "CARTESIAN_COORD_TOOL", "TCP_FORCE", "JOINT_TEMP"]
DEFAULT_GROUPS = [g for g in GROUPS if g not in ("CARTESIAN_COORD_TOOL", "TCP_FORCE")]
CONDITIONS = ["FullSpeed_payload1.6lb", "FullSpeed_payload4.5lb", "HalfSpeed_payload1.6lb",
              "HalfSpeed_payload4.5lb", "coldStart_FullSpeed_payload4.5lb",
              "coldStart_HalfSpeed_payload4.5lb"]
_STRIP = re.compile(r"[\[\]() ]")


def channel_names(groups: Sequence[str] = DEFAULT_GROUPS) -> list[str]:
    return [f"{g}_J{j}" for g in groups for j in range(1, 7)]


def read_file(path: Path, groups: Sequence[str] = DEFAULT_GROUPS) -> np.ndarray:
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = _STRIP.sub("", line).strip()
            if line:
                v = np.array(line.split(","), dtype=np.float64)
                if v.size == 73:
                    rows.append(v)
    a = np.asarray(rows)
    cols = [1 + 6 * GROUPS.index(g) + j for g in groups for j in range(6)]
    return a[:, cols].astype(np.float32)


def detect_period(x: np.ndarray, min_lag: int = 200) -> int:
    x = x - x.mean(0)
    n = len(x)
    den = np.sum(x * x) / n
    ac = np.array([np.sum(x[:n - k] * x[k:]) / (n - k) / den for k in range(1, n // 2)])
    k0 = min_lag + int(np.argmax(ac[min_lag:] < 0))
    return int(np.argmax(ac[k0:]) + k0 + 1)


def _cut(a: np.ndarray, mode: str, window: int, stride: int) -> list[np.ndarray]:
    if mode == "period":
        p = detect_period(a[:, :6])
        return [a[s:s + p] for s in range(0, len(a) - p + 1, p)]
    return [a[s:s + window] for s in range(0, len(a) - window + 1, stride)]


def load_split(train_condition: int = 0, window: int = 250, train_stride: int = 63,
               mode: str = "window", groups: Sequence[str] = DEFAULT_GROUPS,
               calib_stride: int | None = None) -> StreamData:
    root = data_root() / "nist"
    cid = [0]

    def make(cond, rep, stride, role):
        a = read_file(root / f"UR5TestResult_{CONDITIONS[cond]}_{rep}.csv", groups)
        out = []
        for k, w in enumerate(_cut(a, mode, window, stride)):
            out.append(Cycle(w.copy(), cid[0], cond, 0, 0,
                             {"condition": CONDITIONS[cond], "rep": rep, "window": k, "role": role}))
            cid[0] += 1
        return out

    train = make(train_condition, 1, train_stride, "train")
    calib = make(train_condition, 2, calib_stride or window, "calib")
    stream = make(train_condition, 3, window, "stream")
    others = [c for c in range(len(CONDITIONS)) if c != train_condition]
    for rep in (1, 2, 3):
        for c in others:
            stream += make(c, rep, window, "stream")
    return StreamData.from_parts("nist", train, calib, stream, channel_names(groups),
                                 train_condition=train_condition, window=window, mode=mode,
                                 calib_stride=calib_stride or window)
