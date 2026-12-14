from __future__ import annotations

from typing import Sequence

import numpy as np

from .common import Cycle, StreamData, data_root, cache_root, split_by_time, renumber, effort_indices

PARQUET = "voraus_ad/voraus-ad-dataset-100hz.parquet"
NORMAL_VARIANTS = {"PRE_A": 72, "PRE_B": 73, "BETWEEN_A": 74, "BETWEEN_B": 75, "BETWEEN_C": 76}
CATEGORY_NAMES = ["AXIS_FRICTION", "AXIS_WEIGHT", "COLLISION_FOAM", "COLLISION_CABLE",
                  "COLLISION_CARTON", "MISS_CAN", "LOSE_CAN", "CAN_WEIGHT", "ENTANGLED",
                  "INVALID_POSITION", "MOTOR_COMMUTATION", "WOBBLING_STATION", "NORMAL_OPERATION"]
DEFAULT_GROUPS = ["target_position", "target_velocity", "target_acceleration",
                  "motor_torque", "motor_iq", "torque_sensor_a"]
META = ["sample", "anomaly", "category", "setting"]


def default_channels() -> list[str]:
    return [f"{g}_{a}" for a in range(1, 7) for g in DEFAULT_GROUPS]


def _load_arrays(channels: Sequence[str]):
    import hashlib
    key = hashlib.md5(",".join(channels).encode()).hexdigest()[:10]
    cp = cache_root() / f"voraus_{key}.npz"
    if cp.exists():
        z = np.load(cp, allow_pickle=False)
        return z["X"], z["offsets"], z["meta"]
    import pyarrow.parquet as pq
    tab = pq.read_table(data_root() / PARQUET, columns=META + list(channels))
    sample = tab.column("sample").to_numpy()
    order = np.argsort(sample, kind="stable")
    sample = sample[order]
    X = np.stack([tab.column(c).to_numpy().astype(np.float32)[order] for c in channels], 1)
    starts = np.r_[0, np.flatnonzero(np.diff(sample)) + 1]
    offsets = np.r_[starts, len(sample)]
    meta = np.stack([sample[starts],
                     tab.column("anomaly").to_numpy()[order][starts].astype(np.int64),
                     tab.column("category").to_numpy()[order][starts].astype(np.int64),
                     tab.column("setting").to_numpy()[order][starts].astype(np.int64)], 1)
    np.savez(cp, X=X, offsets=offsets, meta=meta)
    return X, offsets, meta


def load_all(channels: Sequence[str] | None = None) -> tuple[list[Cycle], list[str]]:
    channels = list(channels or default_channels())
    X, off, meta = _load_arrays(channels)
    cyc = []
    for i, (s, an, cat, st) in enumerate(meta):
        cyc.append(Cycle(X[off[i]:off[i + 1]].copy(), int(s), 0, int(an), i,
                         {"category": CATEGORY_NAMES[int(cat)], "setting": int(st)}))
    return cyc, channels


def load_split(variants: Sequence[str] = ("PRE_A",), fractions=(0.5, 0.15, 0.35),
               channels: Sequence[str] | None = None, variant_as_task: bool = False) -> StreamData:
    cyc, ch = load_all(channels)
    vids = [NORMAL_VARIANTS[v] for v in variants]
    normal = [c for c in cyc if c.label == 0 and c.meta["setting"] in vids]
    if variant_as_task:
        for c in normal:
            c.task_id = vids.index(c.meta["setting"])
    tr, ca, st = split_by_time(normal, fractions)
    return StreamData.from_parts("voraus", tr, ca, st, ch, variants=list(variants))


def load_anomalies(channels: Sequence[str] | None = None) -> list[Cycle]:
    cyc, _ = load_all(channels)
    return [c for c in cyc if c.label == 1]


def channel_std(cycles: Sequence[Cycle]) -> np.ndarray:
    x = np.concatenate([c.signals for c in cycles], 0)
    s = x.std(0)
    return np.where(s < 1e-6, 1.0, s).astype(np.float32)


def inject_ramp(cycles: Sequence[Cycle], channels: Sequence[int] | None, slope: float, onset: int,
                ref_std: np.ndarray | None = None, channel_names: Sequence[str] | None = None,
                label_onset: bool = True) -> list[Cycle]:
    if channels is None:
        if channel_names is None:
            raise ValueError("give channels or channel_names")
        channels = effort_indices(channel_names)
    channels = list(channels)
    ref_std = channel_std(cycles) if ref_std is None else np.asarray(ref_std, np.float32)
    out = []
    for c in cycles:
        c = c.copy()
        k = c.order - onset
        if k >= 0:
            c.signals = c.signals.copy()
            c.signals[:, channels] += np.float32(slope * k) * ref_std[channels]
            c.meta["drift"] = float(slope * k)
            if label_onset:
                c.label = 1
        out.append(c)
    return out


def inject_friction_ramp(cycles: Sequence[Cycle], channel_names: Sequence[str], slope: float, onset: int,
                         ref_std: np.ndarray, joints: Sequence[int] = (1, 2, 3, 4, 5, 6),
                         eps: float = 0.02, label_onset: bool = True) -> list[Cycle]:
    names = list(channel_names)
    pairs = []
    for j in joints:
        v = names.index(f"target_velocity_{j}")
        for g in ("motor_torque", "motor_iq"):
            pairs.append((names.index(f"{g}_{j}"), v))
    out = []
    for c in cycles:
        c = c.copy()
        k = c.order - onset
        if k >= 0:
            x = c.signals.copy()
            for ch, v in pairs:
                x[:, ch] += np.float32(slope * k) * ref_std[ch] * np.tanh(x[:, v] / eps).astype(np.float32)
            c.signals = x
            c.meta["drift"] = float(slope * k)
            if label_onset:
                c.label = 1
        out.append(c)
    return out


def _warp(x: np.ndarray, factor: float) -> np.ndarray:
    from .common import resample_array
    return resample_array(x, max(8, int(round(x.shape[0] * factor))))


def simulate_task_changes(cycles: Sequence[Cycle], segment_len: int = 40, n_tasks: int = 3,
                          effort_idx: Sequence[int] | None = None, ref_std: np.ndarray | None = None,
                          offset_std: float = 1.0, speed_range: float = 0.2, seed: int = 1234,
                          schedule: Sequence[int] | None = None) -> list[Cycle]:
    rng = np.random.default_rng(seed)
    C = cycles[0].signals.shape[1]
    ref_std = channel_std(cycles) if ref_std is None else np.asarray(ref_std, np.float32)
    effort_idx = list(range(C)) if effort_idx is None else list(effort_idx)
    params = {0: (1.0, np.zeros(C, np.float32))}
    for j in range(1, n_tasks):
        off = np.zeros(C, np.float32)
        off[effort_idx] = rng.normal(0, offset_std, len(effort_idx)) * ref_std[effort_idx]
        params[j] = (float(rng.uniform(1 - speed_range, 1 + speed_range)), off)
    out = []
    for c in sorted(cycles, key=lambda c: c.order):
        seg = c.order // segment_len
        j = (schedule[seg % len(schedule)] if schedule is not None else seg % n_tasks)
        c = c.copy()
        f, off = params[j]
        if j != 0:
            c.signals = _warp(c.signals, f) + off
        c.task_id = int(j)
        c.meta["sim_task"] = int(j)
        out.append(c)
    return out


def extend_stream(cycles: Sequence[Cycle], n_total: int, seed: int = 2026) -> list[Cycle]:
    base = sorted(cycles, key=lambda c: c.order)
    out = []
    for i, c in enumerate(base):
        c = c.copy()
        c.order = i
        out.append(c)
    n_add = int(n_total) - len(out)
    if n_add <= 0:
        return out
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(base), n_add)
    next_id = max(c.cycle_id for c in base) + 1
    for k, i in enumerate(pick):
        c = base[int(i)].copy()
        c.meta["resampled_from"] = int(c.cycle_id)
        c.cycle_id = next_id + k
        c.order = len(base) + k
        out.append(c)
    return out


def block_resample_stream(cycles: Sequence[Cycle], n_total: int, seed: int, block: int = 50) -> list[Cycle]:
    base = sorted(cycles, key=lambda c: c.order)
    rng = np.random.default_rng(seed)
    starts_max = max(1, len(base) - block + 1)
    out = []
    while len(out) < n_total:
        s = int(rng.integers(0, starts_max))
        for c0 in base[s:s + block]:
            if len(out) >= n_total:
                break
            c = c0.copy()
            c.meta["resampled_from"] = int(c0.cycle_id)
            c.cycle_id = len(out)
            c.order = len(out)
            out.append(c)
    return out
