from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data.common import StreamData, labels_frame
from .detectors import make_detector
from .strategies import make_strategy

REPO = Path(__file__).resolve().parents[2]
CSV_COLUMNS = ["method", "detector", "strategy", "seed", "cycle_id", "task_id", "score", "alarm"]


def load_dataset(name: str, **kw) -> StreamData:
    if name == "voraus":
        from .data import voraus
        return voraus.load_split(**kw)
    if name == "nist":
        from .data import nist
        return nist.load_split(**kw)
    if name == "me_ad":
        from .data import me_ad
        return StreamData.from_module(me_ad, name="me_ad", **kw)
    if name == "kuka":
        from .data import kuka
        return kuka.load_split(**kw)
    raise ValueError(name)


def prepare(data: StreamData, ramp_slope: float = 0.0, ramp_onset: int = 0,
            ramp_channels=None, task_segment: int = 0, n_tasks: int = 3,
            task_seed: int = 1234, offset_std: float = 1.0, speed_range: float = 0.2,
            ramp_shape: str = "offset", ramp_joints=(1, 2, 3, 4, 5, 6)) -> StreamData:
    from .data.voraus import channel_std, inject_ramp, simulate_task_changes
    stream = data.stream
    ref_std = channel_std(data.train)
    if task_segment > 0:
        stream = simulate_task_changes(stream, task_segment, n_tasks, data.effort_idx, ref_std,
                                       offset_std, speed_range, seed=task_seed)
    if ramp_slope > 0 and ramp_shape == "friction":
        from .data.voraus import inject_friction_ramp
        stream = inject_friction_ramp(stream, data.channel_names, ramp_slope, ramp_onset, ref_std,
                                      joints=tuple(ramp_joints))
    elif ramp_slope > 0:
        stream = inject_ramp(stream, ramp_channels if ramp_channels is not None else data.effort_idx,
                             ramp_slope, ramp_onset, ref_std)
    return data.with_stream(stream, ramp_slope=ramp_slope, ramp_onset=ramp_onset,
                            task_segment=task_segment)


def detector_factory(detector: str, data: StreamData, **det_kwargs):
    def factory(needs_adapter: bool = False):
        kw = dict(det_kwargs)
        if detector in ("ae", "vae"):
            kw.update(ctrl_idx=data.control_idx, use_adapter=needs_adapter)
        return make_detector(detector, **kw)
    return factory


def run_one(data: StreamData, detector: str, strategy: str, seed: int, experiment: str,
            method: str = "core", out_root: Path | str | None = None,
            det_kwargs: dict | None = None, strat_kwargs: dict | None = None,
            write: bool = True):
    t0 = time.time()
    strat = make_strategy(strategy, detector_factory(detector, data, **(det_kwargs or {})),
                          **(strat_kwargs or {}))
    strat.fit(data.train, data.calib, seed)
    scores, alarms = strat.run(data.stream)
    df = pd.DataFrame({"method": method, "detector": detector, "strategy": strategy, "seed": seed,
                       "cycle_id": [c.cycle_id for c in data.stream],
                       "task_id": [c.task_id for c in data.stream],
                       "score": np.asarray(scores, float), "alarm": np.asarray(alarms, int)},
                      columns=CSV_COLUMNS)
    path = None
    if write:
        out = Path(out_root) if out_root else REPO / "results" / "csv"
        d = out / experiment
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{method}__{detector}__{strategy}__seed{seed}.csv"
        df.to_csv(path, index=False)
        labels_frame(data.stream).to_csv(d / "labels.csv", index=False)
    return df, path, strat, time.time() - t0
