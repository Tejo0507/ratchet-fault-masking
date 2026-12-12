from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import baselines
import run_e1
from fmask.stream import run_one

CSV = REPO / "results" / "csv"
SRC = CSV / "E1f1_mid"
OUT = CSV / "E1f1_baselines_cal"
CAL = CSV / "E1f1_calib_scores"
DETS = ["ae", "vae", "iforest"]
SEEDS = [0, 1, 2, 3, 4]
FLAGS = ["--ref", "label0", "--slow-time", "0.80", "1.01"]
DEVICE = {"ae": "cpu", "vae": "cuda", "iforest": "cuda"}


def main() -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("FMASK_THREADS", 6)))
    data = run_e1.load("f1")
    print(f"f1: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)}")
    OUT.mkdir(parents=True, exist_ok=True)
    CAL.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC / "labels.csv", OUT / "labels.csv")
    cal_ids = [c.cycle_id for c in data.calib]
    cal_task = np.array([c.task_id for c in data.calib])
    worst = 0.0
    for det in DETS:
        os.environ["FMASK_DEVICE"] = DEVICE[det]
        for seed in SEEDS:
            df, _, strat, sec = run_one(data, det, "frozen", seed, "unused", "core", write=False)
            saved = pd.read_csv(SRC / f"core__{det}__frozen__seed{seed}.csv")
            assert list(saved.cycle_id) == list(df.cycle_id), "cycle order differs"
            diff = float(np.max(np.abs(saved.score.to_numpy() - df.score.to_numpy())))
            same_alarms = bool((saved.alarm.to_numpy() == df.alarm.to_numpy()).all())
            worst = max(worst, diff)
            print(f"{det} seed{seed}: max |score - saved| = {diff:.3g}, alarms identical: {same_alarms}, {sec:.0f}s")
            if not same_alarms:
                raise SystemExit("re-created frozen run does not match the saved run; stopping")
            cs = np.asarray(strat.calib_scores, float)
            pd.DataFrame({"cycle_id": cal_ids, "task_id": cal_task, "score": cs}).to_csv(
                CAL / f"{det}__seed{seed}.csv", index=False)
            score = np.concatenate([cs, saved.score.to_numpy(float)])
            task = np.concatenate([cal_task, saved.task_id.to_numpy()])
            cal = np.r_[np.ones(len(cs), bool), np.zeros(len(saved), bool)]
            e, a, limit = baselines.ewma(score, task, cal)
            n = len(cs)
            for st, sc, al in (("frozen", saved.score.to_numpy(), saved.alarm.to_numpy()),
                               ("frozen_ewma_cal", e[n:], a[n:])):
                out = saved.copy()
                out["method"], out["strategy"], out["score"], out["alarm"] = "baseline", st, sc, al
                out[baselines.COLS].to_csv(OUT / f"baseline__{det}__{st}__seed{seed}.csv", index=False)
    print(f"worst score difference vs saved frozen runs: {worst:.3g}")
    pr = baselines.run_compute_metrics(OUT.name, FLAGS)
    cols = ["detection_delay", "missed", "false_alarms_per_1000_ref", "auroc", "alarm_rate_slow", "rise_slow_adaptive"]
    s = pr.groupby(["detector", "strategy"])[cols].agg(["mean", "std"]).round(3)
    print(s.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
