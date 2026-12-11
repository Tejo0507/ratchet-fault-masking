from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
from fmask.data.common import Cycle, data_root, labels_frame
from fmask.stream import CSV_COLUMNS, load_dataset, prepare
from mvtflow_cycle import STRATEGIES, MVTFlowConfig, run_mvtflow, score, train_model

METHOD = DETECTOR = "mvtflow"
OFFICIAL_META = ["time", "sample", "anomaly", "category", "setting", "action", "active"]


def load_voraus_official(channels: str):
    import pyarrow.parquet as pq
    from fmask.data.voraus import CATEGORY_NAMES, PARQUET, default_channels
    path = data_root() / PARQUET
    cols = ([c for c in pq.read_schema(path).names if c not in OFFICIAL_META]
            if channels == "machine" else default_channels())
    tab = pq.read_table(path, columns=["sample", "anomaly", "category", "setting"] + cols)
    sample = tab.column("sample").to_numpy()
    order = np.argsort(sample, kind="stable")
    sample = sample[order]
    X = np.stack([tab.column(c).to_numpy().astype(np.float32)[order] for c in cols], 1)
    meta = {k: tab.column(k).to_numpy()[order] for k in ("anomaly", "category", "setting")}
    starts = np.r_[0, np.flatnonzero(np.diff(sample)) + 1, len(sample)]
    cyc = [Cycle(X[a:b], int(sample[a]), 0, int(meta["anomaly"][a]), i,
                 {"category": CATEGORY_NAMES[int(meta["category"][a])], "setting": int(meta["setting"][a])})
           for i, (a, b) in enumerate(zip(starts[:-1], starts[1:]))]
    return cyc, cols


def sudden_check(cfg: MVTFlowConfig, seeds, channels: str) -> list[dict]:
    from sklearn.metrics import roc_auc_score
    cyc, cols = load_voraus_official(channels)
    train = [c for c in cyc if c.meta["setting"] == 72 and c.label == 0]
    test = [c for c in cyc if c.meta["setting"] != 72]
    y = np.array([c.label for c in test])
    cats = np.array([c.meta["category"] for c in test])
    print(f"sudden check ({channels}, {len(cols)} ch): train {len(train)} test {len(test)} "
          f"({int(y.sum())} anomalies)", flush=True)
    out = []
    for seed in seeds:
        t0 = time.time()
        model, prep, _, losses = train_model(train, cfg, seed)
        X, lens = prep.arrays(test)
        res = dict(channels=channels, n_channels=len(cols), seed=seed, L=prep.L, final_loss=losses[-1])
        for norm in ("sum", "length"):
            s = score(model, X, lens, cfg.device, norm, cfg.score_batch)
            au = {k: roc_auc_score(y[(cats == k) | (y == 0)], s[(cats == k) | (y == 0)])
                  for k in sorted(set(cats[y == 1]))}
            res[f"auroc_mean_{norm}"] = float(np.mean(list(au.values())))
            res[f"auroc_per_cat_{norm}"] = {k: round(v, 4) for k, v in au.items()}
        res["seconds"] = time.time() - t0
        print(json.dumps(res), flush=True)
        out.append(res)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="voraus", help="name for fmask.stream.load_dataset (voraus, nist, me_ad)")
    ap.add_argument("--dataset-kwargs", default="{}", help="JSON dict passed to fmask.stream.load_dataset, e.g. {\"labels\":\"dataset_mid\",\"n_stream_healthy\":25}")
    ap.add_argument("--experiment")
    ap.add_argument("--ramp-slope", type=float, default=0.0)
    ap.add_argument("--ramp-onset", type=int, default=0)
    ap.add_argument("--task-segment", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--out-root", default=str(REPO / "results" / "csv"))
    ap.add_argument("--sudden-check", action="store_true")
    ap.add_argument("--channels", default="machine", choices=["machine", "default"], help="sudden check only")
    for k, v in MVTFlowConfig().__dict__.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    a = ap.parse_args(argv)
    cfg = MVTFlowConfig(**{k: getattr(a, k) for k in MVTFlowConfig().__dict__})

    if a.sudden_check:
        sudden_check(cfg, a.seeds, a.channels)
        return 0
    if not a.experiment:
        ap.error("--experiment is required in stream mode")
    data = prepare(load_dataset(a.dataset, **json.loads(a.dataset_kwargs)), a.ramp_slope, a.ramp_onset,
                   task_segment=a.task_segment, n_tasks=a.n_tasks)
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"channels {len(data.channel_names)} device {cfg.device}", flush=True)
    d = Path(a.out_root) / a.experiment
    d.mkdir(parents=True, exist_ok=True)
    labels_frame(data.stream).to_csv(d / "labels.csv", index=False)
    for strat in a.strategies:
        for seed in a.seeds:
            s, al, info = run_mvtflow(data.train, data.calib, data.stream, cfg, seed, strat)
            pd.DataFrame({"method": METHOD, "detector": DETECTOR, "strategy": strat, "seed": seed,
                          "cycle_id": [c.cycle_id for c in data.stream],
                          "task_id": [c.task_id for c in data.stream],
                          "score": s, "alarm": al}, columns=CSV_COLUMNS
                         ).to_csv(d / f"{METHOD}__{DETECTOR}__{strat}__seed{seed}.csv", index=False)
            info = {k: round(v, 4) for k, v in info.items()}
            print(f"{strat} seed{seed}: alarms {int(al.sum())}/{len(al)} {json.dumps(info)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
