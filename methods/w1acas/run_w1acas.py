from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from fmask.data.common import labels_frame
from fmask.stream import CSV_COLUMNS, load_dataset, prepare
from w1acas_cycle import W1ACASConfig, conformal_pvalues, run_w1acas


def check_official(alpha: float = 0.01, n_cal: int = 142, n_stream: int = 200) -> float:
    from tsfm_public.toolkit.w1acas import get_forecast_conformal_adaptive_online_score
    rng = np.random.default_rng(0)
    s = np.abs(rng.normal(size=n_cal + n_stream)) + np.linspace(0, 1, n_cal + n_stream)
    cfg = W1ACASConfig(alpha=alpha, prediction_length=1, beta_prior=None)
    ours = conformal_pvalues(s[:n_cal, None, None], s[n_cal:, None, None], cfg)["w1acas"]
    off = get_forecast_conformal_adaptive_online_score(
        {"y_pred": np.zeros((len(s), 1, 1)), "y_true": s[:, None, None]}, significance_level=alpha,
        aggregation_forecast_horizon="Cauchy", aggregation_features="Cauchy", forecast_steps=[1],
        n_epochs=1, n_batch_update=10, lr=1e-3, prior_past_weights_value="proximity", align_forecast=False)
    return float(np.nanmax(np.abs(ours - off[n_cal:])))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="name understood by fmask.stream.load_dataset (voraus, nist, me_ad)")
    ap.add_argument("--dataset-kwargs", default="{}", help="JSON dict passed to fmask.stream.load_dataset, e.g. {\"labels\":\"dataset_mid\",\"n_stream_healthy\":25}")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--ramp-slope", type=float, default=0.0)
    ap.add_argument("--ramp-onset", type=int, default=0)
    ap.add_argument("--task-segment", type=int, default=0)
    ap.add_argument("--n-tasks", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--context", type=int, default=90)
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--per-task", action="store_true", help="separate scaler + conformal sequence per task_id")
    ap.add_argument("--out-root", default=str(REPO / "results" / "csv"))
    ap.add_argument("--check-official", action="store_true", help="also run the equivalence check vs official code")
    a = ap.parse_args(argv)

    if a.check_official:
        print(f"equivalence check vs official w1acas: max |dp| = {check_official(a.alpha):.3g}")

    data = prepare(load_dataset(a.dataset, **json.loads(a.dataset_kwargs)), a.ramp_slope, a.ramp_onset,
                   task_segment=a.task_segment, n_tasks=a.n_tasks)
    print(f"{a.dataset}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"channels {len(data.channel_names)}")
    cfg = W1ACASConfig(L=a.L, context_length=a.context, prediction_length=a.horizon, alpha=a.alpha)

    torch.manual_seed(a.seeds[0]); np.random.seed(a.seeds[0])
    t0 = time.time()
    p, info = run_w1acas(data.train, data.calib, data.stream, cfg, per_task=a.per_task)
    info["t_total"] = time.time() - t0
    print("timing:", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()}))

    d = Path(a.out_root) / a.experiment
    d.mkdir(parents=True, exist_ok=True)
    labels_frame(data.stream).to_csv(d / "labels.csv", index=False)
    for strat, pv in p.items():
        pv = np.where(np.isnan(pv), 1.0, pv)
        for seed in a.seeds:
            df = pd.DataFrame({"method": "w1acas", "detector": "ttm", "strategy": strat, "seed": seed,
                               "cycle_id": [c.cycle_id for c in data.stream],
                               "task_id": [c.task_id for c in data.stream],
                               "score": 1.0 - pv,
                               "alarm": (pv < cfg.alpha).astype(int)},
                              columns=CSV_COLUMNS)
            df.to_csv(d / f"w1acas__ttm__{strat}__seed{seed}.csv", index=False)
        print(f"{strat}: alarms {int((pv < cfg.alpha).sum())}/{len(pv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
