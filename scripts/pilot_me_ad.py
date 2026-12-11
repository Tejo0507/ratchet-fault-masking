from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fmask.strategies import STRATEGIES
from fmask.strategies.guard import GuardStrategy

CSV = REPO / "results" / "csv"
PILOT = CSV / "pilot"
NOTES = REPO / "notes"
SLOW_START = 0.80


class GuardDemux(GuardStrategy):
    name = "guard_demux"

    def run(self, stream):
        n = len(stream)
        scores, alarms = np.zeros(n), np.zeros(n, int)
        U0 = copy.deepcopy(self.U)
        tasks = np.array([c.task_id for c in stream])
        for t in np.unique(tasks):
            idx = np.flatnonzero(tasks == t)
            self.U = copy.deepcopy(U0)
            s, a = GuardStrategy.run(self, [stream[i] for i in idx])
            scores[idx], alarms[idx] = s, a
        return scores, alarms


STRATEGIES["guard_demux"] = GuardDemux


def _ops_kw(ops):
    return dict(ops=[str(o) for o in ops], n_stream_healthy=25)


def cmd_run(a):
    from fmask.data import me_ad
    from fmask.data.common import StreamData, labels_frame
    from fmask.stream import run_one

    t0 = time.time()
    data = me_ad.load_split(labels="dataset", **_ops_kw(a.ops))
    print(f"loaded {a.ops}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
          f"({time.time() - t0:.0f}s)", flush=True)
    PILOT.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame([(c.cycle_id, c.meta["op"], c.meta["j"], c.meta["time_key"], c.label)
                         for c in data.stream], columns=["cycle_id", "op", "j", "time_key", "label_dataset"])
    nj = meta.groupby("op").j.transform("max")
    meta.to_csv(PILOT / f"cycle_meta_{a.tag}.csv", index=False)

    exp_d, exp_c = f"pilot_{a.tag}_dataset", f"pilot_{a.tag}_changepoint"
    cp = me_ad.load_stream(labels="changepoint", **_ops_kw(a.ops))
    cp_lab = {c.cycle_id: c.label for c in cp if c.meta["split"] == "stream"}
    del cp
    lf = labels_frame(data.stream)
    lf["label"] = lf.cycle_id.map(cp_lab).astype(int)
    (CSV / exp_c).mkdir(parents=True, exist_ok=True)
    lf.to_csv(CSV / exp_c / "labels.csv", index=False)

    rt_path = PILOT / f"runtime_{a.tag}.csv"
    for det in a.detectors:
        for st in a.strategies:
            for seed in a.seeds:
                try:
                    _, path, _, sec = run_one(data, det, st, seed, exp_d, "core", CSV)
                except NotImplementedError as e:
                    print(f"  {det}/{st}/seed{seed}: SKIPPED ({e})", flush=True)
                    continue
                shutil.copy(path, CSV / exp_c / path.name)
                row = pd.DataFrame([dict(tag=a.tag, detector=det, strategy=st, seed=seed, seconds=sec,
                                         n_stream=len(data.stream),
                                         sec_per_1000=1000 * sec / len(data.stream))])
                row.to_csv(rt_path, mode="a", header=not rt_path.exists(), index=False)
                print(f"  {det}/{st}/seed{seed}: {sec:.0f}s", flush=True)


def _phases(meta):
    nj = meta.groupby("op").j.transform("max")
    final = meta.label_dataset == 1
    head = meta.label_dataset == 0
    quiet = (~head) & (~final) & (meta.time_key < SLOW_START)
    slow = (~head) & (~final) & (meta.time_key >= SLOW_START)
    return pd.Series(np.select([head, quiet, slow, final], ["head", "quiet", "slow", "final"], "?"),
                     index=meta.index)


def load_runs(exp):
    d = CSV / exp
    runs = []
    for f in sorted(d.glob("*__*.csv")):
        runs.append(pd.read_csv(f))
    return pd.concat(runs, ignore_index=True)


def cmd_analyse(a):
    for lab in ("dataset", "changepoint"):
        subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"),
                        "--experiment", f"pilot_{a.tag}_{lab}"], check=True,
                       stdout=subprocess.DEVNULL)
    meta = pd.read_csv(PILOT / f"cycle_meta_{a.tag}.csv")
    meta["phase"] = _phases(meta)
    runs = load_runs(f"pilot_{a.tag}_dataset").merge(meta, on="cycle_id")
    rows = []
    for (det, st, seed), g in runs.groupby(["detector", "strategy", "seed"]):
        g = g.sort_values("cycle_id")
        h = g[g.phase == "head"].score
        z = (g.score - h.mean()) / h.std(ddof=1)
        hs = g.score.where(g.phase == "head")
        zo = (g.score - hs.groupby(g.op).transform("mean")) / hs.groupby(g.op).transform("std")
        r = dict(detector=det, strategy=st, seed=seed)
        for ph in ("quiet", "slow", "final"):
            m = g.phase == ph
            r[f"rise_{ph}"] = float(z[m].mean() - z[g.phase == "head"].mean())
            r[f"riseop_{ph}"] = float(zo[m].mean())
            r[f"alarm_rate_{ph}"] = float(g.alarm[m].mean())
        r["rise_slow_vs_quiet"] = r["riseop_slow"] - r["riseop_quiet"]
        rows.append(r)
    ph = pd.DataFrame(rows)
    fr = ph[ph.strategy == "frozen"].set_index(["detector", "seed"])
    for col in ("riseop_slow", "riseop_final", "rise_slow_vs_quiet"):
        ref = ph.set_index(["detector", "seed"]).index.map(fr[col])
        ph[f"mask_{col}"] = 1 - ph[col].to_numpy() / np.asarray(ref, float)
    ph.loc[ph.strategy.str.startswith("guard"), [c for c in ph if c.startswith(("rise", "mask"))]] = np.nan
    ph.to_csv(PILOT / f"phase_{a.tag}.csv", index=False)

    rt = pd.read_csv(PILOT / f"runtime_{a.tag}.csv").groupby(["detector", "strategy"]).sec_per_1000.mean()
    summ = pd.read_csv(REPO / "results" / "metrics" / f"pilot_{a.tag}_dataset_per_run.csv")
    summ_cp = pd.read_csv(REPO / "results" / "metrics" / f"pilot_{a.tag}_changepoint_per_run.csv")
    k = ["detector", "strategy", "seed"]
    tab = summ[k + ["detection_delay", "missed", "false_alarms_per_1000", "auroc", "masking_score"]].merge(
        summ_cp[k + ["detection_delay", "auroc", "masking_score"]].rename(
            columns=lambda c: c if c in k else c + "_cp"), on=k).merge(
        ph[k + ["alarm_rate_quiet", "alarm_rate_slow", "alarm_rate_final", "riseop_slow", "riseop_final",
                "rise_slow_vs_quiet", "mask_riseop_slow", "mask_riseop_final", "mask_rise_slow_vs_quiet"]], on=k)
    tab.to_csv(PILOT / f"table_{a.tag}.csv", index=False)
    mean = tab.drop(columns="seed").groupby(["detector", "strategy"]).mean()
    mean["sec_per_1000"] = rt
    pd.set_option("display.width", 250)
    print(mean.round(3).to_string())
    mean.round(4).to_csv(PILOT / f"table_{a.tag}_mean.csv")
    if not a.no_fig:
        figure(runs, meta, a)


def figure(runs, meta, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = runs[(runs.seed == 0) & (runs.detector == a.fig_detector) & ~runs.strategy.str.startswith("guard")]
    strategies = [s for s in ["frozen", "finetune", "adabn", "conformal", "conformal_adaptive"]
                  if s in set(runs.strategy)]
    strategies = [s for s in strategies if s not in ("conformal", "conformal_adaptive")]
    colors = dict(frozen="k", finetune="tab:red", adabn="tab:blue")
    t_final = meta.loc[meta.label_dataset == 1, "time_key"].min()
    ops_show = [o for o in a.fig_ops if o in set(meta.op.astype(str))] or [str(meta.op.iloc[0])]
    fig, axes = plt.subplots(1 + len(ops_show), 1, figsize=(10, 3.2 * (1 + len(ops_show))))
    axes = np.atleast_1d(axes)

    def shade(ax, tf):
        ax.axvspan(SLOW_START, tf, color="orange", alpha=0.15, label="slow-rise phase")
        ax.axvspan(tf, 1.0005, color="red", alpha=0.12, label="final 50 files")
        ax.axhline(0, color="grey", lw=0.6)

    ax = axes[0]
    for st in strategies:
        g = runs[runs.strategy == st].sort_values("cycle_id")
        h = g[g.label_dataset == 0].score
        z = (g.score - h.mean()) / h.std(ddof=1)
        ax.plot(g.time_key, z.rolling(161, center=True, min_periods=20).median(), color=colors[st], lw=1.2,
                label=st + (" (= conformal, conformal_adaptive scores)" if st == "frozen" else ""))
    shade(ax, t_final)
    ax.set_xlim(0.5, 1.0005)
    ax.set_title(f"All {meta.op.nunique()} ops pooled, {a.fig_detector.upper()}, seed 0 "
                 "(z vs healthy stream head, rolling median of 161 cycles)", fontsize=9)
    ax.set_ylabel("standardised score z")
    ax.legend(fontsize=7, loc="upper left")
    for ax, op in zip(axes[1:], ops_show):
        mo = meta[meta.op.astype(str) == op]
        for st in strategies:
            g = runs[(runs.strategy == st) & (runs.op.astype(str) == op)].sort_values("cycle_id")
            h = g[g.label_dataset == 0].score
            z = (g.score - h.mean()) / h.std(ddof=1)
            ax.plot(g.time_key, z.rolling(15, center=True, min_periods=5).median(), color=colors[st], lw=1.2,
                    label=st)
        shade(ax, mo.loc[mo.label_dataset == 1, "time_key"].min())
        ax.set_xlim(0.5, 1.0005)
        ax.set_title(f"op {op} only (z vs its own 25 healthy head cycles, rolling median of 15)", fontsize=9)
        ax.set_ylabel("z")
    axes[-1].set_xlabel("campaign time key (0 = start, 1 = end); x-axis starts at 0.5")
    fig.tight_layout()
    out = NOTES / f"pilot_scores{'' if a.tag == 'f1' else '_' + a.tag}.png"
    fig.savefig(out, dpi=130)
    print("figure ->", out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "analyse"])
    p.add_argument("--tag", required=True)
    p.add_argument("--ops", nargs="+", default=["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"])
    p.add_argument("--detectors", nargs="+", default=["ae"])
    p.add_argument("--strategies", nargs="+",
                   default=["frozen", "finetune", "adabn", "conformal", "conformal_adaptive", "guard",
                            "guard_demux"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--fig-detector", default="ae")
    p.add_argument("--fig-ops", nargs="+", default=["1050", "1100"])
    p.add_argument("--no-fig", action="store_true")
    a = p.parse_args(argv)
    cmd_run(a) if a.stage == "run" else cmd_analyse(a)


if __name__ == "__main__":
    main()
