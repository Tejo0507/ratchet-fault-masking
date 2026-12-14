from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fmask.strategies import STRATEGIES
from fmask.strategies.adaptive import AdaBNRecalStrategy, FinetuneRecalStrategy

STRATEGIES.setdefault("finetune_recal", FinetuneRecalStrategy)
STRATEGIES.setdefault("adabn_recal", AdaBNRecalStrategy)

ROOT = REPO / "results" / "csv" / "E2_ramp"
METRICS = REPO / "results" / "metrics"
ONSET = 120
SLOPES = [0.02, 0.01, 0.005, 0.002, 0.001]
CONDITIONS = {"tasks": dict(task_segment=40, n_tasks=3, offset_std=0.5, speed_range=0.1),
              "notask": dict(task_segment=0)}
DETECTORS = ["ae", "iforest"]
MAIN = ["frozen", "finetune", "finetune_recal", "adabn", "adabn_recal", "conformal",
        "conformal_adaptive", "guard"]
ABLATIONS = ["guard_nocusum", "guard_nomk", "guard_noreset", "guard_noupdate", "guard_gap"]
SEEDS = [0, 1, 2, 3, 4]
EXTRA = ["guard_v2", "two_level"]
SHAPE = "offset"
HORIZON = None
EXTEND_SEED = 2026
STREAM_SEED = None
WEAR_JOINTS = (1, 2, 3, 4, 5, 6)


def skip_reason(det, st):
    if det == "iforest" and st.startswith("adabn"):
        return "iforest has no BatchNorm"
    if st in ABLATIONS and det != "ae":
        return "guard ablations for ae only"
    return None


def set_name(cond, slope):
    return f"{cond}_s{slope:g}"


def jobs(conds, slopes, detectors, strategies, seeds):
    return [(set_name(c, s), d, st, k) for c in conds for s in slopes for d in detectors
            for st in strategies if skip_reason(d, st) is None for k in seeds]


def parse_set(name):
    cond, s = name.rsplit("_s", 1)
    return cond, float(s)


def csv_name(det, st, seed):
    return f"core__{det}__{st}__seed{seed}.csv"


def log(msg):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {msg}"
    with open(ROOT / "_progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def make_stream(base, cond, slope, onset=ONSET, horizon=None):
    from fmask.stream import prepare
    if horizon and STREAM_SEED is not None:
        from fmask.data.voraus import block_resample_stream
        base = base.with_stream(block_resample_stream(base.stream, onset + int(horizon), STREAM_SEED))
    elif horizon:
        from fmask.data.voraus import extend_stream
        base = base.with_stream(extend_stream(base.stream, onset + int(horizon), EXTEND_SEED))
    return prepare(base, slope, onset, ramp_shape=SHAPE, ramp_joints=WEAR_JOINTS, **CONDITIONS[cond])


def write_labels(data, d: Path, slope):
    from fmask.data.common import labels_frame
    lf = labels_frame(data.stream)
    lf["drift_std"] = [c.meta.get("drift", 0.0) for c in data.stream]
    lf["slope"] = slope
    tmp = d / "labels.tmp"
    lf.to_csv(tmp, index=False)
    os.replace(tmp, d / "labels.csv")


def _all_jobs(a):
    strats = a.strategies or MAIN + ABLATIONS
    return jobs(a.conditions, a.slopes, a.detectors, strats, a.seeds)


def cmd_plan(a):
    js = _all_jobs(a)
    todo = [j for j in js if not (ROOT / j[0] / csv_name(*j[1:])).exists()]
    print(f"jobs {len(js)}, todo {len(todo)}")


def _claim(path: Path) -> bool:
    try:
        fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    from fmask.stream import load_dataset, run_one
    base = None
    cache = {}
    for name, det, st, seed in _all_jobs(a):
        d = ROOT / name
        out = d / csv_name(det, st, seed)
        if out.exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        if not _claim(out):
            continue
        try:
            if base is None:
                base = load_dataset("voraus")
            if name not in cache:
                cache.clear()
                cond, slope = parse_set(name)
                cache[name] = make_stream(base, cond, slope, horizon=HORIZON)
                if not (d / "labels.csv").exists():
                    write_labels(cache[name], d, slope)
            data = cache[name]
            df, _, _, sec = run_one(data, det, st, seed, "unused", "core", write=False)
            tmp = out.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, out)
            rt = ROOT / "_runtime.csv"
            pd.DataFrame([dict(set=name, detector=det, strategy=st, seed=seed, seconds=sec,
                               device=os.environ.get("FMASK_DEVICE", "auto"))]).to_csv(
                rt, mode="a", header=not rt.exists(), index=False)
            log(f"done {name}/{det}/{st}/seed{seed}: {sec:.0f}s")
        except Exception as e:
            log(f"FAILED {name}/{det}/{st}/seed{seed}: {type(e).__name__}: {e}")
        finally:
            Path(str(out) + ".lock").unlink(missing_ok=True)
    log("worker finished")


def cmd_clear_locks(a):
    for p in ROOT.glob("*/*.lock"):
        p.unlink()


def cmd_metrics(a):
    (METRICS / ROOT.name).mkdir(parents=True, exist_ok=True)
    frames = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        if not any(d.glob("core__*.csv")):
            continue
        exp = f"{ROOT.name}/{d.name}"
        subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"), "--experiment", exp,
                        "--ref", "label0"], check=True, stdout=subprocess.DEVNULL)
        pr = pd.read_csv(METRICS / f"{exp}_per_run.csv")
        cond, slope = parse_set(d.name)
        pr.insert(0, "slope", slope)
        pr.insert(0, "condition", cond)
        frames.append(pr)
    allpr = pd.concat(frames, ignore_index=True)
    allpr.to_csv(METRICS / f"{ROOT.name}_per_run.csv", index=False)
    print(f"metrics: {len(allpr)} runs in {len(frames)} sets -> results/metrics/{ROOT.name}_per_run.csv")


def _fmt(x, dp):
    from fmask.metrics import mean_ci95
    m, h = mean_ci95(x)
    if m != m:
        return "–"
    return f"{m:.{dp}f}" if h != h else f"{m:.{dp}f} ± {h:.{dp}f}"


def _order(st):
    lst = MAIN + EXTRA + ABLATIONS
    return lst.index(st) if st in lst else 99


def table_delay(pr, cond, det):
    g0 = pr[(pr.condition == cond) & (pr.detector == det)]
    slopes = sorted(g0.slope.unique(), reverse=True)
    head = "| strategy | " + " | ".join(f"s={s:g} ({1 / s:.0f} cyc)" for s in slopes) + " |"
    lines = [head, "|---" * (len(slopes) + 1) + "|"]
    for st in sorted(g0.strategy.unique(), key=_order):
        cells = []
        for s in slopes:
            g = g0[(g0.strategy == st) & (g0.slope == s)]
            cells.append(f"{_fmt(g.detection_delay, 0)} / {int(g.missed.sum())}/{len(g)}")
        lines.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_metric(pr, cond, det, col, dp):
    g0 = pr[(pr.condition == cond) & (pr.detector == det)]
    slopes = sorted(g0.slope.unique(), reverse=True)
    lines = ["| strategy | " + " | ".join(f"s={s:g}" for s in slopes) + " |", "|---" * (len(slopes) + 1) + "|"]
    for st in sorted(g0.strategy.unique(), key=_order):
        if col.startswith("masking") and (st.startswith("guard") or st in ("frozen", "two_level")):
            continue
        cells = [_fmt(g0[(g0.strategy == st) & (g0.slope == s)][col], dp) for s in slopes]
        lines.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_figure(pr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in CONDITIONS if c in set(pr.condition)]
    fig, axes = plt.subplots(len(conds), 2, figsize=(11, 4.2 * len(conds)), squeeze=False)
    g0 = pr[pr.detector == "ae"]
    strats = [s for s in MAIN + EXTRA if s in set(g0.strategy)]
    cmap = plt.get_cmap("tab10")
    for i, cond in enumerate(conds):
        for j, st in enumerate(strats):
            g = g0[(g0.condition == cond) & (g0.strategy == st)].groupby("slope")
            x = 1 / np.array(sorted(g.groups))
            dl = g.detection_delay.mean().sort_index().to_numpy()
            ms = g.missed.mean().sort_index().to_numpy()
            kw = dict(marker="o", color=cmap(j), label=st, lw=2.2 if st == "guard" else 1.3,
                      ls="-" if j < 4 else "--")
            axes[i, 0].plot(x, dl, **kw)
            axes[i, 1].plot(x, ms, **kw)
        axes[i, 0].set_ylabel(f"[{cond}] delay, cycles\n(mean over detected runs)")
        axes[i, 1].set_ylabel(f"[{cond}] missed rate (5 seeds)")
        axes[i, 1].set_ylim(-0.05, 1.05)
        for ax in axes[i]:
            ax.set_xscale("log")
            ax.set_xlabel("ramp speed: cycles to reach 1 training std (slower ->)")
            ax.grid(alpha=0.3)
    axes[0, 1].legend(fontsize=8, loc="upper left")
    hz = HORIZON or 332 - ONSET
    tag = "E2L" if HORIZON else "E2"
    fig.suptitle(f"{tag} (voraus-AD, AE): detection vs ramp speed; onset {ONSET}, horizon {hz} cycles")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def cmd_report(a):
    pr = pd.read_csv(METRICS / f"{ROOT.name}_per_run.csv")
    out = []
    for cond in [c for c in CONDITIONS if c in set(pr.condition)]:
        for det in [d for d in DETECTORS if d in set(pr.detector)]:
            out.append(f"\n### {cond} / {det}: delay (mean ± 95% CI over detected seeds) / missed\n")
            out.append(table_delay(pr, cond, det))
            for col, lab, dp in (("false_alarms_per_1000_ref", "false alarms per 1000 pre-onset cycles", 0),
                                 ("auroc", "AUROC (pre-onset vs post-onset)", 3),
                                 ("masking_score", "masking score (1 - rise/rise_frozen)", 2)):
                out.append(f"\n#### {cond} / {det}: {lab}\n")
                out.append(table_metric(pr, cond, det, col, dp))
    txt = "\n".join(out)
    stem = "e2l" if HORIZON else "e2"
    res, mark = REPO / "notes" / f"{stem}_results.md", "<!-- TABLES (generated by run_e2.py report) -->"
    head = res.read_text(encoding="utf-8").split(mark)[0] if res.exists() else f"# {stem.upper()} results\n\n"
    res.write_text(head + mark + "\n" + txt + "\n", encoding="utf-8")
    make_figure(pr, REPO / "notes" / f"{stem}_delay_vs_speed.png")
    print(f"report -> notes/{stem}_results.md (tables), notes/{stem}_delay_vs_speed.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "run", "metrics", "report", "clear-locks"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument("--slopes", nargs="+", type=float, default=SLOPES)
    p.add_argument("--detectors", nargs="+", default=DETECTORS)
    p.add_argument("--strategies", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None,
                   help="experiment folder results/csv/OUT/ (default E2_ramp, or E2L_ramp with --horizon); "
                        "e.g. E2_guardv2 with --strategies guard_v2 (EXTRA strategies are not in the "
                        "default job list)")
    p.add_argument("--horizon", type=int, default=None,
                   help="E2L: extend the healthy stream to ONSET + HORIZON cycles by seeded resampling "
                        "(default: original 332-cycle stream, i.e. E2)")
    p.add_argument("--shape", default="offset", choices=["offset", "friction"])
    a = p.parse_args(argv)
    global ROOT, HORIZON, SHAPE
    SHAPE = a.shape
    HORIZON = a.horizon
    ROOT = REPO / "results" / "csv" / (a.out or ("E2L_ramp" if a.horizon else "E2_ramp"))
    dict(plan=cmd_plan, run=cmd_run, metrics=cmd_metrics, report=cmd_report,
         **{"clear-locks": cmd_clear_locks})[a.stage](a)


if __name__ == "__main__":
    main()
