from __future__ import annotations

import argparse
import os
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

SET = "nist"
EXP = "E3_nist"
CSV = REPO / "results" / "csv"
METRICS = REPO / "results" / "metrics"
LOAD_KW = dict(train_condition=0, window=125, calib_stride=25)
_NOTEMP = ["TARGET_JOINT_POSITIONS", "ACTUAL_JOINT_POSITIONS", "TARGET_JOINT_VELOCITIES",
           "ACTUAL_JOINT_VELOCITIES", "TARGET_JOINT_CURRENT", "ACTUAL_JOINT_CURRENT",
           "TARGET_JOINT_ACCELERATIONS", "TARGET_JOINT_TORQUES", "JOINT_CONTROL_CURRENT"]
SETS = {"nist": ("E3_nist", {}), "nist_notemp": ("E3_nist_notemp", dict(groups=_NOTEMP))}
DETECTORS = ["ae", "iforest"]
STRATS = ["frozen", "finetune", "finetune_recal", "adabn", "adabn_recal", "conformal",
          "conformal_adaptive", "guard"]
SEEDS = [0, 1, 2, 3, 4]


def skip_reason(det, st):
    if det == "iforest" and st in ("adabn", "adabn_recal"):
        return "iforest has no BatchNorm"
    return None


def jobs(detectors=DETECTORS, strategies=STRATS, seeds=SEEDS, set_name=SET):
    return [(set_name, d, st, s) for d in detectors for s in seeds for st in strategies
            if skip_reason(d, st) is None]


def csv_name(det, st, seed):
    return f"core__{det}__{st}__seed{seed}.csv"


def log(root: Path, msg: str):
    root.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {msg}"
    with open(root / "_progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load(set_name=SET):
    from fmask.data import nist
    return nist.load_split(**LOAD_KW, **SETS[set_name][1])


def labels_with_meta(stream) -> pd.DataFrame:
    from fmask.data.common import labels_frame
    lab = labels_frame(stream)
    seg, prev, k = [], None, -1
    for c in stream:
        key = (c.meta["condition"], c.meta["rep"])
        if key != prev:
            k, prev = k + 1, key
        seg.append(k)
    lab["condition"] = [c.meta["condition"] for c in stream]
    lab["rep"] = [c.meta["rep"] for c in stream]
    lab["segment"] = seg
    lab["in_train_condition"] = (lab.task_id == LOAD_KW["train_condition"]).astype(int)
    return lab


def _claim(path: Path) -> bool:
    try:
        fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def cmd_plan(a):
    root = Path(a.root)
    js = jobs(a.detectors, a.strategies, a.seeds, a.set)
    todo = [j for j in js if not (root / csv_name(*j[1:])).exists()]
    print(f"jobs {len(js)}, done {len(js) - len(todo)}, todo {len(todo)}")
    for det in a.detectors:
        for st in a.strategies:
            r = skip_reason(det, st)
            if r:
                print(f"  skip {det}/{st}: {r}")


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    from fmask.stream import run_one
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    data = None
    for name, det, st, seed in jobs(a.detectors, a.strategies, a.seeds, a.set):
        out = root / csv_name(det, st, seed)
        if out.exists() or not _claim(out):
            continue
        try:
            if data is None:
                t0 = time.time()
                data = load(a.set)
                log(root, f"loaded {name}: train {len(data.train)} calib {len(data.calib)} "
                          f"stream {len(data.stream)} ({time.time() - t0:.0f}s)")
                lab_path = root / "labels.csv"
                if not lab_path.exists():
                    tmp = root / f"labels.{os.getpid()}.tmp"
                    labels_with_meta(data.stream).to_csv(tmp, index=False)
                    os.replace(tmp, lab_path)
            df, _, _, sec = run_one(data, det, st, seed, "unused", "core", write=False)
            tmp = out.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, out)
            Path(str(out) + ".done").write_text(f"{sec:.1f}\n")
            rt = METRICS / f"{root.name}_runtime.csv" if root.parent == CSV else root / "_runtime.csv"
            rt.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([dict(set=name, detector=det, strategy=st, seed=seed, seconds=sec,
                               n_stream=len(data.stream),
                               device=os.environ.get("FMASK_DEVICE", "auto"))]).to_csv(
                rt, mode="a", header=not rt.exists(), index=False)
            log(root, f"done {name}/{det}/{st}/seed{seed}: {sec:.0f}s")
        except Exception as e:
            log(root, f"FAILED {name}/{det}/{st}/seed{seed}: {type(e).__name__}: {e}")
        finally:
            Path(str(out) + ".lock").unlink(missing_ok=True)
    log(root, "worker finished")


def cmd_clear_locks(a):
    for p in Path(a.root).glob("*.lock"):
        p.unlink()


def run_metrics(run: pd.DataFrame, lab: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    r = run.drop(columns="task_id").merge(lab, on="cycle_id", how="inner")
    assert len(r) == len(run), "run and labels.csv do not match"
    assert (r.label == 0).all(), "E3 expects no-fault labels"
    shifted = r.in_train_condition == 0
    first = shifted & (r.rep == 1)
    last = shifted & (r.rep == 3)
    row = dict(n=len(r), alarms=int(r.alarm.sum()),
               fa_per_1000=1000 * r.alarm.mean(),
               fa_per_1000_train_cond=1000 * r.alarm[~shifted].mean(),
               fa_per_1000_shifted=1000 * r.alarm[shifted].mean(),
               fa_per_1000_shifted_rep1=1000 * r.alarm[first].mean(),
               fa_per_1000_shifted_rep3=1000 * r.alarm[last].mean())
    pc = (r.groupby(["task_id", "condition"]).alarm.agg(["mean", "size"]).reset_index()
          .rename(columns={"mean": "alarm_rate", "size": "n"}))
    return row, pc


def cmd_metrics(a):
    root = Path(a.root)
    lab = pd.read_csv(root / "labels.csv")
    rows, pcs = [], []
    for f in sorted(root.glob("core__*.csv")):
        run = pd.read_csv(f)
        key = dict(detector=run.detector[0], strategy=run.strategy[0], seed=int(run.seed[0]))
        row, pc = run_metrics(run, lab)
        rows.append({**key, **row})
        for k, v in key.items():
            pc.insert(0, k, v)
        pcs.append(pc)
    per_run = pd.DataFrame(rows)
    per_cond = pd.concat(pcs, ignore_index=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    exp = root.name
    per_run.to_csv(METRICS / f"{exp}_per_run.csv", index=False)
    per_cond.to_csv(METRICS / f"{exp}_per_condition.csv", index=False)
    summarise(per_run).to_csv(METRICS / f"{exp}_summary.csv", index=False)
    print(f"metrics: {len(per_run)} runs -> {METRICS / (exp + '_per_run.csv')}")


def summarise(per_run: pd.DataFrame) -> pd.DataFrame:
    from fmask.metrics import mean_ci95
    out = []
    for (det, st), g in per_run.groupby(["detector", "strategy"]):
        d = dict(detector=det, strategy=st, n_seeds=len(g))
        for c in per_run.columns:
            if c.startswith("fa_"):
                d[c], d[c + "_ci"] = mean_ci95(g[c])
        out.append(d)
    return pd.DataFrame(out)


def _fmt(m, h, dp=1):
    if m != m:
        return "–"
    return f"{m:.{dp}f}" if h != h else f"{m:.{dp}f} ± {h:.{dp}f}"


def _order(df):
    o = {s: i for i, s in enumerate(STRATS)}
    return sorted(df.groupby(["detector", "strategy"]),
                  key=lambda k: (DETECTORS.index(k[0][0]), o.get(k[0][1], 99)))


def report_tables(exp: str = EXP) -> str:
    from fmask.metrics import mean_ci95
    pr = pd.read_csv(METRICS / f"{exp}_per_run.csv")
    cols = [("fa_per_1000", "FA/1000 all"), ("fa_per_1000_train_cond", "FA/1000 train cond (rep 3)"),
            ("fa_per_1000_shifted", "FA/1000 changed cond"), ("fa_per_1000_shifted_rep1", "changed, rep 1"),
            ("fa_per_1000_shifted_rep3", "changed, rep 3")]
    lines = ["| det | strategy | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for (det, st), g in _order(pr):
        lines.append(f"| {det} | {st} | " + " | ".join(_fmt(*mean_ci95(g[c]), 0) for c, _ in cols) + " |")
    pc = pd.read_csv(METRICS / f"{exp}_per_condition.csv")
    conds = pc[["task_id", "condition"]].drop_duplicates().sort_values("task_id")
    lines += ["", "Per-condition alarm rate (%), mean ± 95% CI over seeds:", "",
              "| det | strategy | " + " | ".join(f"{t}: {c}" for t, c in conds.itertuples(index=False)) + " |",
              "|---" * (len(conds) + 2) + "|"]
    for (det, st), g in _order(pc):
        cells = [_fmt(*mean_ci95(100 * g[g.task_id == t].alarm_rate), 1) for t in conds.task_id]
        lines.append(f"| {det} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_figure(path: Path, exp: str = EXP):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(METRICS / f"{exp}_summary.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(STRATS))
    w = 0.38
    colors = {"ae": "#3b6ea8", "iforest": "#d08a2e"}
    for i, det in enumerate(DETECTORS):
        sd = s[s.detector == det].set_index("strategy").reindex(STRATS)
        m = sd.fa_per_1000.to_numpy(float)
        h = sd.fa_per_1000_ci.fillna(0).to_numpy(float)
        pos = x + (i - 0.5) * w
        ok = np.isfinite(m)
        ax.bar(pos[ok], m[ok], w, yerr=h[ok], capsize=2, color=colors[det], label=det.upper()
               if det == "ae" else "Isolation Forest", error_kw=dict(lw=0.8))
        for p in pos[~ok]:
            ax.text(p, 0, "n/a", ha="center", va="bottom", fontsize=6, rotation=90)
    ax.axhline(10, color="0.4", lw=0.8, ls="--", label="nominal 1% (α = 0.01)")
    ax.set_xticks(x)
    ax.set_xticklabels(STRATS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("false alarms per 1000 cycles")
    ax.set_title("E3, NIST UR5 (no fault): false alarms under condition changes", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def cmd_report(a):
    exp = Path(a.root).name
    print(f"### {exp}\n")
    print(report_tables(exp))
    if exp == EXP:
        make_figure(REPO / "notes" / "e3_false_alarms.png")
        print("figure -> notes/e3_false_alarms.png")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "run", "metrics", "report", "clear-locks"])
    p.add_argument("--detectors", nargs="+", default=DETECTORS)
    p.add_argument("--strategies", nargs="+", default=STRATS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    p.add_argument("--set", default=SET, choices=list(SETS))
    p.add_argument("--root", default=None, help="experiment folder (default results/csv/<set exp>)")
    a = p.parse_args(argv)
    a.root = a.root or str(CSV / SETS[a.set][0])
    dict(plan=cmd_plan, run=cmd_run, metrics=cmd_metrics, report=cmd_report,
         **{"clear-locks": cmd_clear_locks})[a.stage](a)


if __name__ == "__main__":
    main()
