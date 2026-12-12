from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fmask.strategies import STRATEGIES
from fmask.strategies.adaptive import AdaBNRecalStrategy, FinetuneRecalStrategy

STRATEGIES.setdefault("finetune_recal", FinetuneRecalStrategy)
STRATEGIES.setdefault("adabn_recal", AdaBNRecalStrategy)

CSV = REPO / "results" / "csv"
F1 = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"]
F2 = ["2000", "2100", "2200", "2300", "2400", "2500", "3000", "3100"]
STREAMS = {"all16": ("E1", None), "f1": ("E1f1", F1), "f2": ("E1f2", F2)}
SCHEMES = ("mid", "dataset", "changepoint")
DETECTORS = ["ae", "iforest", "vae"]
MAIN = ["frozen", "conformal", "conformal_adaptive", "guard", "adabn", "adabn_recal", "taad",
        "finetune", "finetune_recal"]
ABLATIONS = ["guard_nocusum", "guard_nomk", "guard_noreset", "guard_noupdate", "guard_gap"]
CP_STRATEGIES = {"frozen", "finetune", "finetune_recal", "guard"}
SEEDS = [0, 1, 2, 3, 4]
SLOW = ("0.80", "1.01")
SEC_PER_1000 = {"ae": dict(frozen=1.2, conformal=1.0, conformal_adaptive=1.1, guard=1.5, adabn=6.1,
                           adabn_recal=20.0, taad=15.0, finetune=23.4, finetune_recal=35.0,
                           **{a: 1.5 for a in ABLATIONS}),
                "iforest": dict(frozen=0.3, conformal=0.3, conformal_adaptive=0.3, guard=1.2,
                                finetune=9.0, finetune_recal=12.0)}
SEC_PER_1000["vae"] = {k: 1.2 * v for k, v in SEC_PER_1000["ae"].items()}
N_STREAM = {"all16": 27700, "f1": 15423, "f2": 12300}


def skip_reason(det, st, stream="all16"):
    if det == "iforest" and st in ("adabn", "adabn_recal", "taad"):
        return "iforest has no BatchNorm / adapter"
    if st in ABLATIONS and det != "ae" and stream == "all16":
        return "guard ablations for ae only (all16); the f1 stream runs them for every detector"
    return None


EXTRA = ["guard_v2"]
OUT_ROOT = None


def jobs(streams, detectors, strategies=None):
    out = []
    for stream in streams:
        for det in detectors:
            for seed in SEEDS:
                for st in strategies or MAIN + ABLATIONS:
                    if skip_reason(det, st, stream) is None:
                        out.append((stream, det, st, seed))
    return out


def exp_dir(stream, scheme):
    if OUT_ROOT:
        return CSV / OUT_ROOT / f"{stream}_{scheme}"
    return CSV / f"{STREAMS[stream][0]}_{scheme}"


def csv_name(det, st, seed):
    return f"core__{det}__{st}__seed{seed}.csv"


def log(msg):
    p = exp_dir("all16", "mid") / "_progress.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {msg}"
    with open(p, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load(stream, labels="dataset_mid"):
    from fmask.data import me_ad
    ops = STREAMS[stream][1] or list(me_ad.OPS)
    return me_ad.load_split(labels=labels, ops=ops, n_stream_healthy=25, order="counter")


def cmd_labels(a):
    from fmask.data import me_ad
    from fmask.data.common import labels_frame
    for stream in a.streams:
        t0 = time.time()
        data = load(stream)
        ops = STREAMS[stream][1] or list(me_ad.OPS)
        base = labels_frame(data.stream)
        meta = pd.DataFrame([(c.cycle_id, c.meta["time_key"], str(c.meta["op"]), c.meta["campaign"])
                             for c in data.stream], columns=["cycle_id", "time_key", "op", "campaign"])
        base = base.merge(meta, on="cycle_id", how="left")
        lab = {"mid": base}
        for scheme, name in (("dataset", "dataset"), ("changepoint", "changepoint")):
            cs = me_ad.load_stream(labels=name, ops=ops, n_stream_healthy=25, order="counter")
            m = {c.cycle_id: c.label for c in cs if c.meta["split"] == "stream"}
            del cs
            lf = base.copy()
            lf["label"] = lf.cycle_id.map(m).astype(int)
            lab[scheme] = lf
        for scheme, lf in lab.items():
            d = exp_dir(stream, scheme)
            d.mkdir(parents=True, exist_ok=True)
            lf.to_csv(d / "labels.csv", index=False)
            vc = lf.label.value_counts().to_dict()
            log(f"labels {d.name}: n={len(lf)} {vc}")
        log(f"{stream}: train {len(data.train)} calib {len(data.calib)} stream {len(data.stream)} "
            f"({time.time() - t0:.0f}s)")


def cmd_plan(a):
    js = jobs(a.streams, a.detectors, a.strategies)
    todo = [j for j in js if not (exp_dir(j[0], "mid") / csv_name(*j[1:])).exists()]
    est = sum(SEC_PER_1000[d].get(s, SEC_PER_1000[d]["guard"]) * N_STREAM[st] / 1000 for st, d, s, _ in todo)
    print(f"jobs {len(js)}, todo {len(todo)}, estimated {est / 3600:.1f} GPU-hours (pilot rates)")
    for det in a.detectors:
        for st in MAIN + ABLATIONS:
            r = skip_reason(det, st)
            if r:
                print(f"  skip {det}/{st}: {r}")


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
    torch.set_num_threads(int(os.environ.get("FMASK_THREADS", torch.get_num_threads())))
    from fmask.stream import run_one
    js = jobs(a.streams, a.detectors, a.strategies)
    cache = {}
    rt_path = REPO / "results" / "metrics" / f"{OUT_ROOT or 'E1'}_runtime.csv"; rt_path.parent.mkdir(parents=True, exist_ok=True)
    for stream, det, st, seed in js:
        out = exp_dir(stream, "mid") / csv_name(det, st, seed)
        if out.exists() or not _claim(out):
            continue
        try:
            if stream not in cache:
                cache.clear()
                t0 = time.time()
                cache[stream] = load(stream)
                log(f"loaded {stream} ({time.time() - t0:.0f}s)")
            data = cache[stream]
            df, _, _, sec = run_one(data, det, st, seed, "unused", "core", write=False)
            tmp = out.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, out)
            for scheme in ("dataset", "changepoint"):
                if scheme == "changepoint" and st not in CP_STRATEGIES:
                    continue
                if exp_dir(stream, scheme).exists():
                    shutil.copy(out, exp_dir(stream, scheme) / out.name)
            row = pd.DataFrame([dict(stream=stream, detector=det, strategy=st, seed=seed, seconds=sec,
                                     n_stream=len(data.stream), sec_per_1000=1000 * sec / len(data.stream),
                                     device=os.environ.get("FMASK_DEVICE", "auto"))])
            row.to_csv(rt_path, mode="a", header=not rt_path.exists(), index=False)
            log(f"done {stream}/{det}/{st}/seed{seed}: {sec:.0f}s")
        except Exception as e:
            log(f"FAILED {stream}/{det}/{st}/seed{seed}: {type(e).__name__}: {e}")
        finally:
            Path(str(out) + ".lock").unlink(missing_ok=True)
    log("worker finished")


def cmd_clear_locks(a):
    for p in CSV.glob("E1*/*.lock"):
        p.unlink()


def make_campaign_splits(stream, scheme):
    src = exp_dir(stream, scheme)
    lab = pd.read_csv(src / "labels.csv")
    made = []
    for camp in sorted(lab.campaign.unique()):
        if lab.campaign.nunique() < 2:
            break
        d = src.parent / f"{src.name}_{camp}"
        d.mkdir(exist_ok=True)
        lab[lab.campaign == camp].to_csv(d / "labels.csv", index=False)
        for f in src.glob("core__*.csv"):
            t = d / f.name
            if not t.exists():
                try:
                    os.link(f, t)
                except OSError:
                    shutil.copy(f, t)
        made.append(d)
    return made


def cmd_metrics(a):
    dirs = []
    for stream in a.streams:
        for scheme in SCHEMES:
            d = exp_dir(stream, scheme)
            if d.exists():
                dirs.append(d)
                if scheme == "mid":
                    dirs += make_campaign_splits(stream, scheme)
    for d in dirs:
        if any(d.glob("core__*.csv")):
            subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"),
                            "--experiment", d.name, "--ref", "label0", "--slow-time", *SLOW],
                           check=True, stdout=subprocess.DEVNULL)
            print("metrics", d.name, flush=True)


REPORT_COLS = [("detection_delay", "delay", 0), ("missed", "missed", 1), ("false_alarms_per_1000_ref", "FA/1000 ref", 0),
               ("auroc", "AUROC", 2), ("auprc", "AUPRC", 2), ("masking_score", "mask final", 2),
               ("masking_score_slow", "mask slow", 2), ("rise_slow_frozen", "rise slow frozen", 2),
               ("rise_slow_adaptive", "rise slow adapt", 2), ("alarm_rate_slow", "alarm slow", 2)]


def report_table(exp, cols=REPORT_COLS):
    from fmask.metrics import mean_ci95
    pr = pd.read_csv(REPO / "results" / "metrics" / f"{exp}_per_run.csv")
    order = {s: i for i, s in enumerate(MAIN + ABLATIONS)}
    lines = ["| det | strategy | " + " | ".join(c[1] for c in cols) + " |",
             "|---" * (len(cols) + 2) + "|"]
    for (det, st), g in sorted(pr.groupby(["detector", "strategy"]),
                               key=lambda k: (DETECTORS.index(k[0][0]), order.get(k[0][1], 99))):
        cells = []
        for c, _, dp in cols:
            if c == "missed":
                cells.append(f"{int(g[c].sum())}/{len(g)}")
                continue
            if st.startswith("guard") and c.startswith(("masking", "rise")):
                cells.append("n/a")
                continue
            m, h = mean_ci95(g[c])
            cells.append("–" if m != m else (f"{m:.{dp}f}" if h != h else f"{m:.{dp}f} ± {h:.{dp}f}"))
        lines.append(f"| {det} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_perop(a):
    from sklearn.metrics import roc_auc_score
    for exp in a.experiments:
        d = CSV / exp
        lab = pd.read_csv(d / "labels.csv")
        rows = []
        for f in sorted(d.glob("core__*.csv")):
            r = pd.read_csv(f).drop(columns="task_id").merge(lab, on="cycle_id")
            det, st, seed = r.detector[0], r.strategy[0], int(r.seed[0])
            for op, g in r.groupby("op"):
                ref = g[g.label == 0].score
                z = (g.score - ref.mean()) / max(ref.std(ddof=1), 1e-12)
                fin, slow = g.label == 1, (g.label != 1) & (g.time_key >= 0.80)
                m01 = g.label.isin([0, 1])
                rows.append(dict(detector=det, strategy=st, seed=seed, op=op, campaign=g.campaign.iloc[0],
                                 rise_final=z[fin].mean() - z[g.label == 0].mean(),
                                 rise_slow=z[slow].mean() - z[g.label == 0].mean(),
                                 auroc=roc_auc_score(g.label[m01], g.score[m01]),
                                 alarm_ref=g.alarm[g.label == 0].mean(), alarm_slow=g.alarm[slow].mean(),
                                 alarm_final=g.alarm[fin].mean()))
        po = pd.DataFrame(rows)
        po.to_csv(REPO / "results" / "metrics" / f"{exp}_perop_per_op.csv", index=False)
        out = []
        for grp, sub in [("all", po)] + [(c, po[po.campaign == c]) for c in sorted(po.campaign.unique())]:
            m = sub.groupby(["detector", "strategy", "seed"]).mean(numeric_only=True).reset_index()
            fz = m[m.strategy == "frozen"].set_index(["detector", "seed"])
            idx = pd.MultiIndex.from_frame(m[["detector", "seed"]])
            for ph in ("final", "slow"):
                m[f"mask_{ph}"] = 1 - m[f"rise_{ph}"].to_numpy() / fz[f"rise_{ph}"].reindex(idx).to_numpy()
                m.loc[m.strategy.str.startswith("guard"), [f"mask_{ph}", f"rise_{ph}"]] = float("nan")
            m.insert(0, "group", grp)
            out.append(m)
        res = pd.concat(out, ignore_index=True)
        res.to_csv(REPO / "results" / "metrics" / f"{exp}_perop_per_run.csv", index=False)
        cols = [("auroc", "AUROC/op", 2), ("rise_final", "rise final", 1), ("mask_final", "mask final", 2),
                ("rise_slow", "rise slow", 2), ("mask_slow", "mask slow", 2), ("alarm_ref", "alarm ref", 3),
                ("alarm_slow", "alarm slow", 3), ("alarm_final", "alarm final", 2)]
        from fmask.metrics import mean_ci95
        order = {s: i for i, s in enumerate(MAIN + ABLATIONS)}
        for grp, gg in res.groupby("group", sort=False):
            print(f"\n### {exp} per-op, group {grp}\n")
            print("| det | strategy | " + " | ".join(c[1] for c in cols) + " |\n" + "|---" * (len(cols) + 2) + "|")
            for (det, st), g in sorted(gg.groupby(["detector", "strategy"]),
                                       key=lambda k: (DETECTORS.index(k[0][0]), order.get(k[0][1], 99))):
                if st in ABLATIONS:
                    continue
                cells = []
                for c, _, dp in cols:
                    mm, h = mean_ci95(g[c])
                    cells.append("n/a" if mm != mm else (f"{mm:.{dp}f}" if h != h else f"{mm:.{dp}f} ± {h:.{dp}f}"))
                print(f"| {det} | {st} | " + " | ".join(cells) + " |")


def cmd_report(a):
    for exp in a.experiments:
        print(f"\n### {exp}\n")
        print(report_table(exp))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["labels", "plan", "run", "metrics", "report", "perop", "clear-locks"])
    p.add_argument("--streams", nargs="+", default=["all16", "f1"], choices=list(STREAMS))
    p.add_argument("--detectors", nargs="+", default=DETECTORS)
    p.add_argument("--experiments", nargs="+", default=["E1_mid"])
    p.add_argument("--strategies", nargs="+", default=None,
                   help="override the job list (default MAIN + ABLATIONS); e.g. guard_v2")
    p.add_argument("--out", default=None,
                   help="write to results/csv/OUT/<stream>_<scheme>/ instead of E1*_<scheme>/")
    a = p.parse_args(argv)
    global OUT_ROOT
    OUT_ROOT = a.out
    dict(labels=cmd_labels, plan=cmd_plan, run=cmd_run, metrics=cmd_metrics, report=cmd_report, perop=cmd_perop,
         **{"clear-locks": cmd_clear_locks})[a.stage](a)


if __name__ == "__main__":
    main()
