from __future__ import annotations

import argparse
import os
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

NAME = "E4_kuka"
ROOT = REPO / "results" / "csv" / NAME
METRICS = REPO / "results" / "metrics"
DETECTORS = ["ae", "iforest"]
STRATEGY_LIST = ["frozen", "finetune", "finetune_recal", "adabn", "adabn_recal", "conformal_adaptive", "guard"]
SEEDS = [0, 1, 2, 3, 4]
STRIDE = 2
FILTER = True


def skip_reason(det, st):
    if det == "iforest" and st.startswith("adabn"):
        return "iforest has no BatchNorm"
    return None


def jobs(detectors, strategies, seeds):
    return [(d, st, k) for d in detectors for st in strategies if skip_reason(d, st) is None for k in seeds]


def csv_name(det, st, seed):
    return f"core__{det}__{st}__seed{seed}.csv"


def log(msg):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {msg}"
    with open(ROOT / "_progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load():
    from fmask.stream import load_dataset
    return load_dataset("kuka", filter=FILTER, stride=STRIDE)


def write_labels(data):
    from fmask.data import kuka
    tmp = ROOT / "labels.tmp"
    kuka.labels_table(data.stream).to_csv(tmp, index=False)
    os.replace(tmp, ROOT / "labels.csv")


def _all_jobs(a):
    return jobs(a.detectors, a.strategies or STRATEGY_LIST, a.seeds)


def cmd_plan(a):
    js = _all_jobs(a)
    todo = [j for j in js if not (ROOT / csv_name(*j)).exists()]
    print(f"jobs {len(js)}, todo {len(todo)}")
    for det in a.detectors:
        for st in a.strategies or STRATEGY_LIST:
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
    torch.set_num_threads(a.threads)
    from fmask.stream import run_one
    data = None
    rt_path = METRICS / f"{ROOT.name}_runtime.csv"
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    for det, st, seed in _all_jobs(a):
        out = ROOT / csv_name(det, st, seed)
        if out.exists() or not _claim(out):
            continue
        try:
            if data is None:
                t0 = time.time()
                data = load()
                write_labels(data)
                log(f"loaded kuka (filter={FILTER}, stride={STRIDE}): train {len(data.train)} calib "
                    f"{len(data.calib)} stream {len(data.stream)} cycles ({time.time() - t0:.0f}s)")
            df, _, _, sec = run_one(data, det, st, seed, "unused", "core", write=False)
            tmp = out.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, out)
            pd.DataFrame([dict(detector=det, strategy=st, seed=seed, seconds=sec, n_stream=len(data.stream),
                               device=os.environ.get("FMASK_DEVICE", "auto"))]).to_csv(
                rt_path, mode="a", header=not rt_path.exists(), index=False)
            log(f"done {det}/{st}/seed{seed}: {sec:.0f}s")
        except Exception as e:
            log(f"FAILED {det}/{st}/seed{seed}: {type(e).__name__}: {e}")
        finally:
            Path(str(out) + ".lock").unlink(missing_ok=True)
    log("worker finished")


def cmd_clear_locks(a):
    for p in ROOT.glob("*.lock"):
        p.unlink()


def cmd_metrics(a):
    if not any(ROOT.glob("core__*.csv")):
        print("no result CSVs yet")
        return
    subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"), "--experiment", ROOT.name,
                    "--ref", "label0"], check=True, stdout=subprocess.DEVNULL)
    print(f"metrics: results/metrics/{ROOT.name}_per_run.csv", flush=True)


def main(argv=None):
    global ROOT, STRIDE, FILTER
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "run", "metrics", "clear-locks"])
    p.add_argument("--detectors", nargs="+", default=DETECTORS)
    p.add_argument("--strategies", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stride", type=int, default=STRIDE, help="protocol: 2 (smoke tests may use a larger value)")
    p.add_argument("--no-filter", action="store_true", help="sensitivity analysis: no temperature filter")
    p.add_argument("--out", default=NAME, help="experiment folder results/csv/OUT (default E4_kuka; "
                                               "use another name for smoke tests)")
    a = p.parse_args(argv)
    STRIDE, FILTER = a.stride, not a.no_filter
    ROOT = REPO / "results" / "csv" / a.out
    dict(plan=cmd_plan, run=cmd_run, metrics=cmd_metrics, **{"clear-locks": cmd_clear_locks})[a.stage](a)


if __name__ == "__main__":
    main()
